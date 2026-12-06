//! `target ⇇ value` copy-into: rules R1-R7.
//!
//! `⇇` copies every value of `value` into the existing storage of `target`;
//! `←` only ever rebinds names. Each rule below has a positive fixture and one
//! negative fixture asserting the diagnostic kind and issue (never prose).
//!
//! - R1 exact element type and shape on both sides
//! - R2 the target is writable tensor storage (never a constant, a view, a
//!   scalar, or a list/matrix/vector)
//! - R3 the value does not alias the target
//! - R4/R5 a statement without a result, no chains, no use as a value
//! - R6 `←` of a whole tensor into a `mut` tensor parameter is rejected
//!   inside a kernel; on the host it is the ordinary rebind
//! - R7 the callable-sink form is retired

use crate::SemanticErrorKind;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;

/// The fixtures are written in the English surface.
fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn assert_rejects(source: &str, kind: SemanticErrorKind, expected: DiagnosticId) {
    let result = analyze_en(source);
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.is_error() && d.kind == kind && d.diagnostic_id == Some(expected)),
        "expected {kind:?} {expected:?}, got: {:?}",
        result.diagnostics
    );
}

fn assert_no_diagnostic(source: &str, unexpected: DiagnosticId) {
    let result = analyze_en(source);
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(unexpected)),
        "unexpected {unexpected:?}: {:?}",
        result.diagnostics
    );
}

// =============================================================================
// Accepted shapes
// =============================================================================

#[test]
fn a_mut_parameter_written_only_by_copy_into_is_not_reported_unused() {
    let result = analyze_en(
        r"fn write(tf32[3, 3] source, mut tf32[3, 3] output) → void {
    output ⇇ source
}
main {}",
    );
    assert!(
        !result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::UnusedMutParameter)),
        "the copy is a write of the parameter: {:?}",
        result.diagnostics
    );
}

#[test]
fn a_var_tensor_written_only_by_copy_into_is_not_an_unnecessary_var() {
    let source = r"main {
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    let tf32[2, 2] source ← flat ↦ tf32[2, 2]
    mut tf32[2, 2] target ← flat ↦ tf32[2, 2]
    target ⇇ source
}";
    assert_no_diagnostic(source, DiagnosticId::WarnUnnecessaryMut013);
}

// =============================================================================
// R1 exact element type and shape
// =============================================================================

#[test]
fn r1_a_different_element_type_is_rejected() {
    assert_rejects(
        r"fn t(tf64[3, 2] input, mut tf32[3, 2] output) → void {
    output ⇇ input
}
main {}",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::CopyIntoTypeMismatch,
    );
}

#[test]
fn r1_a_widening_element_is_not_accepted_as_exact() {
    assert_rejects(
        r"fn t(ti32[3, 2] input, mut ti64[3, 2] output) → void {
    output ⇇ input
}
main {}",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::CopyIntoTypeMismatch,
    );
}

#[test]
fn r1_a_static_shape_mismatch_is_a_compile_error() {
    assert_rejects(
        r"fn t(tf32[2, 3] input, mut tf32[2, 3] output) → void {
    output ⇇ input.transpose()
}
main {}",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::IncompatibleTensorIndex,
    );
}

#[test]
fn r1_a_shape_mismatch_through_a_ref_receiver_is_still_a_compile_error() {
    assert_rejects(
        r"fn t(ref tf32[2, 3] input, mut tf32[2, 3] output) → void {
    output ⇇ input.transpose()
}
main {}",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::IncompatibleTensorIndex,
    );
}

#[test]
fn r1_a_generic_shape_mismatch_is_a_compile_error() {
    assert_rejects(
        r"fn t<size T, size d>(tensor<f32, [T, d]> input, mut tensor<f32, [T, d]> output) → void {
    output ⇇ input.transpose()
}
main {}",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::IncompatibleTensorIndex,
    );
}

#[test]
fn r1_a_value_that_is_not_a_tensor_is_rejected() {
    assert_rejects(
        r"fn t(mut tf32[3, 3] output) → void {
    output ⇇ 5
}
main {}",
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::IntoPairUndefined,
    );
}

// =============================================================================
// R2 writable tensor storage on the left
// =============================================================================

#[test]
fn r2_a_constant_target_is_rejected() {
    assert_rejects(
        r"fn t(tf32[3, 3] source) → void {
    let tf32[3, 3] fixed ← source + source
    fixed ⇇ source
}
main {}",
        SemanticErrorKind::ImmutableAssignment,
        DiagnosticId::CopyIntoTargetImmutable,
    );
}

#[test]
fn r2_a_non_mut_parameter_target_is_rejected() {
    assert_rejects(
        r"fn t(tf32[3, 3] source, tf32[3, 3] plain) → void {
    plain ⇇ source
}
main {}",
        SemanticErrorKind::ImmutableAssignment,
        DiagnosticId::CopyIntoTargetImmutable,
    );
}

#[test]
fn r2_a_field_of_a_non_mut_parameter_is_rejected() {
    assert_rejects(
        r"class Holder {
    mut tf32[3, 3] buf
}
fn t(Holder holder, tf32[3, 3] source) → void {
    holder.buf ⇇ source
}
main {}",
        SemanticErrorKind::ImmutableAssignment,
        DiagnosticId::CopyIntoTargetImmutable,
    );
}

#[test]
fn r2_a_scalar_target_is_rejected() {
    assert_rejects(
        r"fn t(mut i32 x) → void {
    x ⇇ 3
}
main {}",
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::IntoPairUndefined,
    );
}

#[test]
fn r2_a_list_target_is_rejected() {
    assert_rejects(
        r"fn t(mut list<i32> target, list<i32> source) → void {
    target ⇇ source
}
main {}",
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::IntoPairUndefined,
    );
}

#[test]
fn r2_a_matrix_or_vector_target_is_rejected() {
    assert_rejects(
        r"fn t(mut matrix<f32, [2, 2]> target, matrix<f32, [2, 2]> source) → void {
    target ⇇ source
}
main {}",
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::IntoPairUndefined,
    );
    assert_rejects(
        r"fn t(mut vector<f32, size 4> target, vector<f32, size 4> source) → void {
    target ⇇ source
}
main {}",
        SemanticErrorKind::OperandTypesInvalid,
        DiagnosticId::IntoPairUndefined,
    );
}

#[test]
fn r2_a_view_binding_target_is_rejected() {
    assert_rejects(
        r"fn t(tf32[3, 2] source, mut tf32[2, 3] output) → void {
    let tf32[3, 2] view ← output.transpose()
    view ⇇ source
}
main {}",
        SemanticErrorKind::ModeMismatch,
        DiagnosticId::CopyIntoTargetView,
    );
}

#[test]
fn r2_a_view_expression_target_is_rejected() {
    assert_rejects(
        r"fn t(tf32[1, 3] source, mut tf32[3, 3] output) → void {
    output.slice(0, 1) ⇇ source
}
main {}",
        SemanticErrorKind::ModeMismatch,
        DiagnosticId::CopyIntoTargetView,
    );
}

#[test]
fn r2_a_call_result_is_not_storage() {
    assert_rejects(
        r"fn make() → tf32[3, 3] {
    return empty
}
fn t(tf32[3, 3] source) → void {
    make() ⇇ source
}
main {}",
        SemanticErrorKind::ModeMismatch,
        DiagnosticId::CopyIntoTargetNotStorage,
    );
}

// =============================================================================
// R3 the value does not alias the target
// =============================================================================

#[test]
fn r3_a_view_of_the_target_is_rejected() {
    assert_rejects(
        r"fn t(mut tf32[3, 3] a) → void {
    a ⇇ a.transpose()
}
main {}",
        SemanticErrorKind::ModeMismatch,
        DiagnosticId::CopyIntoAlias,
    );
}

#[test]
fn r3_the_target_itself_is_rejected() {
    assert_rejects(
        r"fn t(mut tf32[3, 3] a) → void {
    a ⇇ a
}
main {}",
        SemanticErrorKind::ModeMismatch,
        DiagnosticId::CopyIntoAlias,
    );
}

#[test]
fn r3_an_arrow_alias_of_the_target_counts() {
    assert_rejects(
        r"fn t(mut tf32[3, 3] a) → void {
    mut tf32[3, 3] c ← a
    c ⇇ a.transpose()
}
main {}",
        SemanticErrorKind::ModeMismatch,
        DiagnosticId::CopyIntoAlias,
    );
}

#[test]
fn r3_an_arrow_alias_on_the_value_side_counts() {
    assert_rejects(
        r"fn t(mut tf32[3, 3] a) → void {
    mut tf32[3, 3] c ← a
    a ⇇ c.transpose()
}
main {}",
        SemanticErrorKind::ModeMismatch,
        DiagnosticId::CopyIntoAlias,
    );
}

#[test]
fn r3_aliases_of_aliases_count() {
    assert_rejects(
        r"fn t(mut tf32[3, 3] a) → void {
    mut tf32[3, 3] c ← a
    mut tf32[3, 3] d ← c
    d ⇇ a.transpose()
}
main {}",
        SemanticErrorKind::ModeMismatch,
        DiagnosticId::CopyIntoAlias,
    );
}

#[test]
fn r3_a_rebound_name_no_longer_aliases_the_value() {
    assert_no_diagnostic(
        r"fn t(tf32[3, 3] source, mut tf32[3, 3] a) → void {
    mut tf32[3, 3] c ← source + source
    c ← source + source
    c ⇇ a.transpose()
}
main {}",
        DiagnosticId::CopyIntoAlias,
    );
}

#[test]
fn r3_the_same_field_is_rejected() {
    assert_rejects(
        r"class Holder {
    mut tf32[3, 3] buf
    mut tf32[3, 3] other
}
fn t(mut Holder holder) → void {
    holder.buf ⇇ holder.buf.transpose()
}
main {}",
        SemanticErrorKind::ModeMismatch,
        DiagnosticId::CopyIntoAlias,
    );
}

// =============================================================================
// R4/R5 a statement without a result
// =============================================================================

#[test]
fn r4_a_copy_into_is_not_a_value_to_assign() {
    assert_rejects(
        r"fn t(tf32[3, 3] a, mut tf32[3, 3] b) → void {
    mut tf32[3, 3] c ← a + a
    c ← b ⇇ a
}
main {}",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::CopyIntoValueUsed,
    );
}

#[test]
fn r5_a_copy_into_is_not_a_value_to_initialize_with() {
    assert_rejects(
        r"fn t(tf32[3, 3] a, mut tf32[3, 3] b) → void {
    let _ c ← b ⇇ a
}
main {}",
        SemanticErrorKind::TypeMismatch,
        DiagnosticId::CopyIntoValueUsed,
    );
}

// =============================================================================
// R6 `←` never writes a mut tensor parameter inside a kernel
// =============================================================================

/// 2026-10-13 ruling: a kernel parameter is a device buffer, so `←` cannot re-point it.
#[test]
fn r6_a_kernel_arrow_into_the_mut_output_is_rejected_by_ruling() {
    assert_rejects(
        r"@ kernel
fn t(tf32[3, 3] a, mut tf32[3, 3] b) → void {
    b ← a + a
}
main {}",
        SemanticErrorKind::ModeMismatch,
        DiagnosticId::MutTensorParamRebind,
    );
}

#[test]
fn r6_a_view_stored_into_a_mut_parameter_is_the_view_escape() {
    assert_rejects(
        r"fn t(tf32[3, 2] a, mut tf32[2, 3] b) → void {
    b ← a.transpose()
}
main {}",
        SemanticErrorKind::ModeMismatch,
        DiagnosticId::TensorViewEscape,
    );
}

#[test]
fn r6_the_arrow_still_rebinds_a_var_local_and_writes_one_element() {
    assert_no_diagnostic(
        r"fn t(tf32[3, 3] a, mut tf32[3, 3] b) → void {
    mut tf32[3, 3] c ← a + a
    c ← a + a
    b[0, 0] ← 1.0
}
main {}",
        DiagnosticId::MutTensorParamRebind,
    );
}

#[test]
fn r6_a_scalar_mut_parameter_still_takes_the_arrow() {
    assert_no_diagnostic(
        r"fn t(mut i32 x) → void {
    x ← 3
}
main {}",
        DiagnosticId::MutTensorParamRebind,
    );
}

// =============================================================================
// R7 the callable-sink form is retired
// =============================================================================

#[test]
fn r7_a_callable_on_the_left_is_the_retired_sink_form() {
    assert_rejects(
        r#"fn sink(string value) → void {}
fn t() → void {
    sink ⇇ "salve"
}
main {}"#,
        SemanticErrorKind::NonCallable,
        DiagnosticId::TransferSinkRetired,
    );
}
