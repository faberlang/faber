//! Record-field storage provenance (prior work / prior work): constructing a record whose
//! sibling tensor fields share storage (`Pair { a = t, b = t }`) or writing
//! shared storage into a field is accepted at construction/assignment time.
//! Provenance is tracked per `PlaceKey` across construction and field writes,
//! and unknown or aliased provenance stays conservative, so aliased siblings
//! collide at `SEM052:mutable_borrow_conflict` and
//! `SEM057:kernel_argument_overlap` when borrowed or passed together.
//! Distinct storage (`ws.a` / `ws.b`) keeps sibling fields disjoint.

use crate::SemanticErrorKind;
use crate::test_support::{AnalyzedFixture, analyze_source_with_config};
use radix_diagnostics::DiagnosticId;

const PRELUDE: &str = r#"
class Pair {
    mut tf32[2, 2] a
    mut tf32[2, 2] b
}

class RoPair {
    let tf32[2, 2] a
    let tf32[2, 2] b
}

class MixedPair {
    mut tf32[2, 2] a
    let tf32[2, 2] b
}

class Nest {
    mut Pair inner
    mut Pair other
}

fn take_two_mut(mut tf32[2, 2] a, mut tf32[2, 2] b) → void {
    a ⇇ b
}

fn take_ref_mut(ref tf32[2, 2] a, mut tf32[2, 2] b) → void {
    b ⇇ a
}

@ kernel
@ public
fn k_two_mut(tf32[2, 2] src, mut tf32[2, 2] a, mut tf32[2, 2] b) → void {
    a ⇇ src
    b ⇇ src
}

@ kernel
@ public
fn k_read_write(tf32[2, 2] a, mut tf32[2, 2] b) → void {
    b ⇇ a
}

@ kernel
@ public
fn k_read_read(tf32[2, 2] a, tf32[2, 2] b) → void {
    let f32 v ← a[[0, 0]] + b[[0, 0]]
}
"#;

/// The fixtures are written in the English surface.
fn analyze_en(source: &str) -> AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    analyze_source_with_config(source, config)
}

fn program(functions: &str, body: &str) -> String {
    format!(
        r#"{PRELUDE}{functions}
main {{
    let list<f32> flat ← [1.0, 2.0, 3.0, 4.0]
    mut tf32[2, 2] t ← flat ↦ tf32[2, 2]
    mut tf32[2, 2] w ← flat ↦ tf32[2, 2]
    mut tf32[2, 2] src ← flat ↦ tf32[2, 2]
{body}
}}
"#
    )
}

fn errors(functions: &str, body: &str) -> Vec<(SemanticErrorKind, Option<DiagnosticId>)> {
    analyze_en(&program(functions, body))
        .result
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .map(|diagnostic| (diagnostic.kind.clone(), diagnostic.diagnostic_id))
        .collect()
}

fn assert_accepts(functions: &str, body: &str) {
    let found = errors(functions, body);
    assert!(found.is_empty(), "expected no errors, got: {found:?}");
}

fn assert_rejects_borrow(functions: &str, body: &str) {
    let found = errors(functions, body);
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::MutableBorrowConflict
                && *id == Some(DiagnosticId::MutableBorrowConflict)
        }),
        "expected SEM052 MutableBorrowConflict, got: {found:?}"
    );
}

fn assert_rejects_kernel(functions: &str, body: &str) {
    let found = errors(functions, body);
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::ModeMismatch
                && *id == Some(DiagnosticId::KernelArgumentOverlap)
        }),
        "expected SEM057 KernelArgumentOverlap, got: {found:?}"
    );
}

// =============================================================================
// Construction and field assignment alone are accepted (prior work / prior work)
// =============================================================================

#[test]
fn constructing_record_with_shared_writable_fields_is_accepted() {
    assert_accepts("", "    mut Pair p ← Pair { a = t, b = t }");
}

#[test]
fn constructing_mixed_record_with_shared_storage_is_accepted() {
    assert_accepts("", "    let MixedPair p ← MixedPair { a = t, b = t }");
}

#[test]
fn constructing_record_with_aliased_tensor_is_accepted() {
    assert_accepts(
        "",
        "    mut tf32[2, 2] u ← t\n    let Pair p ← Pair { a = t, b = u }",
    );
}

#[test]
fn constructor_returning_one_parameter_in_both_fields_is_accepted() {
    let functions = r"
fn mk(tf32[2, 2] a) → Pair {
    return Pair { a = a, b = a }
}
";
    assert_accepts(functions, "    let Pair p ← mk(t)");
}

#[test]
fn field_write_sharing_sibling_storage_alone_is_accepted() {
    assert_accepts("", "    mut Pair q ← Pair { a = t, b = w }\n    q.b ← t");
}

#[test]
fn reading_both_aliased_siblings_in_kernel_is_accepted() {
    assert_accepts(
        "",
        "    mut Pair p ← Pair { a = t, b = t }\n    k_read_read(p.a, p.b)",
    );
}

// =============================================================================
// Aliased siblings collide at SEM052 / SEM057
// =============================================================================

#[test]
fn shared_literal_siblings_collide_at_mutable_borrow_and_kernel_call() {
    assert_rejects_borrow(
        "",
        "    mut Pair p ← Pair { a = t, b = t }\n    take_two_mut(mut p.a, mut p.b)",
    );
    assert_rejects_kernel(
        "",
        "    mut Pair p ← Pair { a = t, b = t }\n    k_two_mut(src, mut p.a, mut p.b)",
    );
    assert_rejects_kernel(
        "",
        "    mut Pair p ← Pair { a = t, b = t }\n    k_read_write(p.a, mut p.b)",
    );
}

#[test]
fn shared_mixed_record_siblings_collide_at_ref_and_kernel_call() {
    assert_rejects_borrow(
        "",
        "    mut MixedPair p ← MixedPair { a = t, b = t }\n    take_ref_mut(p.b, mut p.a)",
    );
    assert_rejects_kernel(
        "",
        "    mut MixedPair p ← MixedPair { a = t, b = t }\n    k_read_write(p.b, mut p.a)",
    );
}

#[test]
fn constructor_with_aliased_arguments_remains_conservative_at_calls() {
    let functions = r"
fn make_pair(tf32[2, 2] a, tf32[2, 2] b) → Pair {
    return Pair { a = a, b = b }
}
";
    assert_accepts(functions, "    mut Pair p ← make_pair(t, t)");
    assert_rejects_kernel(
        functions,
        "    mut Pair p ← make_pair(t, t)\n    k_two_mut(src, mut p.a, mut p.b)",
    );
    assert_rejects_borrow(
        functions,
        "    mut Pair p ← make_pair(t, t)\n    take_two_mut(mut p.a, mut p.b)",
    );
}

#[test]
fn aliased_local_in_literal_collides_at_call() {
    assert_rejects_borrow(
        "",
        "    mut tf32[2, 2] u ← t\n    mut Pair p ← Pair { a = t, b = u }\n    take_two_mut(mut p.a, mut p.b)",
    );
    assert_rejects_kernel(
        "",
        "    mut tf32[2, 2] u ← t\n    mut Pair p ← Pair { a = t, b = u }\n    k_two_mut(src, mut p.a, mut p.b)",
    );
}

#[test]
fn shared_literal_siblings_collide_through_region_borrows() {
    let found = errors(
        "",
        "    mut Pair p ← Pair { a = t, b = t }\n    mut mut tf32[2, 2] pa ← p.a\n    mut mut tf32[2, 2] pb ← p.b\n    pa ⇇ pb",
    );
    assert!(
        found.iter().any(|(kind, id)| {
            *kind == SemanticErrorKind::MutableBorrowConflict
                && *id == Some(DiagnosticId::MutableBorrowConflict)
        }),
        "expected SEM052 MutableBorrowConflict, got: {found:?}"
    );
}

#[test]
fn field_write_making_siblings_alias_collides_at_call() {
    assert_rejects_borrow(
        "",
        "    mut Pair q ← Pair { a = t, b = w }\n    q.b ← t\n    take_two_mut(mut q.a, mut q.b)",
    );
    assert_rejects_kernel(
        "",
        "    mut Pair q ← Pair { a = t, b = w }\n    q.b ← t\n    k_two_mut(src, mut q.a, mut q.b)",
    );
}

#[test]
fn conditional_field_write_making_siblings_may_alias_collides_at_call() {
    assert_rejects_borrow(
        "",
        "    mut Pair q ← Pair { a = t, b = w }\n    if true {\n        q.b ← t\n    }\n    take_two_mut(mut q.a, mut q.b)",
    );
    assert_rejects_kernel(
        "",
        "    mut Pair q ← Pair { a = t, b = w }\n    if true {\n        q.b ← t\n    }\n    k_two_mut(src, mut q.a, mut q.b)",
    );
}

#[test]
fn field_write_reading_sibling_field_on_mut_param_collides_at_call() {
    let functions = r"
fn write_and_borrow(mut Pair p) → void {
    p.a ← p.b
    take_two_mut(mut p.a, mut p.b)
}
";
    assert_rejects_borrow(
        functions,
        "    mut Pair p ← Pair { a = t, b = w }\n    write_and_borrow(mut p)",
    );
}

#[test]
fn field_write_reading_alias_of_sibling_field_collides_at_call() {
    let functions = r"
fn write_and_borrow(mut Pair p) → void {
    let tf32[2, 2] x ← p.b
    p.a ← x
    take_two_mut(mut p.a, mut p.b)
}
";
    assert_rejects_borrow(
        functions,
        "    mut Pair p ← Pair { a = t, b = w }\n    write_and_borrow(mut p)",
    );
}

#[test]
fn field_write_from_call_reading_record_collides_at_call() {
    let functions = r"
fn get_b(ref Pair p) → tf32[2, 2] {
    return p.b
}

fn write_and_borrow(mut Pair p) → void {
    p.a ← get_b(p)
    take_two_mut(mut p.a, mut p.b)
}
";
    assert_rejects_borrow(
        functions,
        "    mut Pair p ← Pair { a = t, b = w }\n    write_and_borrow(mut p)",
    );
}

#[test]
fn forwarded_read_only_record_fields_sharing_storage_collide_at_call() {
    assert_rejects_borrow(
        "",
        "    let RoPair r ← RoPair { a = t, b = t }\n    mut Pair p ← Pair { a = r.a, b = r.b }\n    take_two_mut(mut p.a, mut p.b)",
    );
    assert_rejects_kernel(
        "",
        "    let RoPair r ← RoPair { a = t, b = t }\n    mut Pair p ← Pair { a = r.a, b = r.b }\n    k_two_mut(src, mut p.a, mut p.b)",
    );
}

#[test]
fn rebinding_source_tensor_preserves_sibling_aliasing_in_record() {
    assert_rejects_borrow(
        "",
        "    mut Pair p ← Pair { a = t, b = t }\n    t ← w\n    take_two_mut(mut p.a, mut p.b)",
    );
    assert_rejects_kernel(
        "",
        "    mut Pair p ← Pair { a = t, b = t }\n    t ← w\n    k_two_mut(src, mut p.a, mut p.b)",
    );
}

#[test]
fn nested_record_literal_with_shared_inner_fields_collides_at_call() {
    assert_rejects_kernel(
        "",
        "    mut Nest n ← Nest { inner = Pair { a = t, b = t }, other = Pair { a = w, b = src } }\n    k_two_mut(w, mut n.inner.a, mut n.inner.b)",
    );
}

#[test]
fn call_result_record_borrowing_both_fields_mutably_is_rejected() {
    let functions = r"
fn mk(tf32[2, 2] a, tf32[2, 2] b) → Pair {
    return Pair { a = a, b = b }
}
";
    assert_rejects_borrow(
        functions,
        "    mut Pair q ← mk(t, t)\n    take_two_mut(mut q.a, mut q.b)",
    );
    assert_rejects_kernel(
        functions,
        "    mut Pair q ← mk(t, t)\n    k_two_mut(src, mut q.a, mut q.b)",
    );
}

#[test]
fn mut_field_and_its_underlying_tensor_collide_in_either_order() {
    assert_rejects_borrow(
        "",
        "    mut Pair p ← Pair { a = t, b = w }\n    take_two_mut(mut p.a, mut t)",
    );
    assert_rejects_borrow(
        "",
        "    mut Pair p ← Pair { a = t, b = w }\n    take_two_mut(mut t, mut p.a)",
    );
}

// =============================================================================
// Distinct storage stays disjoint
// =============================================================================

#[test]
fn distinct_storage_siblings_are_disjoint_at_borrow_and_kernel_call() {
    assert_accepts(
        "",
        "    mut Pair p ← Pair { a = t, b = w }\n    take_two_mut(mut p.a, mut p.b)\n    k_two_mut(src, mut p.a, mut p.b)",
    );
}

#[test]
fn copied_field_is_disjoint_from_original_sibling() {
    assert_accepts(
        "",
        "    mut tf32[2, 2] u ← copy t\n    mut Pair p ← Pair { a = u, b = t }\n    take_two_mut(mut p.a, mut p.b)\n    k_two_mut(src, mut p.a, mut p.b)",
    );
}

#[test]
fn inline_fresh_tensor_in_literal_is_disjoint_from_original_sibling() {
    assert_accepts(
        "",
        "    mut Pair p ← Pair { a = flat ↦ tf32[2, 2], b = t }\n    take_two_mut(mut p.a, mut p.b)\n    k_two_mut(src, mut p.a, mut p.b)",
    );
}

#[test]
fn must_field_write_with_distinct_tensor_restores_disjointness() {
    assert_accepts(
        "",
        "    mut Pair p ← Pair { a = t, b = t }\n    p.b ← w\n    take_two_mut(mut p.a, mut p.b)\n    k_two_mut(src, mut p.a, mut p.b)",
    );
}

#[test]
fn mut_record_parameter_sibling_fields_are_disjoint() {
    let functions = r"
fn run_pair(mut Pair ws, tf32[2, 2] x) → void {
    take_two_mut(mut ws.a, mut ws.b)
    k_two_mut(x, mut ws.a, mut ws.b)
}
";
    assert_accepts(
        functions,
        "    mut Pair ws ← Pair { a = t, b = w }\n    run_pair(mut ws, src)",
    );
}

#[test]
fn constructor_returns_two_distinct_shared_parameters() {
    let functions = r"
fn mk(tf32[2, 2] a, tf32[2, 2] b) → Pair {
    return Pair { a = a, b = b }
}
";
    assert_accepts(functions, "    let Pair p ← mk(t, w)");
}

#[test]
fn read_only_fields_may_share_storage() {
    assert_accepts("", "    let RoPair r ← RoPair { a = t, b = t }");
}

// =============================================================================
// A may-rebind field write keeps its own place as retained provenance, but a
// whole-record borrow must not surface that contained field as separate
// storage: `store(mut r)` would otherwise conflict with `r.status` itself.
// =============================================================================

const MAY_FIELD_WRITE_PRELUDE: &str = r#"
class Diagnostic {
    mut f64 residual
    mut string status
}

fn empty_diagnostic() → Diagnostic {
    return Diagnostic { residual = 0.0, status = "not_assessed" }
}

fn store_state(f64 value, mut Diagnostic result) → void {
    result.residual ← value
}

fn store_other(f64 value, mut Diagnostic result) → void {
    result.residual ← result.residual + value
}

fn bump_field(mut f64 value) → void {
    value ← value + 1.0
}
"#;

#[test]
fn conditional_literal_field_write_keeps_whole_record_mutable_argument_legal() {
    assert_accepts(
        MAY_FIELD_WRITE_PRELUDE,
        "    mut Diagnostic result ← empty_diagnostic()\n    if result.residual ≺ 1.0 {\n        result.status ← \"invalid\"\n    }\n    store_state(2.0, mut result)\n    store_other(3.0, mut result)",
    );
}

#[test]
fn unconditional_literal_field_write_keeps_whole_record_mutable_argument_legal() {
    assert_accepts(
        MAY_FIELD_WRITE_PRELUDE,
        "    mut Diagnostic result ← empty_diagnostic()\n    result.status ← \"invalid\"\n    store_state(2.0, mut result)",
    );
}

#[test]
fn conditional_field_write_keeps_sibling_field_argument_legal() {
    assert_accepts(
        MAY_FIELD_WRITE_PRELUDE,
        "    mut Diagnostic result ← empty_diagnostic()\n    if result.residual ≺ 1.0 {\n        result.status ← \"invalid\"\n    }\n    bump_field(mut result.residual)",
    );
}

#[test]
fn whole_record_and_its_field_in_one_call_still_conflict() {
    let functions = format!(
        "{MAY_FIELD_WRITE_PRELUDE}
fn store_pair(mut Diagnostic record, mut string field) → void {{
    record.status ← copy field
}}
"
    );
    assert_rejects_borrow(
        &functions,
        "    mut Diagnostic result ← empty_diagnostic()\n    if result.residual ≺ 1.0 {\n        result.status ← \"invalid\"\n    }\n    store_pair(mut result, mut result.status)",
    );
}
