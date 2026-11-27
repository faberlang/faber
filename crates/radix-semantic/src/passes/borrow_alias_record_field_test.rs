//! Record-field exclusivity: two sibling tensor fields of one record, at least
//! one writable (`mut`/`varia`), must not name one storage. The check runs at
//! struct literals and at field writes and reports `record_field_overlap`.
//! Read-only sibling fields, independent storage, and `copy`/`materialize()`
//! independence stay legal. These tests assert the code and issue only.

use crate::test_support::{AnalyzedFixture, analyze_source_with_config, issue};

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
    mut tf32[2, 2] xs ← flat ↦ tf32[2, 2]
{body}
}}
"#
    )
}

fn issues(source: &str) -> Vec<String> {
    analyze_en(source)
        .result
        .diagnostics
        .iter()
        .filter(|diagnostic| diagnostic.is_error())
        .map(|diagnostic| issue(diagnostic).unwrap_or_default().to_string())
        .collect()
}

fn assert_rejects(functions: &str, body: &str) {
    let found = issues(&program(functions, body));
    assert!(
        found.iter().any(|issue| issue == "record_field_overlap"),
        "expected record_field_overlap, got: {found:?}"
    );
}

fn assert_accepts(functions: &str, body: &str) {
    let found = issues(&program(functions, body));
    assert!(
        !found.iter().any(|issue| issue == "record_field_overlap"),
        "did not expect record_field_overlap, got: {found:?}"
    );
}

// =============================================================================
// Rejected
// =============================================================================

#[test]
fn literal_holds_one_tensor_in_both_writable_fields() {
    assert_rejects("", "    let Pair p ← Pair { a = t, b = t }");
}

#[test]
fn writable_field_may_not_share_a_read_only_sibling() {
    // The `modifier` (`varia` here) is what marks a field writable: the plain
    // `let` sibling is read-only after construction, but the two tensors still
    // may not name one storage while `a` stays writable.
    assert_rejects("", "    let MixedPair p ← MixedPair { a = t, b = t }");
}

#[test]
fn literal_holds_a_tensor_and_its_alias() {
    assert_rejects(
        "",
        "    mut tf32[2, 2] u ← t\n    let Pair p ← Pair { a = t, b = u }",
    );
}

#[test]
fn literal_holds_the_same_indexed_element_twice() {
    assert_rejects(
        "",
        "    let Pair p ← Pair { a = xs[[0, 0]], b = xs[[0, 0]] }",
    );
}

#[test]
fn two_field_writes_share_a_parameter() {
    let functions = r"
fn write(ref Pair p, tf32[2, 2] a) → void {
    let tf32[2, 2] x ← a
    p.a ← a
    p.b ← x
}
";
    assert_rejects(
        functions,
        "    mut Pair p ← Pair { a = t, b = w }\n    write(p, t)",
    );
}

#[test]
fn two_field_writes_share_a_local() {
    assert_rejects(
        "",
        "    mut Pair p ← Pair { a = t, b = w }\n    p.a ← t\n    p.b ← t",
    );
}

#[test]
fn field_write_reuses_storage_after_a_literal_bind() {
    assert_rejects("", "    mut Pair q ← Pair { a = t, b = w }\n    q.b ← t");
}

#[test]
fn field_write_reads_the_sibling_field() {
    let functions = r"
fn write(ref Pair p) → void {
    p.a ← p.b
}
";
    assert_rejects(
        functions,
        "    mut Pair p ← Pair { a = t, b = w }\n    write(p)",
    );
}

#[test]
fn field_write_reads_an_alias_of_the_sibling_field() {
    let functions = r"
fn write(ref Pair p) → void {
    let tf32[2, 2] x ← p.b
    p.a ← x
}
";
    assert_rejects(
        functions,
        "    mut Pair p ← Pair { a = t, b = w }\n    write(p)",
    );
}

#[test]
fn field_write_from_a_call_reading_the_record() {
    let functions = r"
fn get_b(ref Pair p) → tf32[2, 2] {
    return p.b
}

fn write(ref Pair p) → void {
    p.a ← get_b(p)
}
";
    assert_rejects(
        functions,
        "    mut Pair p ← Pair { a = t, b = w }\n    write(p)",
    );
}

#[test]
fn constructor_returns_one_parameter_in_both_fields() {
    let functions = r"
fn mk(tf32[2, 2] a) → Pair {
    return Pair { a = a, b = a }
}
";
    assert_rejects(functions, "    mk(t)");
}

#[test]
fn call_result_record_borrowing_both_fields_mutably_is_rejected() {
    let functions = r"
fn mk(tf32[2, 2] a, tf32[2, 2] b) → Pair {
    return Pair { a = a, b = b }
}

fn f(mut tf32[2, 2] a, mut tf32[2, 2] b) → void {
    a ⇇ b
}
";
    let found: Vec<(crate::SemanticErrorKind, String)> = analyze_en(&program(
        functions,
        "    mut Pair q ← mk(t, t)\n    f(mut q.a, mut q.b)",
    ))
    .result
    .diagnostics
    .iter()
    .filter(|diagnostic| diagnostic.is_error())
    .map(|diagnostic| {
        (
            diagnostic.kind.clone(),
            issue(diagnostic).unwrap_or_default().to_string(),
        )
    })
    .collect();
    assert!(
        found.iter().any(|(kind, issue)| {
            *kind == crate::SemanticErrorKind::MutableBorrowConflict
                && issue == "mutable_borrow_conflict"
        }),
        "expected SEM052 mutable_borrow_conflict, got: {found:?}"
    );
    assert!(
        !found
            .iter()
            .any(|(_, issue)| issue == "record_field_overlap"),
        "mk itself should not trigger record_field_overlap, got: {found:?}"
    );
}

// =============================================================================
// Accepted
// =============================================================================

#[test]
fn constructor_returns_two_distinct_shared_parameters() {
    let functions = r"
fn mk(tf32[2, 2] a, tf32[2, 2] b) → Pair {
    return Pair { a = a, b = b }
}
";
    assert_accepts(functions, "    mk(t, w)");
}

#[test]
fn constructor_returns_two_distinct_de_parameters() {
    let functions = r"
fn mk(ref tf32[2, 2] a, ref tf32[2, 2] b) → Pair {
    return Pair { a = a, b = b }
}
";
    assert_accepts(functions, "    mk(t, w)");
}

#[test]
fn independent_locals_are_disjoint() {
    assert_accepts("", "    let Pair p ← Pair { a = t, b = w }");
}

#[test]
fn copied_value_is_independent() {
    assert_accepts(
        "",
        "    mut tf32[2, 2] u ← copy t\n    let Pair p ← Pair { a = u, b = t }",
    );
}

#[test]
fn two_exclusive_parameters_are_disjoint() {
    let functions = r"
fn mk(mut tf32[2, 2] a, mut tf32[2, 2] b) → Pair {
    return Pair { a = a, b = b }
}
";
    assert_accepts(functions, "    mk(mut t, mut w)");
}

#[test]
fn one_exclusive_parameter_is_enough() {
    let functions = r"
fn mk(mut tf32[2, 2] a, tf32[2, 2] b) → Pair {
    return Pair { a = a, b = b }
}
";
    assert_accepts(functions, "    mk(mut t, w)");
}

#[test]
fn constructor_copies_its_parameters() {
    let functions = r"
fn mk(tf32[2, 2] a, tf32[2, 2] b) → Pair {
    let tf32[2, 2] ca ← copy a
    let tf32[2, 2] cb ← copy b
    return Pair { a = ca, b = cb }
}
";
    assert_accepts(functions, "    mk(t, w)");
}

#[test]
fn fields_of_one_record_are_disjoint() {
    let functions = r"
fn read(ref Pair p) → void {
    let Pair q ← Pair { a = p.a, b = p.b }
}
";
    assert_accepts(
        functions,
        "    mut Pair p ← Pair { a = t, b = w }\n    read(p)",
    );
}

#[test]
fn source_record_fields_control_divergence_classification() {
    assert_rejects(
        "",
        "    let RoPair r ← RoPair { a = t, b = t }\n    let Pair p ← Pair { a = r.a, b = r.b }",
    );
}

#[test]
fn read_only_fields_may_share_storage() {
    assert_accepts("", "    let RoPair r ← RoPair { a = t, b = t }");
}

#[test]
fn independent_storage_needs_no_read_only_field() {
    assert_accepts("", "    let MixedPair m ← MixedPair { a = t, b = w }");
}
