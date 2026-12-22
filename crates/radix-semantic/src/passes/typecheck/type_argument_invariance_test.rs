//! Type-argument positions are invariant (ruling 21 row 25, ruling 51 A7).
//!
//! A `list<u8>` is not a `list<int>`: if it were, the same storage could be
//! written through the `list<int>` name with 300, which the `u8` cell must
//! never hold. The store policy belongs to the destination cell, and a whole
//! container is not a read, so it needs `↦`. A container built fresh from a
//! literal is different: each element is a store into the element type.

use crate::test_support;
use radix_diagnostics::DiagnosticId;

fn analyze_en(source: &str) -> test_support::AnalyzedFixture {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    test_support::analyze_source_with_config(source, config)
}

/// The error diagnostic IDs reported for `source`, empty when it checks.
fn error_ids(source: &str) -> Vec<DiagnosticId> {
    let result = analyze_en(source);
    result
        .diagnostics
        .iter()
        .filter(|err| err.is_error())
        .filter_map(|err| err.diagnostic_id)
        .collect()
}

fn rejects(source: &str) {
    let ids = error_ids(source);
    assert!(
        ids.iter().any(|id| matches!(
            id,
            DiagnosticId::InitializerAnnotationMismatch
                | DiagnosticId::SemanticArgumentTypeMismatch
                | DiagnosticId::ReturnTypeMismatch
                | DiagnosticId::AssignmentTypeMismatch
                | DiagnosticId::ExpressionTypeMismatch
        )),
        "expected a type mismatch, got {ids:?} for:\n{source}"
    );
}

#[test]
fn narrow_list_aliased_as_wide_list_is_refused() {
    // The aliasing case: both names would share the storage.
    rejects(
        "main {\n    let list<u8> small ← [1, 2]\n    mut list<signed> big ← small\n    big.append(300)\n}",
    );
}

#[test]
fn wide_list_into_narrow_list_is_refused() {
    rejects("main {\n    let list<signed> big ← [1, 2]\n    let list<u8> small ← big\n}");
}

#[test]
fn list_argument_of_another_width_is_refused() {
    rejects(
        "fn takes(list<signed> xs) → signed {\n    return xs.length()\n}\nmain {\n    let list<u8> ys ← [1, 2]\n    print takes(ys)\n}",
    );
}

#[test]
fn list_return_of_another_width_is_refused() {
    rejects("fn back(list<u8> xs) → list<signed> {\n    return xs\n}\nmain { }");
}

#[test]
fn map_value_and_key_of_another_width_are_refused() {
    rejects("fn f(map<string, u8> m) → map<string, signed> {\n    return m\n}\nmain { }");
    rejects("fn f(map<u8, string> m) → map<signed, string> {\n    return m\n}\nmain { }");
}

#[test]
fn set_queue_stack_of_another_width_are_refused() {
    for kind in ["set", "queue", "stack"] {
        rejects(&format!(
            "fn f({kind}<u8> c) → {kind}<signed> {{\n    return c\n}}\nmain {{ }}"
        ));
    }
}

#[test]
fn tensor_element_of_another_width_is_refused() {
    rejects("fn f(tensor<f32, [2]> t) → tensor<f64, [2]> {\n    return t\n}\nmain { }");
}

#[test]
fn tuple_members_of_another_width_are_refused() {
    rejects("fn f(tuple<u8, signed> t) → tuple<signed, signed> {\n    return t\n}\nmain { }");
}

#[test]
fn function_types_of_another_width_are_refused() {
    rejects(
        "fn narrow(u8 x) → u8 {\n    return x\n}\nmain {\n    let (signed) → signed f ← narrow\n}",
    );
}

#[test]
fn named_list_keeps_its_element_type_at_a_call() {
    // Only a fresh result adopts the destination element type. A named
    // `list<int>` is never passed where `list<u16>` is wanted.
    rejects(
        "fn takes(list<u16> xs) → signed {\n    return xs.length()\n}\nmain {\n    let list<signed> a ← [1, 2]\n    print takes(a)\n}",
    );
}
