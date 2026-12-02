//! Typecheck laws for the sort expression (need, rulings O1 to O5).

use radix_diagnostics::DiagnosticId;

fn compile(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

fn rejects_with_id(result: &crate::SemanticResult, id: DiagnosticId) {
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.is_error() && diag.diagnostic_id == Some(id)),
        "expected diagnostic {id:?} ({}), got: {:?}",
        id.code(),
        result.diagnostics
    );
}

#[test]
fn sort_ref_on_a_list_or_a_set_is_refused_by_name() {
    rejects_with_id(
        &compile(
            "functio f(lista<numerus> xs) {\n    sit lista<numerus> a ← ordinata via ascendens de xs\n}\n",
        ),
        DiagnosticId::SortRefRequiresMap,
    );
    rejects_with_id(
        &compile(
            "functio f(copia<numerus> s) {\n    sit lista<numerus> a ← ordinata via ascendens de s\n}\n",
        ),
        DiagnosticId::SortRefRequiresMap,
    );
}

#[test]
fn sort_unordered_elements_and_keys_are_refused_by_name() {
    rejects_with_id(
        &compile(
            "functio f(lista<lista<numerus>> xs) {\n    sit lista<lista<numerus>> a ← ordinata via ascendens ex xs\n}\n",
        ),
        DiagnosticId::SortSourceUnordered,
    );
    rejects_with_id(
        &compile(
            "functio f(lista<numerus> xs) {\n    sit lista<numerus> a ← ordinata via ascendens ex xs sit p {\n        redde [p]\n    }\n}\n",
        ),
        DiagnosticId::SortKeyUnordered,
    );
}
