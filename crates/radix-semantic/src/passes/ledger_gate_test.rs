//! Ledger type resolution and the operation refusal (need, unit L1).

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
            .any(|diag| diag.diagnostic_id == Some(id)),
        "expected diagnostic {id:?}, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn ledger_key_follows_the_map_hashable_rule() {
    rejects_with_id(
        &compile("functio f(tabulae<fractus, numerus> l) {\n}\n"),
        DiagnosticId::MapKeyNotHashable,
    );
}

#[test]
fn ledger_ops_loop_shape_change_still_refused() {
    rejects_with_id(
        &compile(
            "incipit {\n    varia tabulae<textus, numerus> m ← vacua\n    itera de m sit k {\n        m.pone(k, 1)\n    }\n}\n",
        ),
        DiagnosticId::LoopCollectionShapeChange,
    );
}

#[test]
fn ledger_equality_against_map_is_refused() {
    rejects_with_id(
        &compile(
            "functio f(tabulae<textus, numerus> a, tabula<textus, numerus> b) → bivalens {\n    redde a ≡ b\n}\n",
        ),
        DiagnosticId::EqualityExactTypesRequired,
    );
}

#[test]
fn ledger_literal_map_to_ledger_stays_a_mismatch() {
    rejects_with_id(
        &compile(
            "functio f() {\n    varia tabula<textus, numerus> m ← { \"a\": 1 }\n    varia tabulae<textus, numerus> x ← m\n}\n",
        ),
        DiagnosticId::InitializerAnnotationMismatch,
    );
}
