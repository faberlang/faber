//! Ledger type resolution and the operation refusal (prior work, unit L1).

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
        &compile("functio f(tabulae<fractus, signatus> l) {\n}\n"),
        DiagnosticId::MapKeyNotHashable,
    );
}

#[test]
fn ledger_ops_loop_shape_change_still_refused() {
    rejects_with_id(
        &compile(
            "incipit {\n    varia tabulae<textus, signatus> m ← vacua\n    itera de m sit k {\n        m.pone(k, 1)\n    }\n}\n",
        ),
        DiagnosticId::LoopCollectionShapeChange,
    );
}

#[test]
fn ledger_equality_against_map_is_refused() {
    rejects_with_id(
        &compile(
            "functio f(tabulae<textus, signatus> a, tabula<textus, signatus> b) → bivalens {\n    redde a ≡ b\n}\n",
        ),
        DiagnosticId::EqualityExactTypesRequired,
    );
}

#[test]
fn ledger_literal_map_to_ledger_stays_a_mismatch() {
    rejects_with_id(
        &compile(
            "functio f() {\n    varia tabula<textus, signatus> m ← { \"a\": 1 }\n    varia tabulae<textus, signatus> x ← m\n}\n",
        ),
        DiagnosticId::InitializerAnnotationMismatch,
    );
}

#[test]
fn ledger_ascription_source_diagnostic_takes_precedence() {
    for source in [
        "incipit { sit lista<signatus> xs ← [1] sit _ ys ← xs ∷ tabulae<textus, signatus> }",
        "incipit { sit lista<signatus> xs ← [1] sit tabulae<textus, signatus> ys ← xs ∷ tabulae<textus, signatus> }",
    ] {
        let result = compile(source);
        let errors: Vec<_> = result
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.diagnostic_id)
            .collect();
        assert_eq!(
            errors,
            vec![Some(DiagnosticId::VerteSourceNotConstructor)],
            "{source}"
        );
    }
}

#[test]
fn ledger_ascription_valid_source_still_refused_by_gate() {
    let result = compile(
        "functio f(tabulae<textus, signatus> x) { sit _ y ← x ∷ tabulae<textus, signatus> }",
    );
    rejects_with_id(&result, DiagnosticId::LedgerOperationNotImplemented);
}
