//! Rational text conversion and JSON exclusion through semantic analysis.

use crate::test_support::{assert_accepts_la, assert_rejects_with_id_la};
use radix_diagnostics::DiagnosticId;

#[test]
fn rational_text_rows_and_json_exclusions() {
    for text in ["textus", "ascii"] {
        assert_accepts_la(&format!(
            "functio f({text} s, rationalis fallback) → rationalis {{ redde s ↦ rationalis ⊥ fallback }}"
        ));
        assert_accepts_la(&format!(
            "functio f({text} s) → rationalis ⇥ textus {{ redde s ↦ rationalis }}"
        ));
        assert_accepts_la(&format!(
            "functio f(rationalis r) → {text} {{ redde r ↦ {text} }}"
        ));
        assert_rejects_with_id_la(
            &format!("functio f({text} s) → rationalis {{ redde s ↦ rationalis }}"),
            DiagnosticId::FailableConversionRequiresHandler,
        );
    }
    assert_accepts_la("functio f(textus s) → vacuum { sit _ r ← capta { s ↦ rationalis } nota r }");
    assert_accepts_la(
        "functio f(textus s, rationalis fallback) → rationalis { fac { redde s ↦ rationalis } cape err { redde fallback } }",
    );
    for (source, target) in [
        ("rationalis", "json"),
        ("json", "rationalis"),
        ("lista<rationalis>", "json"),
        ("json", "lista<rationalis>"),
    ] {
        assert_rejects_with_id_la(
            &format!("functio f({source} x) → {target} {{ redde x ↦ {target} }}"),
            DiagnosticId::UnsupportedConversion,
        );
    }
    assert_rejects_with_id_la(
        "@ json\ngenus Bad { varia lista<rationalis> value }",
        DiagnosticId::JsonClassFieldTypeUnsupported,
    );
    assert_accepts_la(
        "@ json\ngenus Good { varia textus value }\nfunctio f(rationalis r) → Good { redde Good { value = r ↦ textus } }",
    );
}
