#![cfg(feature = "private-tests")]
//! Regression coverage for tensor element relaxation — non-numeric element types in tensor construction and arithmetic.
//!
//! These tests prove that tensor<text> construction via `structa`/`accipe` is
//! accepted while elementwise arithmetic on non-numeric tensor elements is
//! rejected with a targeted diagnostic.

use radix_diagnostics::DiagnosticId;
use radix_target::Target;

fn compile(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

fn rejects_with_id(result: &crate::SemanticResult, expected: DiagnosticId) {
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(expected)),
        "expected diagnostic {expected:?}, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn tensor_text_plus_rejects() {
    rejects_with_id(
        &compile(
            r#"incipit {
  sit lista<textus> flat ← ["a", "b", "c"]
  sit tensor<textus, [3]> left ← flat ↦ tensor<textus, [3]>
  sit tensor<textus, [3]> right ← flat ↦ tensor<textus, [3]>
  sit _ sum ← left + right
}"#,
        ),
        DiagnosticId::TensorArithmeticNumericElementRequired,
    );
}

#[test]
fn tensor_textus_construction_and_accipe_typecheck() {
    // The corpus fixture reads one text element through `accipe`. A plain tensor read
    // has no absent element, so it takes no `vel` fallback: the fixture must analyze
    // on both analysis routes as written.
    let corpus = include_str!(
        "../../../../../corpus/behavior/element-relaxation/tensor-textus-construction-and-accipe-typecheck/main.fab"
    );
    let source = corpus.split_once("+++ faber\n").unwrap().1;
    for target in [Target::MirClif, Target::HirRust] {
        let fixture = crate::test_support::analyze_source_for_target_la(source, target);
        assert!(
            fixture.result.success(),
            "{target:?}: {:?}",
            fixture.result.diagnostics
        );
    }
}
