//! Closed-set resolution and narrowing for record/tensor family patterns.

use radix_diagnostics::DiagnosticId;

use crate::{SemanticError, SemanticErrorKind, test_support};

fn family_diagnostic(source: &str, expected: DiagnosticId) -> SemanticError {
    let fixture = test_support::analyze_source_la(source);
    fixture
        .diagnostics
        .iter()
        .find(|diagnostic| {
            diagnostic.kind == SemanticErrorKind::TypeMismatch
                && test_support::has_id(diagnostic, expected)
        })
        .cloned()
        .unwrap_or_else(|| panic!("expected SEM010 {expected:?}: {:?}", fixture.diagnostics))
}

#[test]
fn record_family_binds_the_single_matching_record_member() {
    let fixture = test_support::analyze_source_la(
        r"functio probe(ratio<x: signatus> ∪ signatus input) → signatus {
    discerne input {
        casu ratio ut r { redde r.x }
        casu signatus { redde input }
    }
}",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
}

#[test]
fn tensor_family_binds_the_single_matching_tensor_member() {
    let fixture = test_support::analyze_source_la(
        r"functio probe(tensor<f32, [2]> ∪ signatus input) → signatus {
    discerne input {
        casu tensor ut t { redde t.rank() }
        casu signatus { redde input }
    }
}",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
}

#[test]
fn family_with_no_closed_set_member_reports_structured_closed_set_diagnostic() {
    let error = family_diagnostic(
        r"functio probe(signatus ∪ tensor<f32, [2]> input) → vacuum {
    discerne input {
        casu ratio ut r { tacet }
        casu _ { tacet }
    }
}",
        DiagnosticId::MatchPatternNotInClosedSet,
    );
    assert_eq!(
        crate::catalog_semantic::semantic_spec(error.kind).code,
        "SEM010"
    );
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "pattern" && arg.value == "record")
    );
    assert!(error.args.iter().any(|arg| arg.name == "scrutinee"));
}

#[test]
fn family_with_several_closed_set_members_reports_ambiguity() {
    let error = family_diagnostic(
        r"functio probe(ratio<x: signatus> ∪ ratio<y: signatus> input) → vacuum {
    discerne input {
        casu ratio ut r { tacet }
        casu _ { tacet }
    }
}",
        DiagnosticId::MatchFamilyPatternAmbiguous,
    );
    assert_eq!(
        crate::catalog_semantic::semantic_spec(error.kind).code,
        "SEM010"
    );
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "family" && arg.value == "record")
    );
    assert!(error.args.iter().any(|arg| arg.name == "scrutinee"));
}

#[test]
fn mutable_family_pattern_remains_refused() {
    let fixture = test_support::analyze_source_la(
        r"functio probe(ratio<x: signatus> ∪ signatus input) → vacuum {
    discerne input {
        casu ratio varia r { tacet }
        casu _ { tacet }
    }
}",
    );
    assert!(
        fixture.diagnostics.iter().any(|diagnostic| {
            diagnostic.is_error()
                && crate::catalog_semantic::semantic_spec(diagnostic.kind).code == "SEM008"
                && (diagnostic).diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::MutablePatternBinding)
        }),
        "expected mutable family binding refusal: {:?}",
        fixture.diagnostics
    );
}
