//! Closed-set resolution and narrowing for record/tensor family patterns.

use crate::{SemanticError, SemanticErrorKind, test_support};

fn family_issue(source: &str, issue: &str) -> SemanticError {
    let fixture = test_support::analyze_source_la(source);
    fixture
        .diagnostics
        .iter()
        .find(|diagnostic| {
            diagnostic.kind == SemanticErrorKind::TypeMismatch
                && test_support::issue(diagnostic) == Some(issue)
        })
        .cloned()
        .unwrap_or_else(|| panic!("expected SEM010.{issue}: {:?}", fixture.diagnostics))
}

#[test]
fn record_family_binds_the_single_matching_record_member() {
    let fixture = test_support::analyze_source_la(
        r"functio probe(ratio<x: numerus> ∪ numerus input) → numerus {
    discerne input {
        casu ratio ut r { redde r.x }
        casu numerus { redde input }
    }
}",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
}

#[test]
fn tensor_family_binds_the_single_matching_tensor_member() {
    let fixture = test_support::analyze_source_la(
        r"functio probe(tensor<f32, [2]> ∪ numerus input) → numerus {
    discerne input {
        casu tensor ut t { redde t.rank() }
        casu numerus { redde input }
    }
}",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);
}

#[test]
fn family_with_no_closed_set_member_reports_structured_closed_set_diagnostic() {
    let error = family_issue(
        r"functio probe(numerus ∪ tensor<f32, [2]> input) → vacuum {
    discerne input {
        casu ratio ut r { tacet }
        casu _ { tacet }
    }
}",
        "discerne_pattern_not_in_closed_set",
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
    let error = family_issue(
        r"functio probe(ratio<x: numerus> ∪ ratio<y: numerus> input) → vacuum {
    discerne input {
        casu ratio ut r { tacet }
        casu _ { tacet }
    }
}",
        "discerne_family_pattern_ambiguous",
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
        r"functio probe(ratio<x: numerus> ∪ numerus input) → vacuum {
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
                && test_support::issue(diagnostic) == Some("mutable_pattern_binding")
        }),
        "expected mutable family binding refusal: {:?}",
        fixture.diagnostics
    );
}
