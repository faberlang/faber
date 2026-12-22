//! `discerne` matches a closed set (union members, enum variants) only.
//!
//! Operator ruling 2026-10-02: numeric-width and length-shape type patterns are
//! not set discrimination. A type pattern whose target is not a member of the
//! scrutinee's closed set is `discerne_pattern_not_in_closed_set`.

use crate::test_support;
use radix_diagnostics::DiagnosticId;

#[test]
fn rejection_names_pattern_and_scrutinee_types() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r"functio probe(lista<signatus> values) → vacuum {
    discerne values {
        casu lista<signatus, magnitudo 4> { tacet }
        casu lista<signatus> { tacet }
    }
}",
    );
    let error = diagnostics
        .iter()
        .find(|err| {
            test_support::semantic_error_has_id(err, DiagnosticId::MatchPatternNotInClosedSet)
        })
        .expect("closed-set rejection");
    let names: Vec<&str> = error.args.iter().map(|arg| arg.name).collect();
    assert!(names.contains(&"pattern"), "args: {:?}", error.args);
    assert!(names.contains(&"scrutinee"), "args: {:?}", error.args);
}

#[test]
fn literal_arm_refusal_row_carries_a_hint_in_en_and_la() {
    let code = DiagnosticId::MatchLiteralArmNotInClosedSet.code();
    for id in ["en", "la"] {
        let pack = crate::locale::LocalePack::from_toml_path(format!(
            "{}/../../locale/{id}/pack.toml",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap_or_else(|err| panic!("load reader pack `{id}`: {err:?}"));
        let row = pack
            .diagnostics
            .get(code)
            .unwrap_or_else(|| panic!("{id}: missing {code} row"));
        row.help
            .as_ref()
            .unwrap_or_else(|| panic!("{id}: {code} row has no hint"));
    }
}

#[test]
fn multi_subject_match_over_a_numeric_subject_is_rejected_by_name() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r"discretio Forma { Circulus, Quadratum }

functio probe(Forma a, signatus n) → vacuum {
    discerne a cum n {
        casu _ cum _ { tacet }
    }
}",
    );
    let error = diagnostics
        .iter()
        .find(|err| {
            test_support::semantic_error_has_id(err, DiagnosticId::MatchSubjectNotInClosedSet)
        })
        .expect("multi-subject closed-set rejection");
    let position = error.args.iter().find(|arg| arg.name == "position");
    assert_eq!(position.map(|arg| arg.value.as_str()), Some("2"));
}

#[test]
fn single_subject_numeric_match_with_a_catchall_is_not_a_subject_refusal() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r"functio probe(signatus n) → vacuum {
    discerne n {
        casu _ { tacet }
    }
}",
    );
    assert!(
        !diagnostics
            .iter()
            .any(|err| test_support::semantic_error_has_id(
                err,
                DiagnosticId::MatchSubjectNotInClosedSet
            )),
        "{diagnostics:?}"
    );
}

#[test]
fn matrix_bracket_coordinate_unrepresentable_is_named() {
    let source =
        "functio f<magnitudo R, magnitudo C>(matrix<f32, [R, C]> m) { sit _ x ← m[[300, 0 ‥ 1]] }";
    let diagnostics = test_support::analyze_and_get_diagnostics_la(source);
    let error = diagnostics
        .iter()
        .find(|error| {
            error.diagnostic_id == Some(DiagnosticId::MatrixBracketCoordinateUnrepresentable)
        })
        .expect("coordinate refusal");
    assert_eq!(crate::semantic_spec(error.kind).code, "SEM011");
    assert_eq!(
        error.issue(),
        Some("matrix_bracket_coordinate_unrepresentable")
    );
    let range_source =
        "functio f<magnitudo R, magnitudo C>(matrix<f32, [R, C]> m) { sit _ x ← m[[0, 0 ‥ 300]] }";
    assert!(
        test_support::analyze_and_get_diagnostics_la(range_source)
            .iter()
            .any(|error| error.diagnostic_id
                == Some(DiagnosticId::MatrixBracketCoordinateUnrepresentable))
    );
    let stepped_ok = "functio f<magnitudo R, magnitudo C>(matrix<f32, [R, C]> m) { sit _ x ← m[[0 ‥ 300 step 300, 0 ‥ 1]] }";
    assert!(
        !test_support::analyze_and_get_diagnostics_la(stepped_ok)
            .iter()
            .any(|error| error.diagnostic_id
                == Some(DiagnosticId::MatrixBracketCoordinateUnrepresentable))
    );
    let accepted =
        "functio f<magnitudo R, magnitudo C>(matrix<f32, [R, C]> m) { sit _ x ← m[[255, 0 ‥ 1]] }";
    assert!(
        !test_support::analyze_and_get_diagnostics_la(accepted)
            .iter()
            .any(|error| error.diagnostic_id
                == Some(DiagnosticId::MatrixBracketCoordinateUnrepresentable))
    );
}

#[test]
fn mixed_type_test_pattern_is_named() {
    let source = "functio f(bivalens ∪ nihil u) { discerne u { casu verum { tacet } casu bivalens sit b { tacet } ceterum { tacet } } }";
    let diagnostics = test_support::analyze_and_get_diagnostics_la(source);
    let error = diagnostics
        .iter()
        .find(|error| error.diagnostic_id == Some(DiagnosticId::MixedTypeTestPatternUnsupported))
        .expect("mixed pattern refusal");
    assert_eq!(crate::semantic_spec(error.kind).code, "SEM011");
    assert_eq!(error.issue(), Some("mixed_type_test_pattern_unsupported"));
}

#[test]
fn ambiguous_variant_parent_in_type_test_is_named() {
    let source = "discretio V<T> { a } genus P { sit signatus x } functio f(V<signatus> ∪ V<textus> ∪ P u) { discerne u { casu a { tacet } casu P sit p { tacet } ceterum { tacet } } }";
    let diagnostics = test_support::analyze_and_get_diagnostics_la(source);
    let error = diagnostics
        .iter()
        .find(|error| error.diagnostic_id == Some(DiagnosticId::VariantParentAmbiguousInTypeTest))
        .expect("ambiguous variant refusal");
    assert_eq!(crate::semantic_spec(error.kind).code, "SEM011");
    assert_eq!(error.issue(), Some("variant_parent_ambiguous_in_type_test"));
}
