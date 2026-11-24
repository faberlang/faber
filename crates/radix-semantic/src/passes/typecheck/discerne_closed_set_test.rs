//! `discerne` matches a closed set (union members, enum variants) only.
//!
//! Operator ruling 2026-10-02: numeric-width and length-shape type patterns are
//! not set discrimination. A type pattern whose target is not a member of the
//! scrutinee's closed set is `discerne_pattern_not_in_closed_set`.

use crate::test_support;

const ISSUE: &str = "discerne_pattern_not_in_closed_set";
const LITERAL_ISSUE: &str = "discerne_literal_arm_not_in_closed_set";
const SUBJECT_ISSUE: &str = "discerne_subject_not_in_closed_set";

#[test]
fn rejection_names_pattern_and_scrutinee_types() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r"functio probe(lista<numerus> values) → vacuum {
    discerne values {
        casu lista<numerus, magnitudo 4> { tacet }
        casu lista<numerus> { tacet }
    }
}",
    );
    let error = diagnostics
        .iter()
        .find(|err| test_support::semantic_error_has_issue(err, ISSUE))
        .expect("closed-set rejection");
    let names: Vec<&str> = error.args.iter().map(|arg| arg.name).collect();
    assert!(names.contains(&"pattern"), "args: {:?}", error.args);
    assert!(names.contains(&"scrutinee"), "args: {:?}", error.args);
}

#[test]
fn literal_arm_refusal_row_carries_a_hint_in_en_and_la() {
    // The hint is the issue's own locale row, keyed by the issue slug. The
    // test pins that both reader packs ship the row and that the row has a
    // hint; the hint's prose is the pack's contract, not asserted here.
    for id in ["en", "la"] {
        let pack = crate::locale::LocalePack::from_toml_path(format!(
            "{}/../../locale/{id}/pack.toml",
            env!("CARGO_MANIFEST_DIR")
        ))
        .unwrap_or_else(|err| panic!("load reader pack `{id}`: {err:?}"));
        let row = pack
            .diagnostics
            .get("SEM010")
            .and_then(|code| code.issues.get(LITERAL_ISSUE))
            .unwrap_or_else(|| panic!("{id}: missing SEM010.{LITERAL_ISSUE} row"));
        row.help
            .as_ref()
            .unwrap_or_else(|| panic!("{id}: SEM010.{LITERAL_ISSUE} row has no hint"));
    }
}

#[test]
fn multi_subject_match_over_a_numeric_subject_is_rejected_by_name() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r"discretio Forma { Circulus, Quadratum }

functio probe(Forma a, numerus n) → vacuum {
    discerne a et n {
        casu _ et _ { tacet }
    }
}",
    );
    let error = diagnostics
        .iter()
        .find(|err| test_support::semantic_error_has_issue(err, SUBJECT_ISSUE))
        .expect("multi-subject closed-set rejection");
    let position = error.args.iter().find(|arg| arg.name == "position");
    assert_eq!(position.map(|arg| arg.value.as_str()), Some("2"));
}

#[test]
fn multi_subject_match_over_two_closed_sets_is_accepted() {
    test_support::assert_accepts_la(
        r"discretio Forma { Circulus, Quadratum }

functio probe(Forma a, bivalens b) → vacuum {
    discerne a et b {
        casu Circulus et verum { tacet }
        casu _ et _ { tacet }
    }
}",
    );
}

#[test]
fn single_subject_numeric_match_with_a_catchall_is_not_a_subject_refusal() {
    let diagnostics = test_support::analyze_and_get_diagnostics_la(
        r"functio probe(numerus n) → vacuum {
    discerne n {
        casu _ { tacet }
    }
}",
    );
    assert!(
        !diagnostics
            .iter()
            .any(|err| test_support::semantic_error_has_issue(err, SUBJECT_ISSUE)),
        "{diagnostics:?}"
    );
}
