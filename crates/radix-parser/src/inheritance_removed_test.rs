//! Clean-break contract for removed class inheritance (DECISIONS design note).
//!
//! `abstractus` (abstract genus modifier) and `sub` (the `extends` clause)
//! were removed, together with bodyless abstract methods. Where either word
//! appears in its old grammar position the parser reports the named migration
//! diagnostic `inheritance_removed`, not a generic parse error. Elsewhere both
//! spellings are ordinary identifiers. Contracts (`implendum` + `implet`) stay.

use crate::ParseErrorKind;
use crate::test_support::{ParseExpectation, assert_parse_error_matches_la, parse_ok_la};

#[test]
fn abstractus_genus_reports_inheritance_removed() {
    assert_parse_error_matches_la(
        "abstractus genus Animal {\n    functio sonus() → textus\n}",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::InheritanceRemoved,
            &[("keyword", "abstractus")],
        ),
    );
    assert_parse_error_matches_la(
        "abstractus genus Animal {}",
        ParseExpectation::Kind(ParseErrorKind::Unexpected),
    );
}

#[test]
fn sub_clause_reports_inheritance_removed() {
    assert_parse_error_matches_la(
        "genus Canis sub Animal {}",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::InheritanceRemoved,
            &[("keyword", "sub")],
        ),
    );
    assert_parse_error_matches_la(
        "genus Arca<T> sub Capsa {}",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::InheritanceRemoved,
            &[("keyword", "sub")],
        ),
    );
}

#[test]
fn bodyless_genus_method_requires_a_body() {
    assert_parse_error_matches_la(
        "genus Animal {\n    functio sonus() → textus\n}",
        ParseExpectation::Kind(ParseErrorKind::FunctionBodyAbsent),
    );
}

#[test]
fn implet_contract_still_parses() {
    let result = parse_ok_la(
        "implendum Sonans {\n    functio sonus() → textus\n}\ngenus Canis implet Sonans {\n    functio sonus() → textus { redde \"latrat\" }\n}\n",
    );
    assert_eq!(result.program.expect("program").statements.len(), 2);
}

#[test]
fn abstractus_and_sub_are_ordinary_identifiers_elsewhere() {
    let bindings = parse_ok_la("sit _ sub ← 5\nsit _ abstractus ← sub\n");
    assert_eq!(bindings.program.expect("program").statements.len(), 2);
    let function =
        parse_ok_la("functio sub(signatus abstractus) → signatus { redde abstractus }\n");
    assert_eq!(function.program.expect("program").statements.len(), 1);
}
