//! Clean-break contract for the removed `nexum` field modifier (DECISIONS design note).
//!
//! `nexum` (bound/reactive field) was removed. Where the word appears in its
//! old field-modifier position (`nexum <type> <name>`) the parser reports the
//! named migration diagnostic `nexum_removed`, not a generic parse error.
//! Elsewhere `nexum` is an ordinary identifier.

use crate::ParseErrorKind;
use crate::test_support::{ParseExpectation, assert_parse_error_matches_la, parse_ok_la};
use radix_syntax::{ClassMemberKind, StmtKind};

#[test]
fn link_field_reports_the_removal_diagnostic() {
    assert_parse_error_matches_la(
        "genus Animal {\n    nexum signatus aetas = 3\n}",
        ParseExpectation::Id(radix_diagnostics::DiagnosticId::NexumRemoved),
    );
    assert_parse_error_matches_la(
        "genus Animal {\n    nexum signatus aetas = 3\n}",
        ParseExpectation::Kind(ParseErrorKind::Unexpected),
    );
}

#[test]
fn link_after_fixum_reports_the_removal_diagnostic() {
    assert_parse_error_matches_la(
        "genus Animal {\n    fixum nexum textus nomen = \"leo\"\n}",
        ParseExpectation::Id(radix_diagnostics::DiagnosticId::NexumRemoved),
    );
}

#[test]
fn link_generic_field_reports_the_removal_diagnostic() {
    assert_parse_error_matches_la(
        "genus Grex {\n    nexum lista<signatus> aetates\n}",
        ParseExpectation::Id(radix_diagnostics::DiagnosticId::NexumRemoved),
    );
}

#[test]
fn link_word_is_an_ordinary_identifier_elsewhere() {
    // A field of a user type spelled `nexum`, then a field on the next line.
    let result =
        parse_ok_la("genus Animal {\n    varia nexum vinculum\n    varia signatus aetas\n}\n");
    let program = result.program.expect("program");
    let StmtKind::Class(class) = &program.statements[0].kind else {
        panic!("expected class declaration");
    };
    assert_eq!(class.members.len(), 2);
    assert!(matches!(class.members[0].kind, ClassMemberKind::Field(_)));
    let bindings = parse_ok_la("sit _ nexum ← 5\nsit _ alius ← nexum\n");
    assert_eq!(bindings.program.expect("program").statements.len(), 2);
}
