//! Parser tests for the annotation line law (EBNF [004]+[043]).
//!
//! A bare `annotation_sugar` is NEWLINE-terminated, so the declaration it
//! annotates must start on the next physical line; same-line attachment has
//! no derivation because the payload would swallow the declaration head.
//! Payload sugar keeps its tokens on the annotation's own line ([043]
//! `NON_NEWLINE_TOKEN*`), and braced annotations end at `}` ([040]) — both
//! are exempt from the line law.

use crate::test_support::{
    ParseExpectation, assert_parse_error_matches_la, parse_ok_la, symbol_name,
};
use radix_syntax::{AnnotationKind, StmtKind};

#[test]
fn rejects_same_line_bare_annotation_before_functio() {
    assert_parse_error_matches_la(
        "@ memento functio f() → vacuum { }",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::UnexpectedAnnotationToken,
            &[("context", "@ memento")],
        ),
    );
}

#[test]
fn rejects_same_line_marker_annotation_before_functio() {
    assert_parse_error_matches_la(
        "@ publica functio f() → vacuum { }",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::UnexpectedAnnotationToken,
            &[("context", "@ publica")],
        ),
    );
}

#[test]
fn rejects_same_line_conversion_marker_before_functio() {
    assert_parse_error_matches_la(
        "@ conversio functio f(Source err) → Dest { redde finge From(err) }",
        ParseExpectation::IdAndArgs(
            radix_diagnostics::DiagnosticId::UnexpectedAnnotationToken,
            &[("context", "@ conversio")],
        ),
    );
}

#[test]
fn accepts_two_line_annotation_before_declaration() {
    let result = parse_ok_la("@ memento\nfunctio f() → vacuum { }");
    let program = result.program.as_ref().expect("program");
    assert!(matches!(&program.statements[0].kind, StmtKind::Func(_)));
    assert!(matches!(
        program.statements[0].annotations.as_slice(),
        [annotation] if matches!(
            annotation.kind,
            AnnotationKind::Statement(ref stmt) if stmt.args.is_empty()
        )
    ));
}

#[test]
fn statement_payload_sugar_keeps_same_line_block() {
    let result = parse_ok_la("@ memento Source err { redde 1 }");
    let program = result.program.as_ref().expect("program");
    assert!(matches!(&program.statements[0].kind, StmtKind::Block(_)));
    match program.statements[0].annotations.as_slice() {
        [annotation] => match &annotation.kind {
            AnnotationKind::Statement(stmt) => {
                assert_eq!(symbol_name(&result, stmt.name.name), "memento");
                assert_eq!(
                    stmt.args.len(),
                    2,
                    "payload tokens belong to the annotation"
                );
            }
            other => panic!("expected statement annotation, got {other:?}"),
        },
        other => panic!("expected one annotation, got {other:?}"),
    }
}

#[test]
fn empty_braced_and_bare_annotations_have_same_parsed_meaning() {
    fn annotation_meaning(source: &str) -> (String, bool) {
        let result = parse_ok_la(source);
        let program = result.program.as_ref().expect("program");
        match &program.statements[0].annotations[0].kind {
            AnnotationKind::Statement(stmt) => {
                (symbol_name(&result, stmt.name.name).to_owned(), true)
            }
            AnnotationKind::Braced(braced) => (
                symbol_name(&result, braced.name.name).to_owned(),
                braced.fields.is_empty(),
            ),
            other => panic!("expected annotation, got {other:?}"),
        }
    }

    let bare = annotation_meaning("@ memento\nfunctio f() → vacuum { }");
    for braced_source in [
        "@ memento {}\nfunctio f() → vacuum { }",
        "@ memento { }\nfunctio f() → vacuum { }",
    ] {
        assert_eq!(annotation_meaning(braced_source), bare);
    }
}

#[test]
fn braced_annotation_is_exempt_from_the_line_law() {
    let _ = parse_ok_la("@ memento { } functio f() → vacuum { }");
}
