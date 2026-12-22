#![cfg(feature = "private-tests")]
//! Parser tests for the annotation line law (EBNF [004]+[043]).
//!
//! A bare `annotation_sugar` is NEWLINE-terminated, so the declaration it
//! annotates must start on the next physical line; same-line attachment has
//! no derivation because the payload would swallow the declaration head.
//! Payload sugar keeps its tokens on the annotation's own line ([043]
//! `NON_NEWLINE_TOKEN*`), and braced annotations end at `}` ([040]) — both
//! are exempt from the line law.

use crate::Span;
use crate::test_support::{
    ParseExpectation, assert_parse_error_matches_la, has_id, parse_ok_la, parse_program_la,
    span_for, symbol_name, test_span_between,
};
use radix_diagnostics::DiagnosticId;
use radix_syntax::{AnnotationKind, StmtKind, TypeExprKind};

/// Body of a `corpus/behavior` fixture, without its `+++ toml` header.
fn faber_body(fixture: &str) -> &str {
    fixture.split_once("+++ faber\n").unwrap().1
}

/// The one `@ optio` annotation of a cleanly parsed program.
fn sole_option(result: &crate::ParseResult) -> &radix_syntax::OptionAnnotation {
    let program = result.program.as_ref().expect("program");
    let [annotation] = program.statements[0].annotations.as_slice() else {
        panic!(
            "expected one annotation, got {:?}",
            program.statements[0].annotations
        );
    };
    let AnnotationKind::Option(optio) = &annotation.kind else {
        panic!("expected structured @ optio, got {:?}", annotation.kind);
    };
    optio
}

/// Require the missing-`typus`-payload refusal, blamed on `at`, and nothing from the type parser.
fn assert_typus_payload_refused(source: &str, at: Span) {
    let result = parse_program_la(source);
    let err = result
        .errors
        .iter()
        .find(|err| has_id(err, DiagnosticId::ExpectedIdentifier))
        .unwrap_or_else(|| panic!("expected E0141, got {:?}", result.errors));
    assert_eq!(err.span, at, "blamed on the next word");
    assert!(
        result
            .errors
            .iter()
            .all(|err| !has_id(err, DiagnosticId::ExpectedTypeName)),
        "a payload on another line is not a malformed type: {:?}",
        result.errors
    );
}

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

/// The exact corpus fixture `annotation-arguments/optio-typus-requires-identifier`:
/// the block on the next line ends the annotation before `typus` gets a payload.
#[test]
fn unbraced_optio_typus_payload_stays_on_the_annotation_line() {
    let source = faber_body(include_str!(
        "../../../corpus/behavior/annotation-arguments/optio-typus-requires-identifier/main.fab"
    ));
    assert_typus_payload_refused(source, span_for(source, "{"));
}

#[test]
fn unbraced_optio_typus_payload_is_refused_at_eof() {
    let end = u32::try_from("@ optio output typus".len()).unwrap();
    assert_typus_payload_refused("@ optio output typus", test_span_between(end, end));
}

#[test]
fn unbraced_optio_typus_payload_is_refused_beyond_a_comment_line() {
    let source = "@ optio output typus\n# path\ntextus\n";
    assert_typus_payload_refused(source, span_for(source, "textus"));
}

/// A trailing `#` comment is the lexer's `inline_hash_after_code`; it neither completes the
/// annotation line nor hides the missing payload from the parser.
#[test]
fn unbraced_optio_typus_trailing_comment_does_not_hide_the_missing_payload() {
    let source = "@ optio output typus # path\n";
    let end = u32::try_from(source.len()).unwrap();
    assert_typus_payload_refused(source, test_span_between(end, end));
}

#[test]
fn unbraced_optio_typus_keeps_malformed_same_line_payload_diagnostic() {
    let source = "@ optio output typus 1\n";
    let result = parse_program_la(source);
    assert!(
        result
            .errors
            .iter()
            .any(|err| has_id(err, DiagnosticId::ExpectedTypeName)),
        "expected E0421, got {:?}",
        result.errors
    );
    assert!(
        result
            .errors
            .iter()
            .all(|err| !has_id(err, DiagnosticId::ExpectedIdentifier)),
        "got {:?}",
        result.errors
    );
}

#[test]
fn unbraced_optio_does_not_swallow_a_following_line_typus_alias() {
    let result = parse_ok_la("@ optio output\ntypus Alias = textus\n");
    let optio = sole_option(&result);
    assert_eq!(symbol_name(&result, optio.binding.name), "output");
    assert!(optio.ty.is_none(), "the alias is not the option type");
    assert!(matches!(
        result.program.as_ref().expect("program").statements[0].kind,
        StmtKind::TypeAlias(_)
    ));
}

#[test]
fn unbraced_optio_typus_payload_does_not_swallow_a_following_line_typus_alias() {
    let source = "@ optio output typus\ntypus Alias = textus\n";
    let alias = u32::try_from(source.rfind("typus").unwrap()).unwrap();
    assert_typus_payload_refused(source, test_span_between(alias, alias + 5));
}

#[test]
fn unbraced_optio_keeps_same_line_typus_payload() {
    let result = parse_ok_la("@ optio output typus textus\ntypus Alias = signatus\n");
    let optio = sole_option(&result);
    let TypeExprKind::Named(name, params) = &optio.ty.as_ref().expect("type").kind else {
        panic!("expected named option type");
    };
    assert_eq!(symbol_name(&result, name.name), "textus");
    assert!(params.is_empty());
}
