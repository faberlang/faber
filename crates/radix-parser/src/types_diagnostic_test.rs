//! Structured token-contract regressions for the type-position parser.
//!
//! Grammar issues, not English sentences, must cross the parser boundary.

use super::Parser;
use crate::{ParseError, ParseErrorKind, ParseOptions};
use radix_lexer::TokenKind;

fn parser(source: &str) -> Parser {
    let lexed = crate::test_support::lex_source_la(source);
    assert!(lexed.errors.is_empty(), "{:?}", lexed.errors);
    Parser::new(lexed.tokens, lexed.interner, ParseOptions::default())
}

fn assert_issue(error: &ParseError, id: radix_diagnostics::DiagnosticId) {
    assert_eq!(error.kind, ParseErrorKind::Expected);
    assert_eq!(error.diagnostic_id, Some(id));
}

#[test]
fn generic_type_closers_emit_the_type_contract_issue() {
    for source in [
        "atomic<numerus",
        "promissum<numerus ⇥ textus",
        "promissum<numerus",
        "tensor<numerus, [2]",
        "lista<numerus",
        "numerus<u8",
    ] {
        let mut parser = parser(source);
        let error = parser.parse_type().expect_err(source);
        assert_issue(&error, radix_diagnostics::DiagnosticId::TypeArgumentsEnd);
        assert_eq!(error.span, parser.current_span());
    }
}

#[test]
fn construction_type_closer_uses_the_same_issue() {
    let mut parser = parser("numerus");
    let error = parser.finish_tuple_type_args_list().expect_err("missing >");
    assert_issue(&error, radix_diagnostics::DiagnosticId::TypeArgumentsEnd);
}

#[test]
fn function_type_boundaries_emit_distinct_issues() {
    for (source, id) in [
        (
            "numerus",
            radix_diagnostics::DiagnosticId::FunctionTypeStart,
        ),
        (
            "(numerus",
            radix_diagnostics::DiagnosticId::FunctionTypeParametersEnd,
        ),
        (
            "() numerus",
            radix_diagnostics::DiagnosticId::FunctionTypeReturnArrow,
        ),
    ] {
        let error = parser(source).parse_func_type().expect_err(source);
        assert_issue(&error, id);
    }
}

#[test]
fn shape_closers_preserve_their_grammar_context() {
    for (source, id) in [
        ("[2", radix_diagnostics::DiagnosticId::ShapeDimensionsEnd),
        ("(2", radix_diagnostics::DiagnosticId::ShapeParenthesisEnd),
    ] {
        let error = parser(source).parse_shape().expect_err(source);
        assert_issue(&error, id);
    }
}

#[test]
fn issue_expectation_does_not_recover_facts_from_prose() {
    // Some contracts are protected by caller lookahead. Exercise their missing
    // token boundary directly without weakening that grammar guard.
    for (kind, id) in [
        (
            TokenKind::LtAscii,
            radix_diagnostics::DiagnosticId::NumericWrapperStart,
        ),
        (
            TokenKind::Colon,
            radix_diagnostics::DiagnosticId::TupleTypeLabelSeparator,
        ),
        (
            TokenKind::Colon,
            radix_diagnostics::DiagnosticId::RatioTypeLabelSeparator,
        ),
    ] {
        let mut parser = parser("+");
        let span = parser.current_span();
        let error = parser.expect_issue(&kind, id).expect_err("missing token");
        assert_eq!(error.diagnostic_id, Some(id));
        assert_issue(&error, id);
        assert_eq!(error.span, span);
        assert_eq!(parser.current_span(), span, "failure must not consume");
    }
}

#[test]
fn issue_expectation_still_consumes_exactly_one_matching_token() {
    let mut parser = parser("< >");
    let span = parser.current_span();
    let token = parser
        .expect_issue(
            &TokenKind::LtAscii,
            radix_diagnostics::DiagnosticId::NumericWrapperStart,
        )
        .expect("opening delimiter");
    assert_eq!(token.span, span);
    assert!(parser.check(&TokenKind::GtAscii));
}
