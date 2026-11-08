//! Inline `#` tokens are accepted by the lexer and admitted only at parser boundaries.

use crate::ParseErrorKind;
use radix_diagnostics::PhaseErrorKind;
use radix_lexer::{LexErrorKind, TokenKind};
use radix_syntax::StmtKind;

#[test]
fn lexer_marks_a_hash_after_code_as_inline_trivia() {
    let result = crate::test_support::lex_source_la("sit numerus x ← 1 # note\n");
    assert!(result.success(), "{:?}", result.errors);
    assert!(result.tokens.iter().any(|token| {
        matches!(token.kind, TokenKind::InlineLineComment(_)) && token.kind.is_trivia()
    }));
}

#[test]
fn statement_trailing_comment_is_retained() {
    let result = crate::test_support::parse_program_la("sit numerus x ← 1 # note\n");
    assert!(result.success(), "{:?}", result.errors);
    let program = result.program.as_ref().expect("program");
    let comment = program.statements[0]
        .trailing_comment
        .as_ref()
        .expect("trailing comment");
    assert_eq!(result.interner.resolve(comment.text), " note");
}

#[test]
fn inline_comment_in_unfinished_expression_is_lex007() {
    let result = crate::test_support::parse_program_la("sit numerus x ← 1 + # not complete\n  2\n");
    assert!(!result.success());
    assert_eq!(result.errors.len(), 1, "{:?}", result.errors);
    let error = &result.errors[0];
    assert_eq!(error.kind, ParseErrorKind::LexError);
    assert_eq!(
        error.error_kind,
        Some(PhaseErrorKind::Lex(LexErrorKind::InlineComment))
    );
    assert!(
        error
            .args
            .iter()
            .any(|arg| { arg.name == "issue" && arg.value == "inline_hash_after_code" })
    );
}

#[test]
fn line_start_comments_and_literal_hashes_keep_their_old_lexing() {
    let result =
        crate::test_support::parse_program_la("# lead\nsit textus x ← \"hello # world\"\n");
    assert!(result.success(), "{:?}", result.errors);
    let program = result.program.as_ref().expect("program");
    assert!(matches!(program.statements[0].kind, StmtKind::Var(_)));
    assert!(
        program.statements[0]
            .leading_trivia
            .iter()
            .any(|item| matches!(item, radix_syntax::Trivia::CommentLine(_)))
    );
}

#[test]
fn leading_comment_before_functio_still_parses() {
    let result = crate::test_support::parse_program_la("# lead\nfunctio f() → vacuum { }\n");
    assert!(result.success(), "{:?}", result.errors);
}
