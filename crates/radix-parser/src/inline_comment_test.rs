#![allow(clippy::nonminimal_bool)]
#![allow(clippy::unnecessary_literal_bound)]

//! Parser boundaries that may own end-of-line `#` comments.

use crate::test_support::parse_program_la;
use crate::{ParseErrorKind, parse};
use radix_diagnostics::PhaseErrorKind;
use radix_lexer::{KeywordPack, LexErrorKind, lex_with_locale_pack, lookup_keyword_spec};
use radix_syntax::{ClassMemberKind, StmtKind};

fn assert_inline_rejected(source: &str) {
    let result = crate::test_support::parse_program_la(source);
    assert!(!result.success(), "expected refusal: {source}");
    let error = result
        .errors
        .iter()
        .find(|error| error.error_kind == Some(PhaseErrorKind::Lex(LexErrorKind::InlineComment)))
        .expect("LEX007 inline comment refusal");
    assert!(
        error
            .args
            .iter()
            .any(|arg| { arg.name == "issue" && arg.value == "inline_hash_after_code" })
    );
}

#[test]
fn accepts_comment_after_let_statement() {
    let result = crate::test_support::parse_program_la("sit numerus x ← 1 # let\n");
    assert!(result.success(), "{:?}", result.errors);
    let comment = result.program.as_ref().unwrap().statements[0]
        .trailing_comment
        .as_ref()
        .expect("let trailing comment");
    assert_eq!(result.interner.resolve(comment.text), " let");
}

#[test]
fn accepts_comment_after_expression_statement() {
    let result = crate::test_support::parse_program_la("f() # expression\n");
    assert!(result.success(), "{:?}", result.errors);
    assert!(matches!(
        result.program.as_ref().unwrap().statements[0].kind,
        StmtKind::Expr(_)
    ));
    assert!(
        result.program.as_ref().unwrap().statements[0]
            .trailing_comment
            .is_some()
    );
}

#[test]
fn accepts_comment_after_function_head_opening_brace() {
    let result = crate::test_support::parse_program_la("functio f() → vacuum { # head\n}\n");
    assert!(result.success(), "{:?}", result.errors);
    let StmtKind::Func(function) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected function declaration");
    };
    let comment = function
        .body
        .as_ref()
        .unwrap()
        .opener_comment
        .as_ref()
        .expect("block opener comment");
    assert_eq!(result.interner.resolve(comment.text), " head");
}

#[test]
fn accepts_comment_after_if_opening_brace() {
    let result = crate::test_support::parse_program_la("si verum { # branch\n}\n");
    assert!(result.success(), "{:?}", result.errors);
    let StmtKind::Si(si) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected conditional");
    };
    let radix_syntax::IfBody::Block(block) = &si.then else {
        panic!("expected braced body");
    };
    assert!(block.opener_comment.is_some());
}

#[test]
fn accepts_comment_after_closing_brace() {
    let result = crate::test_support::parse_program_la("functio f() → vacuum { } # close\n");
    assert!(result.success(), "{:?}", result.errors);
    let comment = result.program.as_ref().unwrap().statements[0]
        .trailing_comment
        .as_ref()
        .expect("comment after closing brace");
    assert_eq!(result.interner.resolve(comment.text), " close");
}

#[test]
fn accepts_comment_after_class_field_declaration() {
    let result =
        crate::test_support::parse_program_la("genus Canis {\n  sit textus nomen # field\n}\n");
    assert!(result.success(), "{:?}", result.errors);
    let StmtKind::Class(class) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected class declaration");
    };
    let ClassMemberKind::Field(_) = &class.members[0].kind else {
        panic!("expected field");
    };
    assert!(class.members[0].trailing_comment.is_some());
}

#[test]
fn refuses_comment_in_multiline_call_arguments() {
    assert_inline_rejected("sit numerus x ← f(\n  1, # argument list\n  2\n)\n");
}

#[test]
fn refuses_comment_after_operator_at_line_end() {
    assert_inline_rejected("sit numerus x ← 1 + # unfinished\n  2\n");
}

#[test]
fn hash_in_a_string_literal_remains_literal_content() {
    let result = crate::test_support::parse_program_la("sit textus x ← \"a # b\"\n");
    assert!(result.success(), "{:?}", result.errors);
    assert!(
        !result.program.as_ref().unwrap().statements[0]
            .trailing_comment
            .is_some()
    );
}

struct EnglishTestPack;

impl KeywordPack for EnglishTestPack {
    fn pack_id(&self) -> &str {
        "en"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<radix_lexer::TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "let" => Some("sit"),
            _ => lookup_keyword_spec(text)
                .filter(|spec| spec.token_kind.is_some())
                .map(|spec| spec.text),
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        (text == "number").then_some("numerus")
    }
}

#[test]
fn accepts_trailing_comment_with_english_and_latin_readers() {
    let english = parse(lex_with_locale_pack(
        "let number x ← 1 # en\n",
        &EnglishTestPack,
    ));
    assert!(english.success(), "{:?}", english.errors);
    assert_eq!(
        english.interner.resolve(
            english.program.as_ref().unwrap().statements[0]
                .trailing_comment
                .as_ref()
                .expect("English trailing comment")
                .text,
        ),
        " en"
    );

    let latin = parse_program_la("sit numerus x ← 1 # la\n");
    assert!(latin.success(), "{:?}", latin.errors);
    assert_eq!(
        latin.interner.resolve(
            latin.program.as_ref().unwrap().statements[0]
                .trailing_comment
                .as_ref()
                .expect("Latin trailing comment")
                .text,
        ),
        " la"
    );
}

#[test]
fn unclaimed_full_line_comment_keeps_existing_placement_diagnostic() {
    let result = crate::test_support::parse_program_la("# comment between declarations\n");
    assert!(
        result.success(),
        "standalone comment should be claimed at program end"
    );
    assert!(
        !result
            .errors
            .iter()
            .any(|error| error.kind == ParseErrorKind::CommentPlacementInvalid)
    );
}
