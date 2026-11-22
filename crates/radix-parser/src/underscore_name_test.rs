//! Parser tests for `_` in name slots: it is the type hole and the match
//! catch-all, never a binding name.
//!
//! Contract: every ordinary name slot (`PARSE` `underscore_name_refused`)
//! refuses a lone `_` — loop binders, parameters, declaration names, `catch`
//! bindings, and rest bindings. The type hole `let _ x ← e` keeps parsing;
//! `_` as a lone local binding or an array-pattern element is refused
//! (`underscore_name_slot_retired`) and `?` takes its place (operator ruling
//! 2026-11-02). Tests
//! identify diagnostics by issue and args, never by message text.

use crate::test_support::{ParseExpectation, assert_parse_error_matches_la, parse_ok_la};
use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{BindingPattern, StmtKind, TypeExprKind};

/// English surface for the words these tests use.
struct EnNamePack;

impl KeywordPack for EnNamePack {
    fn pack_id(&self) -> &'static str {
        "en-name-test"
    }
    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "let" => Some("sit"),
            "mut" => Some("varia"),
            "for" => Some("itera"),
            "range" => Some("ab"),
            "fn" => Some("functio"),
            "return" => Some("redde"),
            _ => None,
        }
    }
    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &EnNamePack))
}

fn body(statement: &str) -> String {
    format!("fn f() → int {{\n    {statement}\n    return 0\n}}")
}

fn assert_en_issue(source: &str, issue: &str) {
    let result = parse_en(&body(source));
    assert!(
        result
            .errors
            .iter()
            .any(|err| crate::test_support::has_arg(err, "issue", issue)),
        "expected {issue} for {source:?}, got {:?}",
        result.errors
    );
}

#[test]
fn range_loop_binder_is_optional() {
    let result = parse_ok_la("itera ab 0 ‥ 512 { tacet }");
    let StmtKind::Itera(stmt) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected itera");
    };
    assert!(
        matches!(stmt.bindings[0][0], BindingPattern::NameHole(_)),
        "a binderless head is a hole, got {:?}",
        stmt.bindings[0][0]
    );
}

#[test]
fn underscore_is_refused_in_a_range_loop_binder() {
    assert_parse_error_matches_la(
        "itera ab 0 ‥ 3 sit _ { tacet }",
        ParseExpectation::Args(&[("issue", "underscore_name_refused")]),
    );
    assert_en_issue("for range 0 ‥ 3 let _ { }", "underscore_name_refused");
}

#[test]
fn underscore_is_refused_in_a_parameter_name() {
    assert_parse_error_matches_la(
        "functio f(numerus _) → numerus { redde 0 }",
        ParseExpectation::Args(&[("issue", "underscore_name_refused")]),
    );
}

#[test]
fn underscore_is_refused_in_a_declaration_name() {
    assert_parse_error_matches_la(
        "functio _() { tacet }",
        ParseExpectation::Args(&[("issue", "underscore_name_refused")]),
    );
}

#[test]
fn underscore_is_refused_in_a_catch_binding() {
    assert_parse_error_matches_la(
        "dum 0 < 1 { tacet } cape _ { tacet }",
        ParseExpectation::Args(&[("issue", "underscore_name_refused")]),
    );
}

#[test]
fn underscore_is_refused_in_a_rest_binding() {
    assert_parse_error_matches_la(
        "sit [a, ceteri _] ← [1, 2, 3]",
        ParseExpectation::Args(&[("issue", "underscore_name_refused")]),
    );
}

#[test]
fn underscore_is_refused_as_a_typed_local_name() {
    assert_parse_error_matches_la(
        "sit numerus _ ← 3",
        ParseExpectation::Issue("underscore_name_slot_retired"),
    );
}

#[test]
fn name_hole_is_the_typed_local_discard() {
    let result = crate::test_support::parse_program_la("sit numerus ? ← 3");
    assert!(result.success(), "{:?}", result.errors);
    let StmtKind::Var(decl) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected a local");
    };
    assert!(
        matches!(decl.binding, BindingPattern::NameHole(_)),
        "a lone ? in a local binding is a name hole, got {:?}",
        decl.binding
    );
}

#[test]
fn type_hole_local_still_parses() {
    let result = crate::test_support::parse_program_la("sit _ x ← 3");
    assert!(result.success(), "{:?}", result.errors);
    let StmtKind::Var(decl) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected a local");
    };
    let ty = decl.ty.as_ref().expect("type slot");
    assert!(
        matches!(ty.kind, TypeExprKind::Infer),
        "the leading _ is the type hole, got {:?}",
        ty.kind
    );
    assert!(
        matches!(&decl.binding, BindingPattern::Ident(name) if result.interner.resolve(name.name) == "x"),
        "the name binds after the hole, got {:?}",
        decl.binding
    );
}

#[test]
fn underscore_is_refused_as_an_array_pattern_element() {
    assert_parse_error_matches_la(
        "sit [a, _] ← [1, 2]",
        ParseExpectation::Issue("underscore_name_slot_retired"),
    );
}

#[test]
fn name_hole_is_the_array_pattern_discard() {
    let result = crate::test_support::parse_program_la("sit [a, ?] ← [1, 2]");
    assert!(result.success(), "{:?}", result.errors);
    let StmtKind::Var(decl) = &result.program.as_ref().unwrap().statements[0].kind else {
        panic!("expected a local");
    };
    let BindingPattern::Array { elements, .. } = &decl.binding else {
        panic!("expected an array pattern, got {:?}", decl.binding);
    };
    assert!(
        matches!(elements[1], BindingPattern::NameHole(_)),
        "the inner ? is a name hole, got {:?}",
        elements[1]
    );
}
