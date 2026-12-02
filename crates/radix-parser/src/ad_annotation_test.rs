//! Parser contract for the compiler-owned `@ ad '<route>'` handler annotation.

use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex, lex_with_locale_pack};
use radix_syntax::{AnnotationKind, StmtKind};

struct EnPack;

impl KeywordPack for EnPack {
    fn pack_id(&self) -> &'static str {
        "en"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "call" => Some("ad"),
            "answer" => Some("responsum"),
            "fn" => Some("functio"),
            "public" => Some("publica"),
            "let" => Some("sit"),
            "var" => Some("varia"),
            "return" => Some("redde"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "ad" => Some("call"),
            "responsum" => Some("answer"),
            "functio" => Some("fn"),
            "publica" => Some("public"),
            "sit" => Some("let"),
            "varia" => Some("var"),
            "redde" => Some("return"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

struct LaPack;

impl KeywordPack for LaPack {
    fn pack_id(&self) -> &'static str {
        "la"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            // la spells the opener and the annotation with one word; `ad`
            // maps to the tokenless `responsum` registry row.
            "ad" => Some("responsum"),
            "functio" => Some("functio"),
            "publica" => Some("publica"),
            "sit" => Some("sit"),
            "varia" => Some("varia"),
            "redde" => Some("redde"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "ad" => Some("ad"),
            "responsum" => Some("ad"),
            "functio" => Some("functio"),
            "publica" => Some("publica"),
            "sit" => Some("sit"),
            "varia" => Some("varia"),
            "redde" => Some("redde"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &EnPack))
}

fn parse_la(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &LaPack))
}

fn diagnostic_ids(result: &ParseResult) -> Vec<radix_diagnostics::DiagnosticId> {
    result
        .errors
        .iter()
        .filter_map(|error| error.diagnostic_id)
        .collect()
}

fn assert_issue(result: &ParseResult, id: radix_diagnostics::DiagnosticId) {
    let found = diagnostic_ids(result);
    assert!(found.contains(&id), "expected {id:?}, got {found:?}");
}

fn route_of(result: &ParseResult) -> String {
    assert!(result.success(), "parse errors: {:?}", result.errors);
    let program = result.program.as_ref().expect("program");
    let stmt = &program.statements[0];
    assert!(matches!(stmt.kind, StmtKind::Func(_)), "expected functio");
    let route = stmt
        .annotations
        .iter()
        .find_map(|annotation| match &annotation.kind {
            AnnotationKind::Route(ad) => Some(ad.route),
            _ => None,
        })
        .expect("structured @ ad annotation");
    result.interner.resolve(route).to_owned()
}

#[test]
fn latin_ad_annotation_parses_to_structured_route() {
    let result = parse_la("@ ad 'orders:list'\nfunctio liste() { }");
    assert_eq!(route_of(&result), "orders:list");
}

#[test]
fn english_answer_annotation_parses_to_structured_route() {
    let result = parse_en("@ answer 'clock/now'\nfn nunc() { }");
    assert_eq!(route_of(&result), "clock/now");
}

#[test]
fn retired_english_call_annotation_is_not_a_handler() {
    // `call` stays the opener word; the retired annotation spelling never
    // dispatches to the structured route handler and is refused as a generic
    // annotation with a payload.
    let result = parse_en("@ call 'clock/now'\nfn nunc() { }");
    assert!(result.errors.iter().any(|error| {
        error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::UnexpectedAnnotationToken)
    }));
    if let Some(program) = result.program.as_ref() {
        let stmt = &program.statements[0];
        assert!(
            !stmt
                .annotations
                .iter()
                .any(|annotation| matches!(annotation.kind, AnnotationKind::Route(_))),
            "@ call must not dispatch to the handler annotation"
        );
    }
}

#[test]
fn ad_annotation_stacks_with_visibility() {
    let result = parse_la("@ ad 'x:y'\n@ publica\nfunctio f() { }");
    assert_eq!(route_of(&result), "x:y");
    let before = parse_la("@ publica\n@ ad 'x:y'\nfunctio f() { }");
    assert_eq!(route_of(&before), "x:y");
}

#[test]
fn pattern_route_is_deferred() {
    assert_issue(
        &parse_la("@ ad sed \"orders:.*\"\nfunctio f() { }"),
        radix_diagnostics::DiagnosticId::AnswerPatternRouteDeferred,
    );
}

#[test]
fn missing_route_is_pointed() {
    assert_issue(
        &parse_la("@ ad\nfunctio f() { }"),
        radix_diagnostics::DiagnosticId::AnswerAnnotationRoute,
    );
    assert_issue(
        &parse_la("@ ad \"x:y\"\nfunctio f() { }"),
        radix_diagnostics::DiagnosticId::AnswerAnnotationRoute,
    );
}

#[test]
fn trailing_token_after_route_is_rejected() {
    assert_issue(
        &parse_la("@ ad 'x:y' extra\nfunctio f() { }"),
        radix_diagnostics::DiagnosticId::UnexpectedAnnotationToken,
    );
}

#[test]
fn ad_annotation_requires_a_functio() {
    assert_issue(
        &parse_la("@ ad 'x:y'\nsit numerus n ← 1"),
        radix_diagnostics::DiagnosticId::AnswerAnnotationRequiresFunction,
    );
}

#[test]
fn wrong_locale_ad_spellings_are_rejected() {
    assert_issue(
        &parse_en("@ ad 'x:y'\nfn f() { }"),
        radix_diagnostics::DiagnosticId::WrongLocaleAnnotation,
    );
}

#[test]
fn answer_and_responsum_are_legal_plain_binding_names() {
    let en = parse_en(
        "var _ answer ← 1\nanswer ← answer + 1\n@ answer 'x:y'\nfn f() { let _ x ← answer\nreturn x }",
    );
    assert!(en.success(), "en parse errors: {:?}", en.errors);

    let source = "varia _ responsum ← 1\nresponsum ← responsum + 1\n@ ad 'x:y'\nfunctio f() { sit _ x ← responsum\nredde x }";
    let la = parse_la(source);
    assert!(la.success(), "la parse errors: {:?}", la.errors);
    let no_pack = parse(lex(source));
    assert!(
        no_pack.success(),
        "no-pack parse errors: {:?}",
        no_pack.errors
    );
}
