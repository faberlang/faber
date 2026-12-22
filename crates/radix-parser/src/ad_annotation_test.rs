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
            "external" => Some("externa"),
            "async" => Some("fiet"),
            "fn" => Some("functio"),
            "public" => Some("publica"),
            "let" => Some("sit"),
            "var" => Some("varia"),
            "return" => Some("redde"),
            "if" => Some("si"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "ad" => Some("call"),
            "responsum" => Some("answer"),
            "externa" => Some("external"),
            "fiet" => Some("async"),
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
            // la spells the legacy annotation `@ ad` and the head form `responsum`.
            "ad" => Some("ad"),
            "responsum" => Some("responsum"),
            "externa" => Some("externa"),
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
            "responsum" => Some("responsum"),
            "externa" => Some("externa"),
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
fn expression_call_rejects_double_quoted_routes() {
    for source in [
        r#"let _ result ← call "runtime:echo""#,
        r#"let _ result ← call "runtime:echo" ("hello")"#,
    ] {
        let result = parse_en(source);
        assert_issue(&result, radix_diagnostics::DiagnosticId::AdAsciiRoute);
    }

    let result = parse_en("let _ result ← call 'runtime:echo'");
    assert!(result.success(), "parse errors: {:?}", result.errors);
    let result = parse_en("let _ result ← call");
    assert!(result.success(), "parse errors: {:?}", result.errors);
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
        &parse_la("@ ad 'x:y'\nsit signatus n ← 1"),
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
fn call_keyword_remains_an_identifier_without_a_route_literal() {
    let result = parse_en("fn f(bool call) { if call { call() } }\nlet _ s ← call 'x:y' (1)");
    assert!(result.success(), "{:?}", result.errors);
}

#[test]
fn route_handler_keywords_are_legal_plain_binding_names() {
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

#[test]
fn answer_head_bodied_and_external_parse_in_en_and_la() {
    let en = parse_en(
        "answer 'app:ping' () → string { return \"pong\" }\n\
         answer 'app:host' (string msg) external → string ⇥ string\n\
         answer 'app:events' () external async → string",
    );
    assert!(en.success(), "en parse errors: {:?}", en.errors);
    let program = en.program.as_ref().expect("program");
    assert_eq!(program.statements.len(), 3);

    let check_stmt = |idx: usize, expected_route: &str, expected_external: bool, has_body: bool| {
        let stmt = &program.statements[idx];
        let StmtKind::Func(func) = &stmt.kind else {
            panic!("stmt {idx} expected Func");
        };
        assert_eq!(func.body.is_some(), has_body);
        let route_ann = stmt
            .annotations
            .iter()
            .find_map(|a| match &a.kind {
                AnnotationKind::Route(ad) => Some(ad),
                _ => None,
            })
            .expect("route annotation");
        assert_eq!(en.interner.resolve(route_ann.route), expected_route);
        assert!(route_ann.head_form);
        assert_eq!(route_ann.external, expected_external);
    };

    check_stmt(0, "app:ping", false, true);
    check_stmt(1, "app:host", true, false);
    check_stmt(2, "app:events", true, false);

    let la = parse_la(
        "responsum 'app:ping' () → textus { redde \"pong\" }\n\
         responsum 'app:host' (textus msg) externa → textus",
    );
    assert!(la.success(), "la parse errors: {:?}", la.errors);
    assert_eq!(la.program.as_ref().expect("program").statements.len(), 2);
}

#[test]
fn answer_external_with_body_is_rejected_with_e1958() {
    assert_issue(
        &parse_en("answer 'app:host' () external → string { return \"bad\" }"),
        radix_diagnostics::DiagnosticId::AnswerExternalHasBody,
    );
    assert_issue(
        &parse_la("responsum 'app:host' () externa → textus { redde \"bad\" }"),
        radix_diagnostics::DiagnosticId::AnswerExternalHasBody,
    );
}

#[test]
fn answer_non_external_without_body_is_rejected() {
    assert_issue(
        &parse_en("answer 'app:ping' () → string"),
        radix_diagnostics::DiagnosticId::FunctionBodyAbsent,
    );
}

#[test]
fn external_and_answer_stay_ordinary_identifiers_outside_head() {
    let en = parse_en(
        "fn helper(signed external) → signed {\n\
         let signed answer ← external + 1\n\
         return answer\n\
         }",
    );
    assert!(en.success(), "en parse errors: {:?}", en.errors);
}
