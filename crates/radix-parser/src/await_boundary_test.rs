//! Statement-boundary `await` refusal: nested sub-expression uses (operator
//! ruling 2026-12-04).
//!
//! `exspecta` (en `await`) is admitted only at flat statement boundaries. Every
//! legal slot consumes the keyword before expression parsing starts, so a claim
//! reaching the expression parser is a nested use: call arguments, conditions,
//! parenthesized receiver chains, and binary operands are all refused with the
//! named bind-or-lift diagnostic. The word stays an ordinary identifier where an
//! expression cannot continue it (an adjacent call or index, a member, a lone operand).

use crate::ParseResult;
use crate::test_support::{parse_ok_la, parse_program_la};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{ExprKind, StmtKind};

struct AwaitBoundaryEnPack;

impl KeywordPack for AwaitBoundaryEnPack {
    fn pack_id(&self) -> &'static str {
        "en-await-boundary"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "fn" => Some("functio"),
            "let" => Some("sit"),
            "mut" => Some("varia"),
            "async" => Some("fiet"),
            "generator" => Some("fiunt"),
            "stream" => Some("flumen"),
            "await" => Some("exspecta"),
            "return" => Some("redde"),
            "yield" => Some("cede"),
            "if" => Some("si"),
            "note" => Some("nota"),
            "signed" => Some("signatus"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        (text == "signed").then_some("signatus")
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_en(source: &str) -> ParseResult {
    crate::parse(lex_with_locale_pack(source, &AwaitBoundaryEnPack))
}

fn assert_refused_la(source: &str) {
    let result = parse_program_la(source);
    assert!(
        result.errors.iter().any(|err| err.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::AwaitRequiresStatementBoundary)),
        "expected the nested-await refusal for {source:?}, got {:?}",
        result.errors
    );
}

fn assert_refused_en(source: &str) {
    let result = parse_en(source);
    assert!(
        result.errors.iter().any(|err| err.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::AwaitRequiresStatementBoundary)),
        "expected the nested-await refusal for {source:?}, got {:?}",
        result.errors
    );
}

#[test]
fn rejects_await_in_call_argument() {
    assert_refused_la("functio f() fiet → vacuum { g(exspecta fut()) }");
    assert_refused_en("fn f() async { g(await fut()) }");
}

#[test]
fn rejects_nested_await_with_parenthesized_promise() {
    assert_refused_la("functio f() fiet → vacuum { g(exspecta (fut())) }");
    assert_refused_en("fn f() async { g(await (fut())) }");
    assert_refused_la("functio f() fiet → vacuum { si exspecta (paratus()) { tacet } }");
    assert_refused_en("fn f() async { if await (ready()) { } }");
}

#[test]
fn rejects_await_in_condition() {
    assert_refused_la("functio f() fiet → vacuum { si exspecta paratus() { tacet } }");
    assert_refused_en("fn f() async { if await ready() { } }");
}

#[test]
fn rejects_await_in_parenthesized_receiver_chain() {
    assert_refused_la("functio f() fiet → vacuum { (exspecta paratus()).curre() }");
    assert_refused_en("fn f() async { (await ready()).run() }");
}

#[test]
fn rejects_await_in_binary_operand() {
    assert_refused_la("functio f() fiet → vacuum { nota exspecta fut() + 1 }");
    assert_refused_en("fn f() async { note await fut() + 1 }");
}

#[test]
fn rejects_statement_await_binary_result() {
    assert_refused_la("functio f() fiet → vacuum { exspecta fut() + 1 }");
    assert_refused_en("fn f() async { await fut() + 1 }");
    assert_refused_la("functio f() fiet → signatus { redde exspecta fut() + 1 }");
    assert_refused_en("fn f() async { await fut() ✓ left() ✗ right() }");
}

#[test]
fn rejects_await_in_initializer_operand() {
    // The initializer arrow introduces an ordinary expression; an `exspecta`
    // operand inside that expression is a nested use, not a statement-boundary
    // binding.
    assert_refused_la("functio f() fiet → vacuum { sit _ x ← 1 + exspecta fut() }");
    assert_refused_en("fn f() async { let _ x ← 1 + await fut() }");
}

#[test]
fn await_word_remains_an_ordinary_identifier() {
    // A call, a member, an index, and a lone operand continue or end a normal
    // identifier expression, so the same spelling parses as a name.
    for source in [
        "functio f() fiet → vacuum { sit _ x ← exspecta(1) }",
        "functio f() fiet → vacuum { sit _ x ← exspecta.campus }",
        "functio f() fiet → vacuum { sit _ x ← exspecta[0] }",
        "functio f() fiet → vacuum { sit _ x ← exspecta }",
    ] {
        let result = parse_program_la(source);
        assert!(
            !result.errors.iter().any(|err| err.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::AwaitRequiresStatementBoundary)),
            "identifier use must not be refused: {source:?}, got {:?}",
            result.errors
        );
    }
}

#[test]
fn statement_boundary_await_forms_still_parse() {
    // The discard statement and `redde exspecta` consume the keyword before
    // expression parsing, so they keep parsing after the refusal gate.
    let result = parse_ok_la("functio f() fiet → vacuum { exspecta fut() }");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function declaration");
    };
    let body = func.body.as_ref().expect("body");
    assert!(matches!(body.statements[0].kind, StmtKind::AwaitDiscard(_)));

    let result = parse_ok_la("functio f() fiet → vacuum { exspecta futures[i + 1].get() }");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function declaration");
    };
    assert!(matches!(
        func.body.as_ref().unwrap().statements[0].kind,
        StmtKind::AwaitDiscard(_)
    ));

    let result = parse_ok_la("functio f() fiet → signatus { redde exspecta fut() }");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function declaration");
    };
    let body = func.body.as_ref().expect("body");
    assert!(matches!(body.statements[0].kind, StmtKind::ReturnAwait(_)));

    // `exspecta` on its own line after a bare `redde` stays the discard
    // statement, not a nested operand of the return.
    let result = parse_ok_la("functio f() fiet → vacuum {\n    redde\n    exspecta fut()\n}");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function declaration");
    };
    let body = func.body.as_ref().expect("body");
    assert_eq!(body.statements.len(), 2);
}

#[test]
fn newline_separates_identifier_use_from_next_statement() {
    // `sit _ x ← exspecta` followed by a statement starting on the next line:
    // the operand guard must not read the next line's word as the awaited
    // operand of this initializer.
    let result = parse_ok_la("functio f() fiet → vacuum { sit _ x ← exspecta\nfut() }");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!("expected function declaration");
    };
    let body = func.body.as_ref().expect("body");
    let StmtKind::Var(decl) = &body.statements[0].kind else {
        panic!("expected var declaration");
    };
    assert!(matches!(
        decl.init.as_deref().map(|init| &init.kind),
        Some(ExprKind::Ident(_))
    ));
}

#[test]
fn adjacent_await_call_remains_an_identifier_call() {
    for source in [
        "functio f() fiet → vacuum { sit _ x ← exspecta(fut) }",
        "fn f() async { let _ x ← await(fut) }",
    ] {
        let result = if source.starts_with("fn ") {
            parse_en(source)
        } else {
            parse_program_la(source)
        };
        assert!(result.errors.is_empty(), "{:?}", result.errors);
        let StmtKind::Func(func) = &result.program.as_ref().unwrap().statements[0].kind else {
            panic!("expected function");
        };
        let StmtKind::Var(decl) = &func.body.as_ref().unwrap().statements[0].kind else {
            panic!("expected binding");
        };
        assert!(!decl.is_await());
        assert!(matches!(
            decl.init.as_deref().map(|e| &e.kind),
            Some(ExprKind::Call(_))
        ));
    }
}

#[test]
fn arrow_await_named_binding_parses_as_await_binding() {
    for source in [
        "functio f() fiet → vacuum { sit _ x ← exspecta fut() }",
        "functio f() fiet → vacuum { varia _ x ← exspecta futures[i] }",
        "functio f() fiet → vacuum { sit _ x ← exspecta (fut) }",
        "functio f() fiet → vacuum { varia _ x ← exspecta (futures[i]) }",
    ] {
        let result = parse_ok_la(source);
        let StmtKind::Func(func) = &result.program.as_ref().unwrap().statements[0].kind else {
            panic!("expected function");
        };
        let StmtKind::Var(decl) = &func.body.as_ref().unwrap().statements[0].kind else {
            panic!("expected binding");
        };
        assert!(decl.is_await());
        assert_eq!(decl.await_form, Some(radix_syntax::AwaitBindingForm::Arrow));
    }
    for source in [
        "fn f() async { let _ x ← await fut() }",
        "fn f() async { let _ x ← await (fut) }",
        "fn f() async { mut _ x ← await (futures[i]) }",
    ] {
        let result = parse_en(source);
        assert!(result.errors.is_empty(), "{:?}", result.errors);
        let StmtKind::Func(func) = &result.program.as_ref().unwrap().statements[0].kind else {
            panic!("expected function");
        };
        let StmtKind::Var(decl) = &func.body.as_ref().unwrap().statements[0].kind else {
            panic!("expected binding");
        };
        assert!(decl.is_await(), "{source}");
    }
    assert_refused_en("fn f() async { let _ x ← await fut() + 1 }");
    assert_refused_la("functio f() fiet → vacuum { sit textus x ← exemplum exspecta fut() }");
}

#[test]
fn arrow_await_destructuring_parses() {
    for source in [
        "functio f() fiet { sit [a, b] ← exspecta fut() }",
        "functio f() fiet { varia {a, b} ← exspecta fut() }",
        "fn f() async { let [a, b] ← await fut() }",
        "fn f() async { mut {a, b} ← await fut() }",
    ] {
        let result = if source.starts_with("fn ") {
            parse_en(source)
        } else {
            parse_program_la(source)
        };
        assert!(result.errors.is_empty(), "{source}: {:?}", result.errors);
        let StmtKind::Func(func) = &result.program.as_ref().unwrap().statements[0].kind else {
            panic!("function")
        };
        let StmtKind::Var(decl) = &func.body.as_ref().unwrap().statements[0].kind else {
            panic!("declaration")
        };
        assert!(decl.is_await());
    }
    assert_refused_en("fn f() async { let [a] ← await fut() + 1 }");
}

#[test]
fn rejects_await_in_json_values() {
    for source in [
        "functio f() fiet { sit _ x ← {\"a\": exspecta fut()} }",
        "functio f() fiet { sit _ x ← {\"a\": [1, -exspecta fut()]} }",
    ] {
        assert_refused_la(source);
    }
    for source in [
        "fn f() async { let _ x ← {\"a\": await fut()} }",
        "fn f() async { let _ x ← {\"a\": [1, -await fut()]} }",
    ] {
        assert_refused_en(source);
    }
    let result = parse_program_la("functio f() { sit _ x ← {\"a\": ignotus} }");
    assert!(result.errors.iter().any(|error| error.diagnostic_id
        == Some(radix_diagnostics::DiagnosticId::JsonUnknownIdentifierValue)));
}

#[test]
fn rejects_nested_await_at_literal_field_boundaries() {
    for source in [
        "functio f() fiet { sit _ x ← {\"a\": 1, exspecta fut(): 2} }",
        "functio f() fiet { sit _ x ← Res { a ← 1, exspecta fut() } }",
        "functio f() fiet { sit _ x ← finge Res { a ← 1, exspecta fut() } }",
    ] {
        assert_refused_la(source);
    }
    for source in [
        "fn f() async { let _ x ← {\"a\": 1, await fut(): 2} }",
        "fn f() async { let _ x ← Res { a ← 1, await fut() } }",
    ] {
        assert_refused_en(source);
    }
    // Ordinary field names and JSON's existing quoted-key diagnostic survive.
    let result = parse_program_la("functio f() { sit _ x ← Res { a ← 1, exspecta } }");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    let result = parse_program_la("functio f() { sit _ x ← {\"a\": 1, ignotus: 2} }");
    assert!(
        result.errors.iter().any(
            |error| error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::JsonQuotedKey)
        )
    );
}

#[test]
fn rejects_nested_await_with_array_operand() {
    assert_refused_la("functio f() fiet { g(exspecta [fut()]) }");
    assert_refused_en("fn f() async { g(await [fut()]) }");
    assert_refused_la("functio f() fiet { si exspecta [paratus()] { tacet } }");
    assert_refused_en("fn f() async { if await [ready()] { } }");
    let result = parse_program_la("functio f() { sit _ x ← exspecta[0] }");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
}

#[test]
fn yield_await_parses_as_statement_boundary_form() {
    // `cede exspecta future` mirrors `redde exspecta`: the introducer consumes
    // the keyword before expression parsing, so the promise stays flat and the
    // operand may be a compound expression without operators on the result.
    for source in [
        "functio f() flumen → signatus { cede exspecta fut() }",
        "functio f() flumen → signatus { cede exspecta (fut()) }",
        "functio f() flumen → signatus { cede exspecta futures[i + 1].get() }",
    ] {
        let result = parse_ok_la(source);
        let StmtKind::Func(func) = &result.program.as_ref().expect("program").statements[0].kind
        else {
            panic!("function")
        };
        assert!(
            matches!(
                func.body.as_ref().expect("body").statements[0].kind,
                StmtKind::YieldAwait(_)
            ),
            "{source}"
        );
    }
    for source in [
        "fn f() stream → signed { yield await fut() }",
        "fn f() stream → signed { yield await (fut()) }",
    ] {
        let result = parse_en(source);
        assert!(result.errors.is_empty(), "{source}: {:?}", result.errors);
        let StmtKind::Func(func) = &result.program.as_ref().expect("program").statements[0].kind
        else {
            panic!("function")
        };
        assert!(
            matches!(
                func.body.as_ref().expect("body").statements[0].kind,
                StmtKind::YieldAwait(_)
            ),
            "{source}"
        );
    }
    // An operator on the awaited result is a nested use, refused by name.
    assert_refused_la("functio f() flumen → signatus { cede exspecta fut() + 1 }");
    assert_refused_en("fn f() stream → signed { yield await fut() + 1 }");
    // `cede 1 + await fut()` reaches the refusal through the value expression.
    assert_refused_la("functio f() flumen → signatus { cede 1 + exspecta fut() }");
    assert_refused_en("fn f() stream → signed { yield 1 + await fut() }");
}

#[test]
fn rejects_nested_await_with_json_operand_without_claiming_a_block() {
    assert_refused_la("functio f() fiet { g(exspecta {\"a\": 1}) }");
    assert_refused_en("fn f() async { g(await {\"a\": 1}) }");
    // A condition named exspecta followed by a block is not an await prefix.
    let result = parse_program_la("functio f() { si exspecta { nota 1 } }");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
}

#[test]
fn rejects_operators_applied_to_statement_await_result() {
    for source in [
        "functio f() fiet { exspecta fut() ↦ signatus }",
        "functio f() fiet { redde exspecta fut() ∷ signatus }",
        "functio f() flumen → signatus { cede exspecta fut() ‥ 2 }",
    ] {
        assert_refused_la(source);
    }
    for source in [
        "fn f() async { await fut() ↦ signed }",
        "fn f() async { return await fut() ∷ signed }",
    ] {
        assert_refused_en(source);
    }
    // An operator explicitly inside the promise operand remains an operand.
    let result = parse_program_la("functio f() fiet { exspecta (fut() ↦ Promissum) }");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
}

#[test]
fn rejects_unary_and_conditional_operands_in_both_locales() {
    assert_refused_en("fn f() async { let _ x ← -await fut() }");
    assert_refused_la("functio f() fiet { sit _ x ← -exspecta fut() }");
    assert_refused_en("fn f() async { let _ x ← flag ✓ await fut() ✗ other() }");
    assert_refused_la("functio f() fiet { sit _ x ← flag ✓ exspecta fut() ✗ other() }");
}
