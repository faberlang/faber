//! PARSE010 gates for the retired glued English async vocabulary.

use crate::{ParseErrorKind, ParseOptions, ParseResult, parse_with_options};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};

struct EnglishAsyncPack;

impl KeywordPack for EnglishAsyncPack {
    fn pack_id(&self) -> &'static str {
        "en"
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
            "return" => Some("redde"),
            "main" => Some("incipit"),
            "import" => Some("importa"),
            "from" => Some("ex"),
            "future" => Some("futura"),
            "cursor" => Some("cursor"),
            _ => None,
        }
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        (text == "int").then_some("numerus")
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse_with_options(
        lex_with_locale_pack(source, &EnglishAsyncPack),
        ParseOptions::default(),
    )
}

fn assert_retired(source: &str, expected: radix_diagnostics::DiagnosticId) {
    let parsed = parse_en(source);
    assert!(
        parsed.errors.iter().any(|error| {
            error.kind == ParseErrorKind::DeclarationInvalid
                && error.diagnostic_id == Some(expected)
        }),
        "expected {expected:?} for {source:?}, got {:?}",
        parsed.errors
    );
}

#[test]
fn glued_async_statement_words_have_named_retirement_diagnostics() {
    for (source, expected) in [
        (
            "await_const int value ← future",
            radix_diagnostics::DiagnosticId::AwaitConstRetired,
        ),
        (
            "await_var int value ← future",
            radix_diagnostics::DiagnosticId::AwaitVarRetired,
        ),
        (
            "return_await future",
            radix_diagnostics::DiagnosticId::ReturnAwaitRetired,
        ),
        (
            "async_main { }",
            radix_diagnostics::DiagnosticId::AsyncMainRetired,
        ),
    ] {
        assert_retired(source, expected);
    }
}

#[test]
fn glued_async_generator_posture_has_named_retirement_diagnostic() {
    assert_retired(
        "fn stream() async_generator → int { }",
        radix_diagnostics::DiagnosticId::AsyncGeneratorRetired,
    );
}

#[test]
fn posture_annotations_have_named_retirement_diagnostics() {
    for (source, expected) in [
        (
            "@ future\nfn task() async { }",
            radix_diagnostics::DiagnosticId::FutureAnnotationRetired,
        ),
        (
            "@ future { }\nfn task() async { }",
            radix_diagnostics::DiagnosticId::FutureAnnotationRetired,
        ),
        (
            "@ cursor\nfn stream() generator { }",
            radix_diagnostics::DiagnosticId::CursorAnnotationRetired,
        ),
    ] {
        assert_retired(source, expected);
    }
}

#[test]
fn active_async_generator_posture_remains_two_words() {
    let parsed = parse_en("fn stream() async generator → int { }");
    assert!(parsed.success(), "{:?}", parsed.errors);
}

#[test]
fn async_main_replacement_is_main_with_the_async_posture_after_its_inputs() {
    let parsed = parse_en("main async { }");
    assert!(parsed.success(), "{:?}", parsed.errors);
}

#[test]
fn bare_import_before_async_main_keeps_the_entry_keyword_out_of_the_binding() {
    let parsed = parse_en("import from \"norma:process\"\n\nmain async { }");
    assert!(parsed.success(), "{:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("program");
    assert!(program.statements.iter().any(|stmt| matches!(
        &stmt.kind,
        radix_syntax::StmtKind::Entry(entry) if entry.is_async
    )));
}

#[test]
fn retired_async_words_remain_identifiers_outside_their_old_slots() {
    let parsed = parse_en("let int async_generator ← 1");
    assert!(parsed.success(), "{:?}", parsed.errors);
}

#[test]
fn retired_async_statement_words_remain_callable_identifiers() {
    let parsed = parse_en(
        "fn await_const() { }\nfn await_var() { }\nfn return_await() { }\nfn async_main() { }\nfn async_generator() { }\nmain {\n    await_const()\n    await_var()\n    return_await()\n    async_main()\n    async_generator()\n}",
    );
    assert!(parsed.success(), "{:?}", parsed.errors);
}
