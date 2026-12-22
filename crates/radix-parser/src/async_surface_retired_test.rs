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
            "stream" => Some("flumen"),
            "return" => Some("redde"),
            "main" => Some("incipit"),
            "import" => Some("importa"),
            "from" => Some("ex"),
            "future" => Some("futura"),
            "cursor" => Some("cursor"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "fiet" => Some("async"),
            "fiunt" => Some("generator"),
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

struct GermanAsyncPack;

impl KeywordPack for GermanAsyncPack {
    fn pack_id(&self) -> &'static str {
        "de"
    }
    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "funktion" => Some("functio"),
            "asynchron" => Some("fiet"),
            "generator" => Some("fiunt"),
            _ => None,
        }
    }
    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "fiet" => Some("asynchron"),
            "fiunt" => Some("generator"),
            _ => None,
        }
    }
    fn type_latin_key(&self, text: &str) -> Option<&str> {
        (text == "ganzzahl").then_some("signatus")
    }
    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

struct ThaiAsyncPack;

impl KeywordPack for ThaiAsyncPack {
    fn pack_id(&self) -> &'static str {
        "th-TH"
    }
    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "fn" => Some("functio"),
            _ => None,
        }
    }
    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "fiet" => Some("อะซิงก์"),
            "fiunt" => Some("สตรีม"),
            _ => None,
        }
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
            "await_const signed value ← future",
            radix_diagnostics::DiagnosticId::AwaitConstRetired,
        ),
        (
            "await_var signed value ← future",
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
        "fn stream() async_generator → signed { }",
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
fn stream_posture_replaces_two_words() {
    let parsed = parse_en("fn values() stream → signed { }");
    assert!(parsed.success(), "{:?}", parsed.errors);
    assert_retired(
        "fn values() async generator → signed { }",
        radix_diagnostics::DiagnosticId::AsyncGeneratorRetired,
    );
    let parsed = crate::parse(radix_lexer::lex(
        "functio values() fiet fiunt → signatus { }",
    ));
    assert!(
        parsed.errors.iter().any(
            |e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::AsyncGeneratorRetired)
        )
    );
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
    let parsed = parse_en("let signed async_generator ← 1");
    assert!(parsed.success(), "{:?}", parsed.errors);
}

#[test]
fn retired_async_statement_words_remain_callable_identifiers() {
    let parsed = parse_en(
        "fn await_const() { }\nfn await_var() { }\nfn return_await() { }\nfn async_main() { }\nfn async_generator() { }\nmain {\n    await_const()\n    await_var()\n    return_await()\n    async_main()\n    async_generator()\n}",
    );
    assert!(parsed.success(), "{:?}", parsed.errors);
}

#[test]
fn retired_carrier_type_heads_name_the_replacement() {
    for (word, replacement) in [
        ("promise", "async"),
        ("promissum", "async"),
        ("versprechen", "async"),
        ("คำมั่น", "async"),
        ("คํามั่น", "async"),
        ("約束", "async"),
        ("iterator", "generator"),
        ("反復子", "generator"),
        ("cursor_t", "generator"),
    ] {
        let source = format!("fn take({word}<signed> value) {{ }}");
        let parsed = parse_en(&source);
        let error = parsed
            .errors
            .iter()
            .find(|error| {
                error.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::CarrierTypeSpellingRetired)
            })
            .unwrap_or_else(|| panic!("missing retirement error for {word}: {:?}", parsed.errors));
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "replacement" && arg.value == replacement)
        );
    }
    for (word, replacement) in [("versprechen", "asynchron"), ("iterator", "generator")] {
        let source = format!("funktion take({word}<ganzzahl> value) {{ }}");
        let parsed = parse_with_options(
            lex_with_locale_pack(&source, &GermanAsyncPack),
            ParseOptions::default(),
        );
        let error = parsed
            .errors
            .iter()
            .find(|error| {
                error.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::CarrierTypeSpellingRetired)
            })
            .unwrap_or_else(|| panic!("missing retirement error for {word}: {:?}", parsed.errors));
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "replacement" && arg.value == replacement)
        );
    }
    for spelling in ["คำมั่น", "คํามั่น"] {
        let source = format!("fn take({spelling}<T> value) {{ }}");
        let parsed = parse_with_options(
            lex_with_locale_pack(&source, &ThaiAsyncPack),
            ParseOptions::default(),
        );
        let error = parsed
            .errors
            .iter()
            .find(|error| {
                error.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::CarrierTypeSpellingRetired)
            })
            .expect("retired Thai carrier type");
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "replacement" && arg.value == "อะซิงก์")
        );
    }
    for word in ["promise", "promissum", "iterator", "cursor_t"] {
        let source = format!("functio take({word}<signatus> value) {{ }}");
        let parsed = crate::test_support::parse_program_la(&source);
        let error = parsed
            .errors
            .iter()
            .find(|error| {
                error.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::CarrierTypeSpellingRetired)
            })
            .expect("retired carrier type");
        let replacement = if word == "promise" || word == "promissum" {
            "fiet"
        } else {
            "fiunt"
        };
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "replacement" && arg.value == replacement)
        );
    }
}

#[test]
fn carrier_type_heads_accept_nested_and_failable_forms() {
    for ty in [
        "async<signed>",
        "generator<signed>",
        "stream<signed>",
        "async<signed ⇥ string>",
        "stream<signed ⇥ string>",
        "async<generator<signed>>",
        "generator<async<signed>>",
        "stream<async<signed>>",
    ] {
        let source = format!("fn take({ty} value) {{ }}");
        let parsed = parse_en(&source);
        assert!(parsed.success(), "{ty}: {:?}", parsed.errors);
    }
}

#[test]
fn foreign_carrier_type_heads_suggest_reader_posture() {
    for (word, replacement) in [("asynchron", "async"), ("générateur", "generator")] {
        let source = format!("fn take({word}<signed> value) {{ }}");
        let parsed = parse_en(&source);
        let error = parsed
            .errors
            .iter()
            .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleType))
            .expect("foreign carrier type diagnostic");
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "expected" && arg.value == replacement),
            "{word}: {:?}",
            error.args
        );
    }
}

#[test]
fn english_carrier_head_suggests_translated_posture_without_type_row() {
    let parsed = parse_with_options(
        lex_with_locale_pack("funktion take(async<ganzzahl> value) { }", &GermanAsyncPack),
        ParseOptions::default(),
    );
    let error = parsed
        .errors
        .iter()
        .find(|e| e.diagnostic_id == Some(radix_diagnostics::DiagnosticId::WrongLocaleType))
        .expect("wrong locale type");
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "expected" && arg.value == "asynchron"),
        "{:?}",
        error.args
    );
}
