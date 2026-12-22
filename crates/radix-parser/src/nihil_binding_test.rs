//! A declared value binding named `nihil` reads as that binding.
//!
//! `nihil` in value position is the retired null spelling (`PARSE030
//! retired_null_value_spelling`). Keywords are contextual and a binding may
//! shadow them (operator ruling 2026-10-01), so once a variable or parameter
//! named `nihil` is declared, a read of it is an ordinary identifier read. A
//! bare `nihil` with no such binding keeps the named error. The check does not
//! read the locale; the `en` cases use a minimal pack, the `la` cases the
//! default Latin surface.

use crate::test_support::parse_ok_la;
use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};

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
            "fn" => Some("functio"),
            "mut" => Some("varia"),
            "const" => Some("fixum"),
            "let" => Some("sit"),
            "print" => Some("scribe"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        (latin_key == "nulla").then_some("null")
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }

    fn type_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "signed" => Some("signatus"),
            "none" => Some("nihil"),
            _ => None,
        }
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &EnPack))
}

fn retired_issue_reported(result: &ParseResult) -> bool {
    result.errors.iter().any(|error| {
        error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::RetiredNullValueSpelling)
    })
}

#[test]
fn la_declared_nihil_variable_reads_as_the_binding() {
    let _ = parse_ok_la("functio f() {\n    varia signatus nihil ← 1\n    scribe nihil\n}\n");
}

#[test]
fn en_declared_nihil_variable_reads_as_the_binding() {
    let result = parse_en("fn f() {\n    mut signed nihil ← 1\n    print nihil\n}\n");
    assert!(
        result.success(),
        "declared `nihil` must read as a variable: {:?}",
        result.errors
    );
}

#[test]
fn en_bare_nihil_without_binding_stays_retired_null_spelling() {
    let result = parse_en("fn f() {\n    print nihil\n}\n");
    assert!(
        retired_issue_reported(&result),
        "bare `nihil` must report retired_null_value_spelling: {:?}",
        result.errors
    );
}

#[test]
fn en_bare_none_in_value_position_reports_the_null_value_hint() {
    let result = parse_en("functio f() {\n    redde none\n}\n");
    let error = result
        .errors
        .iter()
        .find(|error| {
            error.diagnostic_id == Some(radix_diagnostics::DiagnosticId::RetiredNullValueSpelling)
        })
        .unwrap_or_else(|| {
            panic!(
                "expected retired_null_value_spelling, got: {:?}",
                result.errors
            )
        });
    assert_eq!(
        error
            .args
            .iter()
            .find(|arg| arg.name == "replacement")
            .map(|arg| arg.value.as_str()),
        Some("null"),
        "the hint must name the reader's null value word"
    );
}

#[test]
fn en_declared_none_variable_reads_as_the_binding() {
    let result = parse_en("fn f() {\n    mut signed none ← 1\n    print none\n}\n");
    assert!(result.success(), "{:?}", result.errors);
}

#[test]
fn en_bound_localized_name_does_not_bind_canonical_name() {
    let result = parse_en("fn f() {\n    mut signed none ← 1\n    print nihil\n}\n");
    assert!(retired_issue_reported(&result), "{:?}", result.errors);
}
