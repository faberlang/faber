//! The `sponte` (en `optional`) parameter modifier is retired (`E1889`).
//!
//! A post-name marker on a parameter is refused in both locales and recovered as
//! an unmarked parameter, so `ut` / `vel` still parse. The same marker on a genus
//! field is not a parameter and stays accepted.

use crate::{ParseResult, parse};
use radix_diagnostics::DiagnosticId;
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::StmtKind;

struct EnPack;

impl KeywordPack for EnPack {
    fn pack_id(&self) -> &'static str {
        "en"
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "fn" => Some("functio"),
            "optional" => Some("sponte"),
            "number" => Some("signatus"),
            "string" => Some("textus"),
            "return" => Some("redde"),
            "coalesce" => Some("vel"),
            "null" => Some("nulla"),
            "as" => Some("ut"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "functio" => Some("fn"),
            "sponte" => Some("optional"),
            "signatus" => Some("number"),
            "textus" => Some("string"),
            "redde" => Some("return"),
            "vel" => Some("coalesce"),
            "nulla" => Some("null"),
            "ut" => Some("as"),
            _ => None,
        }
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &EnPack))
}

fn retired(result: &ParseResult) -> &crate::ParseError {
    assert_eq!(
        result.errors.len(),
        1,
        "exactly one error: {:?}",
        result.errors
    );
    let err = &result.errors[0];
    assert_eq!(
        err.diagnostic_id,
        Some(DiagnosticId::OptionalParameterRetired)
    );
    err
}

fn arg<'a>(err: &'a crate::ParseError, name: &str) -> &'a str {
    err.args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
        .unwrap_or_else(|| panic!("missing arg {name}: {:?}", err.args))
}

#[test]
fn latin_sponte_parameter_is_retired() {
    let result = crate::test_support::parse_program_la(
        "functio describe(signatus x sponte) → textus { redde \"nihil\" }",
    );
    let err = retired(&result);
    assert_eq!(arg(err, "keyword"), "sponte");
}

#[test]
fn english_optional_parameter_is_retired() {
    let result = parse_en("fn describe(number x optional) → string { return \"none\" }");
    let err = retired(&result);
    assert_eq!(arg(err, "keyword"), "optional");
}

#[test]
fn retired_marker_recovers_and_keeps_alias_and_default() {
    let result = parse_en("fn f(number x optional as y coalesce 1) → number { return y }");
    let err = retired(&result);
    assert_eq!(arg(err, "keyword"), "optional");
    let program = result.program.as_ref().expect("program");
    let StmtKind::Func(func) = &program.statements[0].kind else {
        panic!(
            "expected function declaration, got {:?}",
            program.statements
        );
    };
    let param = &func.params[0];
    assert!(!param.sponte);
    assert!(
        param.alias.is_some(),
        "alias after the retired marker still parses"
    );
    assert!(
        param.default.is_some(),
        "default after the retired marker still parses"
    );
}

#[test]
fn nullable_type_with_coalesce_default_is_the_replacement() {
    let result = parse_en(
        "fn describe(number ∪ none x coalesce null) → string { return \"none\" }\nfn g() → string { return describe() }",
    );
    assert!(result.errors.is_empty(), "{:?}", result.errors);
}

#[test]
fn genus_field_sponte_is_not_a_parameter() {
    let result = crate::test_support::parse_program_la(
        "genus Punctum {\n    varia signatus x sponte\n    sit textus nomen = \"a\"\n}\n",
    );
    assert!(result.errors.is_empty(), "{:?}", result.errors);
}
