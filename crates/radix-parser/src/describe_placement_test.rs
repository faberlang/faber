//! Test declaration placement diagnostics and source locations.
use crate::{ParseResult, parse};
use radix_diagnostics::DiagnosticId;
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};

struct English;
impl KeywordPack for English {
    fn pack_id(&self) -> &'static str {
        "en"
    }
    fn keyword_token_kind(&self, _: &str) -> Option<TokenKind> {
        None
    }
    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "test" => Some("proba"),
            "describe" => Some("probandum"),
            "if" => Some("si"),
            "true" => Some("verum"),
            _ => None,
        }
    }
    fn type_latin_key(&self, _: &str) -> Option<&str> {
        None
    }
    fn keyword_suggestion(&self, _: &str) -> Option<String> {
        None
    }
}
fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &English))
}

#[test]
fn describe_placement_refuses_inside_test_at_header() {
    for source in [
        "test \"outer\" { describe \"inner\" { test \"case\" {} } }",
        "describe \"group\" { test \"outer\" { if true { describe \"inner\" {} } } }",
    ] {
        let result = parse_en(source);
        let errors: Vec<_> = result
            .errors
            .iter()
            .filter(|e| e.diagnostic_id == Some(DiagnosticId::DescribeInsideTest))
            .collect();
        assert_eq!(errors.len(), 1, "{:?}", result.errors);
        let span = errors[0].span;
        let offset = source.rfind("describe").unwrap();
        assert_eq!(
            (span.start as usize, span.end as usize),
            (offset, offset + "describe".len())
        );
    }
}

#[test]
fn describe_placement_accepts_describe_groups_with_tests() {
    let result = parse_en(
        "describe \"outer\" { test \"one\" {} describe \"inner\" { test \"two\" {} } } test \"standalone\" {}",
    );
    assert!(result.success(), "{:?}", result.errors);
}
