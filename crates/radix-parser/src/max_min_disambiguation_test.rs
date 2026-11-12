#![allow(clippy::float_cmp)]

//! K3 parser pins that the reduction operator words remain ordinary names
//! outside the owned `reducta via` expression form.

use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};

/// Minimal pack-authoritative English surface for the reduction grammar.
///
/// The real `en` pack also maps the declaration and type vocabulary; these
/// parser-only fixtures need only the words participating in the expression.
struct EnReductionPack;

impl KeywordPack for EnReductionPack {
    fn pack_id(&self) -> &'static str {
        "en"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "reduce" => Some("reducta"),
            "via" => Some("via"),
            "max" => Some("maxima"),
            "min" => Some("minima"),
            "from" => Some("ex"),
            "at" => Some("apud"),
            "per" => Some("pro"),
            "coalesce" => Some("vel"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "reducta" => Some("reduce"),
            "via" => Some("via"),
            "maxima" => Some("max"),
            "minima" => Some("min"),
            "ex" => Some("from"),
            "apud" => Some("at"),
            "pro" => Some("per"),
            "vel" => Some("coalesce"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &EnReductionPack))
}

fn assert_parse_ok(result: &ParseResult, source: &str) {
    assert!(
        result.success(),
        "expected parse success for {source:?}, got {:?}",
        result.errors
    );
}

#[test]
fn reduction_coalesce_clause_is_rejected_in_both_locales() {
    let cases = [
        (
            "reduce via max from w at [i] per k[i] coalesce 0.5",
            parse_en("reduce via max from w at [i] per k[i] coalesce 0.5"),
        ),
        (
            "reducta via maxima ex w apud [i] pro k[i] vel 0.5",
            crate::test_support::parse_program_la(
                "reducta via maxima ex w apud [i] pro k[i] vel 0.5",
            ),
        ),
    ];
    for (source, result) in cases {
        assert!(
            result.errors.iter().any(|error| {
                error
                    .args
                    .iter()
                    .any(|arg| arg.name == "issue" && arg.value == "reducta_identity_retired")
            }),
            "expected named retired-clause error for {source:?}, got {:?}",
            result.errors
        );
    }
}

#[test]
fn extrema_head_call_receiver_and_mid_expression_stay_ordinary() {
    // Latin operator words remain ordinary outside `reducta via`.
    for source in [
        "maxima(2, 3)",
        "minima(2, 3)",
        "x.maxima()",
        "x.minima()",
        "maxima + 1",
        "minima + 1",
    ] {
        assert_parse_ok(&crate::test_support::parse_program_la(source), source);
    }

    // The English operator words have the same ordinary-name behavior.
    for source in ["max(2, 3)", "min(2, 3)", "x.max()", "x.min()", "max + 1"] {
        assert_parse_ok(&parse_en(source), source);
    }
}

#[test]
fn retired_clause_names_coalesce_even_without_a_valid_fallback() {
    for source in [
        "reduce via max from w coalesce",
        "reduce via max from w coalesce )",
        "reduce via max from w at [i] coalesce",
        "reduce via max from w at [i] per k[i] coalesce )",
        "(reduce via max from w) coalesce 0.0",
        "((reduce via min from w)) coalesce",
        "reduce via max from w coalesce fallback at [i]",
    ] {
        let result = parse_en(source);
        let error = result
            .errors
            .iter()
            .find(|error| {
                error
                    .args
                    .iter()
                    .any(|arg| arg.name == "issue" && arg.value == "reducta_identity_retired")
            })
            .unwrap_or_else(|| {
                panic!(
                    "expected retired clause for {source:?}: {:?}",
                    result.errors
                )
            });
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "keyword" && arg.value == "coalesce")
        );
        assert_eq!(
            &source[error.span.start as usize..error.span.end as usize],
            "coalesce"
        );
    }
}

#[test]
fn optional_sources_and_unrelated_coalescing_remain_available() {
    for source in [
        "reduce via max from (w coalesce fallback)",
        "reduce via max from (w coalesce fallback) at [i]",
        "reduce via max from make(w coalesce fallback) at [i]",
        "reduce via max from w\nx coalesce fallback",
        "reduce via max from (reduce via min from (w coalesce fallback))",
    ] {
        assert_parse_ok(&parse_en(source), source);
    }
}
