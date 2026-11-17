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
            "each" => Some("singula"),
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
            "singula" => Some("each"),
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
fn coalesce_after_a_grouped_reduction_is_the_general_operator_in_both_locales() {
    // Ruling 2026-11-12 item 5: the reduction owns no fallback slot; a following `coalesce`
    // applies to the reduction's result.
    for (source, result) in [
        (
            "reduce via max from w at [i] per k[i] each coalesce 0.5",
            parse_en("reduce via max from w at [i] per k[i] each coalesce 0.5"),
        ),
        (
            "reducta via maxima ex w apud [i] pro k[i] singula vel 0.5",
            crate::test_support::parse_program_la(
                "reducta via maxima ex w apud [i] pro k[i] singula vel 0.5",
            ),
        ),
    ] {
        assert_coalesces_a_reduction(&result, source);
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
fn a_reduction_without_a_closer_is_refused_by_name() {
    // Ruling 2026-11-12 item 1: a reduction ends with a body or `each`.
    for source in [
        "reduce via max from w",
        "reduce via max from w at [i]",
        "reduce via max from w at [i] per k[i]",
        "reduce via max from w coalesce 0.0",
    ] {
        let result = parse_en(source);
        let error = result
            .errors
            .iter()
            .find(|error| {
                error
                    .args
                    .iter()
                    .any(|arg| arg.name == "issue" && arg.value == "reducta_requires_closer")
            })
            .unwrap_or_else(|| {
                panic!(
                    "expected a named refusal for {source:?}: {:?}",
                    result.errors
                )
            });
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "keyword" && arg.value == "each"),
            "{source:?}: {:?}",
            error.args
        );
    }
}

#[test]
fn coalesce_after_a_finished_reduction_is_the_general_operator() {
    for source in [
        "reduce via max from w each coalesce 0.0",
        "reduce via max from w at [i] each coalesce 0.0",
        "reduce via max from w at [i] per k[i] each coalesce 0.0",
        "(reduce via max from w each) coalesce 0.0",
        "((reduce via min from w each)) coalesce 0.0",
    ] {
        assert_coalesces_a_reduction(&parse_en(source), source);
    }
}

/// The source parses to one `coalesce` whose left side is the reduction (through any
/// parentheses), and the reduction carries no identity of its own.
fn assert_coalesces_a_reduction(result: &ParseResult, source: &str) {
    assert_parse_ok(result, source);
    let program = result.program.as_ref().expect("program");
    let radix_syntax::StmtKind::Expr(statement) = &program.statements[0].kind else {
        panic!("expected an expression statement for {source:?}");
    };
    let radix_syntax::ExprKind::Binary(coalesce) = &statement.expr.kind else {
        panic!(
            "expected a coalesce for {source:?}, got {:?}",
            statement.expr.kind
        );
    };
    assert_eq!(coalesce.op, radix_syntax::BinOp::Coalesce, "{source:?}");
    let mut lhs = coalesce.lhs.as_ref();
    while let radix_syntax::ExprKind::Paren(inner) = &lhs.kind {
        lhs = inner;
    }
    let radix_syntax::ExprKind::Reducta(reduction) = &lhs.kind else {
        panic!(
            "expected the reduction on the left for {source:?}, got {:?}",
            lhs.kind
        );
    };
    assert!(
        reduction.identity.is_none(),
        "{source:?}: the reduction owns no fallback"
    );
}

#[test]
fn optional_sources_and_unrelated_coalescing_remain_available() {
    // The source is a full expression (ruling 2026-11-12 item 3), so it may coalesce
    // without parentheses; the closer marks where the reduction ends.
    for source in [
        "reduce via max from w coalesce fallback each",
        "reduce via max from (w coalesce fallback) each",
        "reduce via max from (w coalesce fallback) at [i] each",
        "reduce via max from make(w coalesce fallback) at [i] each",
        "reduce via max from w each\nx coalesce fallback",
        "reduce via max from (reduce via min from (w coalesce fallback) each) each",
    ] {
        assert_parse_ok(&parse_en(source), source);
    }
}
