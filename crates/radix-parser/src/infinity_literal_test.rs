//! IL-1 parser pins for the contextual infinity and NaN literals.

use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{ExprKind, StmtKind};

struct EnglishNanPack;

impl KeywordPack for EnglishNanPack {
    fn pack_id(&self) -> &'static str {
        "en"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        (text == "NaN").then_some("nonnumerus")
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        (latin_key == "nonnumerus").then_some("NaN")
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

struct LatinNanPack;

impl KeywordPack for LatinNanPack {
    fn pack_id(&self) -> &'static str {
        "la"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        (text == "NaN").then_some("nonnumerus")
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        (latin_key == "nonnumerus").then_some("NaN")
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn first_expr(result: &ParseResult) -> &ExprKind {
    let statement = &result.program.as_ref().expect("program").statements[0];
    let StmtKind::Expr(statement) = &statement.kind else {
        panic!("expected expression statement: {:?}", statement.kind);
    };
    &statement.expr.kind
}

#[test]
fn infinity_glyph_is_an_infinity_literal_in_the_primary_slot() {
    let positive = crate::test_support::parse_program_la("∞");
    assert!(positive.success(), "parse errors: {:?}", positive.errors);
    assert!(matches!(
        first_expr(&positive),
        ExprKind::Literal(radix_syntax::Literal::Infinity)
    ));

    let negative = crate::test_support::parse_program_la("-∞");
    assert!(negative.success(), "parse errors: {:?}", negative.errors);
    assert!(matches!(
        first_expr(&negative),
        ExprKind::Unary(unary)
            if matches!(unary.op, radix_syntax::UnOp::Neg)
                && matches!(
                    unary.operand.kind,
                    ExprKind::Literal(radix_syntax::Literal::Infinity)
                )
    ));
}

#[test]
fn json_literal_rejects_infinity() {
    let positive = crate::test_support::parse_program_la(r#"{ "x": ∞ }"#);
    assert!(!positive.success(), "JSON must reject ∞");

    let negative = crate::test_support::parse_program_la(r#"{ "x": -∞ }"#);
    assert!(!negative.success(), "JSON must reject -∞");
}

#[test]
fn universal_nan_claims_only_literal_slots_across_locales() {
    let latin = crate::test_support::parse_program_la("NaN + 1.0");
    assert!(latin.success(), "parse errors: {:?}", latin.errors);
    assert!(matches!(
        first_expr(&latin),
        ExprKind::Binary(bin)
            if matches!(
                bin.lhs.kind,
                ExprKind::KeywordLiteral(radix_syntax::KeywordLiteralExpr {
                    literal: radix_syntax::Literal::NaN,
                    ..
                })
            )
    ));

    let english = parse(lex_with_locale_pack("NaN + 1.0", &EnglishNanPack));
    assert!(english.success(), "parse errors: {:?}", english.errors);
    assert!(matches!(
        first_expr(&english),
        ExprKind::Binary(bin)
            if matches!(
                bin.lhs.kind,
                ExprKind::KeywordLiteral(radix_syntax::KeywordLiteralExpr {
                    literal: radix_syntax::Literal::NaN,
                    ..
                })
            )
    ));

    let latin_pack = parse(lex_with_locale_pack("NaN + 1.0", &LatinNanPack));
    assert!(
        latin_pack.success(),
        "parse errors: {:?}",
        latin_pack.errors
    );
    assert!(matches!(
        first_expr(&latin_pack),
        ExprKind::Binary(bin)
            if matches!(
                bin.lhs.kind,
                ExprKind::KeywordLiteral(radix_syntax::KeywordLiteralExpr {
                    literal: radix_syntax::Literal::NaN,
                    ..
                })
            )
    ));

    // A call head stays an ordinary identifier rather than becoming a NaN
    // value or retired spelling error. Member names are parsed by the member slot.
    for call_src in ["NaN(1.0)", "nan(1.0)", "nonnumerus(1.0)"] {
        let call = crate::test_support::parse_program_la(call_src);
        assert!(
            call.success(),
            "parse errors for {call_src}: {:?}",
            call.errors
        );
        assert!(matches!(first_expr(&call), ExprKind::Call(_)));
    }
    for member_src in ["value.nan()", "value.nonnumerus()"] {
        let member = crate::test_support::parse_program_la(member_src);
        assert!(
            member.success(),
            "parse errors for {member_src}: {:?}",
            member.errors
        );
        assert!(matches!(first_expr(&member), ExprKind::Call(_)));
    }

    let declaration =
        crate::test_support::parse_program_la("functio nan(signatus x) → signatus { redde x }");
    assert!(
        declaration.success(),
        "parse errors: {:?}",
        declaration.errors
    );
}

#[test]
fn retired_nan_value_spellings_parse_as_identifiers_for_scoped_resolution() {
    for spelling in ["nan", "nonnumerus", "нечисло"] {
        let result = crate::test_support::parse_program_la(spelling);
        assert!(
            result.success(),
            "retired spelling `{spelling}` parses as an identifier for scoped resolution: {:?}",
            result.errors
        );
        assert!(matches!(first_expr(&result), ExprKind::Ident(_)));
    }
}
