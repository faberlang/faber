//! Two-bound ranges use the `‥` and `…` glyphs only; infix range words are
//! not part of the grammar.
//!
//! `exclusive` / `inclusive` (`ante` / `usque`) remain legal in implied
//! zero-start loop/reduction heads (`for exclusive n`) and `scan ... total`
//! modes. `before` and `until` are ordinary identifiers.

use crate::test_support::parse_program_la;
use crate::{ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{ExprKind, RangeKind, StmtKind};

struct RangeWordsPack;

impl KeywordPack for RangeWordsPack {
    fn pack_id(&self) -> &str {
        "en"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn keyword_latin_key(&self, text: &str) -> Option<&str> {
        match text {
            "let" => Some("sit"),
            "return" => Some("redde"),
            "for" => Some("itera"),
            "range" => Some("ab"),
            "exclusive" => Some("ante"),
            "inclusive" => Some("usque"),
            "via" => Some("via"),
            "scan" => Some("scan"),
            "sum" => Some("summa"),
            "total" => Some("scan_total"),
            "from" => Some("ex"),
            "at" => Some("apud"),
            "thread" => Some("filum"),
            "lane" => Some("lane"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "ante" | "scan_exclusive" => Some("exclusive"),
            "usque" | "scan_inclusive" => Some("inclusive"),
            _ => None,
        }
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_with(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &RangeWordsPack))
}

/// The interval kind bound by the first statement's initializer.
fn interval_kind(result: &ParseResult) -> RangeKind {
    let program = result.program.as_ref().expect("program");
    let StmtKind::Var(decl) = &program.statements[0].kind else {
        panic!("expected a binding");
    };
    let ExprKind::Range(range) = &decl.init.as_ref().expect("initializer").kind else {
        panic!("expected an interval");
    };
    range.kind
}

#[test]
fn infix_word_ranges_are_rejected() {
    for source in [
        "let _ value ← (0 exclusive 3)",
        "let _ value ← (0 inclusive 3)",
        "let _ value ← (0 before 3)",
        "let _ value ← (0 until 3)",
        "for range 0 exclusive 3 let i { }",
        "for range 0 inclusive 3 let i { }",
        "for range 0 before 3 let i { }",
        "for range 0 until 3 let i { }",
    ] {
        let result = parse_with(source);
        assert!(
            !result.errors.is_empty(),
            "expected parse error for `{source}`"
        );
    }

    for source in [
        "sit _ value ← (0 ante 3)",
        "sit _ value ← (0 usque 3)",
        "itera ab 0 ante 3 sit i { }",
        "itera ab 0 usque 3 sit i { }",
    ] {
        let result = parse_program_la(source);
        assert!(
            !result.errors.is_empty(),
            "expected parse error for `{source}`"
        );
    }
}

#[test]
fn implied_zero_loop_heads_and_scan_totals_still_accept_range_words() {
    for source in ["for exclusive 3 let i { }", "for inclusive 3 let i { }"] {
        let result = parse_with(source);
        assert!(result.errors.is_empty(), "{source}: {:?}", result.errors);
    }

    for source in [
        "let _ value ← scan via sum total exclusive from xs at [i] thread lane let value { value }",
        "let _ value ← scan via sum total inclusive from xs at [i] thread lane let value { value }",
    ] {
        let result = parse_with(source);
        assert!(result.errors.is_empty(), "{source}: {:?}", result.errors);
        let program = result.program.as_ref().expect("program");
        let StmtKind::Var(decl) = &program.statements[0].kind else {
            panic!("expected binding for `{source}`");
        };
        assert!(
            matches!(
                decl.init.as_deref().map(|e| &e.kind),
                Some(ExprKind::Scan(_))
            ),
            "expected scan expr for `{source}`"
        );
    }
}

#[test]
fn before_and_until_are_ordinary_identifiers() {
    let result = parse_with("let f32 before ← 3\nlet f32 until ← before + 1");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
}

#[test]
fn glyph_ranges_parse_as_intervals() {
    let result = parse_program_la("sit _ value ← 0 ‥ 3");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    assert!(matches!(interval_kind(&result), RangeKind::Exclusive));

    let result = parse_program_la("sit _ value ← 0 … 3");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    assert!(matches!(interval_kind(&result), RangeKind::Inclusive));
}
