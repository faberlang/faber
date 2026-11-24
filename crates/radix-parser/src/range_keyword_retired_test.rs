//! Range words and the retired `before` / `until` operators.
//!
//! The English pack spells the two range operators `exclusive` / `inclusive`;
//! `before` / `until` are retired. A retired word in range-operator position
//! records `PARSE001 range_keyword_retired` with args `keyword` (as written)
//! and `replacement` (the pack surface of `ante` / `usque`), and the bound
//! still parses as the range it meant so recovery continues. Everywhere else
//! the words stay ordinary identifiers.
//!
//! Tests assert code (the error kind), issue and args only, never prose.

use crate::test_support::{has_arg, parse_program_la};
use crate::{ParseErrorKind, ParseResult, parse};
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{ExprKind, RangeKind, StmtKind};

const ISSUE: &str = "range_keyword_retired";

/// An English-shaped reader surface: the range words share their spelling
/// with the scan-total modes, and the retired words are declared too.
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
            "for" => Some("ab"),
            "exclusive" => Some("ante"),
            "inclusive" => Some("usque"),
            "before" => Some("before"),
            "until" => Some("until"),
            "via" => Some("via"),
            "sum" => Some("summa"),
            "total" => Some("scan_total"),
            "from" => Some("ex"),
            "at" => Some("apud"),
            "thread" => Some("filum"),
            _ => None,
        }
    }

    fn keyword_spelling(&self, latin_key: &str) -> Option<&str> {
        match latin_key {
            "ante" => Some("exclusive"),
            "usque" => Some("inclusive"),
            "before" => Some("before"),
            "until" => Some("until"),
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
    let ExprKind::Intervallum(range) = &decl.init.as_ref().expect("initializer").kind else {
        panic!("expected an interval");
    };
    range.kind
}

/// The single retirement error, asserted for `keyword` and `replacement`.
fn assert_retired(result: &ParseResult, keyword: &str, replacement: &str) {
    let found: Vec<_> = result
        .errors
        .iter()
        .filter(|err| has_arg(err, "issue", ISSUE))
        .collect();
    assert_eq!(
        found.len(),
        1,
        "expected one {ISSUE} error, got {:?}",
        result.errors
    );
    assert_eq!(result.errors.len(), 1, "no cascade: {:?}", result.errors);
    let err = found[0];
    assert_eq!(err.kind, ParseErrorKind::Expected);
    assert!(has_arg(err, "keyword", keyword), "keyword: {:?}", err.args);
    assert!(
        has_arg(err, "replacement", replacement),
        "replacement: {:?}",
        err.args
    );
}

#[test]
fn exclusive_and_inclusive_are_range_words() {
    let result = parse_with("let _ value ← 0 exclusive 3");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    assert!(matches!(interval_kind(&result), RangeKind::Exclusive));

    let result = parse_with("let _ value ← 0 inclusive 3");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    assert!(matches!(interval_kind(&result), RangeKind::Inclusive));
}

#[test]
fn before_and_until_are_retired_range_words() {
    let result = parse_with("let _ value ← 0 before 3");
    assert_retired(&result, "before", "exclusive");
    assert!(matches!(interval_kind(&result), RangeKind::Exclusive));

    let result = parse_with("let _ value ← 0 until 3");
    assert_retired(&result, "until", "inclusive");
    assert!(matches!(interval_kind(&result), RangeKind::Inclusive));
}

#[test]
fn the_scan_total_accepts_the_shared_range_spelling() {
    let result = parse_with(
        "let _ value ← scan via sum total exclusive from xs at [i] thread lane let value { value }",
    );
    assert!(result.errors.is_empty(), "{:?}", result.errors);

    let result = parse_with(
        "let _ value ← scan via sum total inclusive from xs at [i] thread lane let value { value }",
    );
    assert!(result.errors.is_empty(), "{:?}", result.errors);
}

#[test]
fn the_retired_words_stay_ordinary_identifiers() {
    let result = parse_with("let f32 before ← 3\nlet f32 until ← before + 1");
    assert!(
        result
            .errors
            .iter()
            .all(|err| !has_arg(err, "issue", ISSUE)),
        "{:?}",
        result.errors
    );
}

#[test]
fn glyph_ranges_are_unaffected() {
    let result = parse_program_la("sit _ value ← 0 ‥ 3");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    assert!(matches!(interval_kind(&result), RangeKind::Exclusive));

    let result = parse_program_la("sit _ value ← 0 … 3");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    assert!(matches!(interval_kind(&result), RangeKind::Inclusive));
}
