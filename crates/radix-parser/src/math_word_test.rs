//! Prefix math words: `sin x` (la `sin x`), the closed trigonometric family of
//! `radix_lexer::MATH_PREFIX_KEYS`, and its exponent, logarithm and absolute
//! value members (`exp x`, la `exp x`).
//!
//! A word is a prefix only in a unary operand slot, followed on the same line
//! by a token that can only start an operand (separated by whitespace unless
//! that token is `(`). Everywhere else it is an ordinary identifier:
//! `sin - x` is a subtraction and a word followed by a keyword is a name.
//! Horizontal spacing before `(` never changes meaning: `sin(x)`, `sin (x)`
//! and `sin x` are the same prefix (#5707).

use super::ParseResult;
use crate::parse;
use crate::test_support::parse_program_la;
use radix_lexer::{KeywordPack, TokenKind, lex_with_locale_pack};
use radix_syntax::{BinOp, ExprKind, Literal, StmtKind, UnOp};

/// Canonical keys of the exponential, logarithm and absolute value; the en
/// surface equals the key.
const EN_NUMERIC_WORDS: &[(&str, &str)] = &[("exp", "exp"), ("ln", "ln"), ("abs", "abs")];

/// English rows for the numeric math words these fixtures write; every other
/// intrinsic has no row and reads as its canonical key.
struct EnNumericMathPack;

impl KeywordPack for EnNumericMathPack {
    fn pack_id(&self) -> &'static str {
        "en"
    }

    fn keyword_token_kind(&self, _text: &str) -> Option<TokenKind> {
        None
    }

    fn intrinsic_spelling(&self, latin_key: &str) -> Option<&str> {
        EN_NUMERIC_WORDS
            .iter()
            .find(|(_, latin)| *latin == latin_key)
            .map(|(surface, _)| *surface)
    }

    fn keyword_suggestion(&self, _text: &str) -> Option<String> {
        None
    }
}

fn parse_en(source: &str) -> ParseResult {
    parse(lex_with_locale_pack(source, &EnNumericMathPack))
}

fn parse_source(source: &str) -> ParseResult {
    parse_program_la(source)
}

fn first_expr(result: &ParseResult) -> &ExprKind {
    let statement = &result.program.as_ref().expect("program").statements[0];
    let StmtKind::Expr(statement) = &statement.kind else {
        panic!("expected expression statement: {:?}", statement.kind);
    };
    &statement.expr.kind
}

#[test]
fn every_family_word_is_a_prefix() {
    for key in radix_lexer::MATH_PREFIX_KEYS {
        let result = parse_source(&format!("{key} x"));
        assert!(result.errors.is_empty(), "{key}: {:?}", result.errors);
        assert!(
            matches!(first_expr(&result), ExprKind::Unary(unary)
                if unary.op == UnOp::MathWord(key)
                    && matches!(unary.operand.kind, ExprKind::Ident(_))),
            "{key} x must be a prefix: {:?}",
            first_expr(&result)
        );
    }
}

#[test]
fn renamed_math_prefix_keys_are_the_standard_names() {
    for key in ["exp", "ln", "abs"] {
        assert!(
            radix_lexer::MATH_PREFIX_KEYS.contains(&key),
            "{key} must be a math prefix key"
        );
    }
    for retired in [
        "radix_cubica",
        "exponentia",
        "logarithmus",
        "logarithmus_decimalis",
        "absolutum",
    ] {
        assert!(
            !radix_lexer::MATH_PREFIX_KEYS.contains(&retired),
            "retired identity {retired} must not be a math prefix key"
        );
    }
}

#[test]
fn math_word_binds_like_unary_minus() {
    let result = parse_source("sin x * y");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    let ExprKind::Binary(binary) = first_expr(&result) else {
        panic!("expected a binary expression: {:?}", first_expr(&result));
    };
    assert_eq!(binary.op, BinOp::Mul);
    assert!(
        matches!(&binary.lhs.kind, ExprKind::Unary(unary) if unary.op == UnOp::MathWord("sin")),
        "left operand must be `sin x`: {:?}",
        binary.lhs.kind
    );
}

#[test]
fn math_word_takes_number_paren_radical_and_nested_word_operands() {
    for source in ["sin 2", "sin 0.5", "sin (x + y)", "tan √ y", "sin cos x"] {
        let result = parse_source(source);
        assert!(result.errors.is_empty(), "{source}: {:?}", result.errors);
        assert!(
            matches!(first_expr(&result), ExprKind::Unary(unary)
                if matches!(unary.op, UnOp::MathWord(_))),
            "{source} must be a prefix: {:?}",
            first_expr(&result)
        );
    }
}

#[test]
fn horizontal_spacing_before_parenthesis_is_insignificant() {
    for source in ["sin(x + y)", "sin (x + y)", "sin   (x + y)", "sin\t(x + y)"] {
        let result = parse_source(source);
        assert!(result.errors.is_empty(), "{source}: {:?}", result.errors);
        let ExprKind::Unary(unary) = first_expr(&result) else {
            panic!("{source} must be a prefix: {:?}", first_expr(&result));
        };
        assert_eq!(unary.op, UnOp::MathWord("sin"), "{source}");
        assert!(
            matches!(&unary.operand.kind, ExprKind::Paren(inner)
                if matches!(&inner.kind, ExprKind::Binary(binary) if binary.op == BinOp::Add)),
            "{source}: {:?}",
            unary.operand.kind
        );
    }
    for source in ["sin(-x)", "sin(x)", "sin(0.0)"] {
        let result = parse_source(source);
        assert!(result.errors.is_empty(), "{source}: {:?}", result.errors);
        assert!(
            matches!(first_expr(&result), ExprKind::Unary(unary) if unary.op == UnOp::MathWord("sin")),
            "{source} must be a prefix: {:?}",
            first_expr(&result)
        );
    }
}

#[test]
fn a_parenthesis_on_the_next_line_is_not_an_operand() {
    // An end-of-line `exp` binding never swallows a parenthesized expression below it.
    let result = parse_source("incipit {\n    sit _ a ← exp\n    (1)\n}");
    let block_has_prefix = format!("{:?}", result.program).contains("MathWord");
    assert!(!block_has_prefix, "{:?}", result.program);
}

#[test]
fn a_possible_binary_operator_keeps_the_word_a_name() {
    for source in ["sin - x", "sin-x"] {
        let result = parse_source(source);
        assert!(result.errors.is_empty(), "{source}: {:?}", result.errors);
        let ExprKind::Binary(binary) = first_expr(&result) else {
            panic!(
                "expected a subtraction for {source}: {:?}",
                first_expr(&result)
            );
        };
        assert_eq!(binary.op, BinOp::Sub, "{source}");
        assert!(matches!(binary.lhs.kind, ExprKind::Ident(_)), "{source}");
    }
}

#[test]
fn tight_minus_after_math_word_is_rejected() {
    for (source, expected_word) in [
        ("sin -x", "sin"),
        ("cos -1", "cos"),
        ("exp -(x + 1)", "exp"),
        ("tan -π", "tan"),
        ("ln -√ x", "ln"),
        ("sigmoid -x", "sigmoid"),
        ("rsqrt -x", "rsqrt"),
    ] {
        let result = parse_source(source);
        assert_eq!(
            result.errors.len(),
            1,
            "{source}: expected one E1831 diagnostic, got {:?}",
            result.errors
        );
        let err = &result.errors[0];
        assert_eq!(
            err.diagnostic_id,
            Some(radix_diagnostics::DiagnosticId::MathWordTightMinus),
            "{source}: {err:?}"
        );
        assert!(
            err.args
                .iter()
                .any(|arg| arg.name == "word" && arg.value == expected_word),
            "{source}: expected word={expected_word}, got {:?}",
            err.args
        );
    }

    // All 17 prefix math words reject `<word> -x`.
    for word in radix_lexer::MATH_PREFIX_KEYS {
        let source = format!("{word} -x");
        let result = parse_source(&source);
        assert!(
            result.errors.iter().any(|err| {
                err.diagnostic_id == Some(radix_diagnostics::DiagnosticId::MathWordTightMinus)
            }),
            "{source}: expected MathWordTightMinus, got {:?}",
            result.errors
        );
    }

    // A newline between the word and `-x` is not a tight-minus collision.
    let multiline = parse_source("incipit {\n    sit _ a ← sin\n    -x\n}");
    assert!(
        multiline.errors.is_empty(),
        "newline-separated `-x` should not trigger MathWordTightMinus: {:?}",
        multiline.errors
    );
}

#[test]
fn a_bare_word_is_a_name() {
    let result = parse_source("sin");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    assert!(matches!(first_expr(&result), ExprKind::Ident(_)));
}

#[test]
fn a_following_keyword_keeps_the_word_a_name() {
    // `sin` names a list here; `sit` is the loop binder keyword, not an operand.
    let result = parse_source("incipit { itera ex sin sit x { nota x } }");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
}

#[test]
fn a_word_does_not_reach_across_a_line_break() {
    let result = parse_source("incipit {\n    sit _ a ← sin\n    nota 1\n}");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
}

#[test]
fn english_numeric_words_are_prefix_words() {
    for (surface, key) in EN_NUMERIC_WORDS {
        let result = parse_en(&format!("{surface} x"));
        assert!(result.errors.is_empty(), "{surface}: {:?}", result.errors);
        assert!(
            matches!(first_expr(&result), ExprKind::Unary(unary)
                if unary.op == UnOp::MathWord(key)
                    && matches!(unary.operand.kind, ExprKind::Ident(_))),
            "{surface} x must be a prefix carrying {key}: {:?}",
            first_expr(&result)
        );
    }
}

#[test]
fn english_numeric_word_takes_a_parenthesized_operand() {
    let result = parse_en("ln (a / b)");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    let ExprKind::Unary(unary) = first_expr(&result) else {
        panic!("expected a prefix: {:?}", first_expr(&result));
    };
    assert_eq!(unary.op, UnOp::MathWord("ln"));
    assert!(
        matches!(&unary.operand.kind, ExprKind::Paren(inner)
            if matches!(&inner.kind, ExprKind::Binary(binary) if binary.op == BinOp::Div)),
        "the parenthesized operand keeps its division: {:?}",
        unary.operand.kind
    );
}

#[test]
fn literal_operand_is_kept() {
    let result = parse_source("cos 1");
    let ExprKind::Unary(unary) = first_expr(&result) else {
        panic!("expected a prefix: {:?}", first_expr(&result));
    };
    assert_eq!(unary.op, UnOp::MathWord("cos"));
    assert!(matches!(
        unary.operand.kind,
        ExprKind::Literal(Literal::Int(1))
    ));
}
