//! Prefix math words: `sin x` (la `sin x`) and the rest of the closed
//! trigonometric family in `radix_lexer::MATH_PREFIX_KEYS`.
//!
//! A word is a prefix only in a unary operand slot, separated by whitespace
//! from a token that can only start an operand. Everywhere else it is an
//! ordinary identifier: `sin(x)` is a call, `sin - x` a subtraction, and a
//! word followed by a keyword is a name.

use super::ParseResult;
use crate::test_support::parse_program_la;
use radix_syntax::{BinOp, ExprKind, Literal, StmtKind, UnOp};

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
fn adjacent_parenthesis_is_an_ordinary_call() {
    let result = parse_source("sin(x)");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    assert!(
        !matches!(first_expr(&result), ExprKind::Unary(_)),
        "sin(x) must stay a call: {:?}",
        first_expr(&result)
    );
}

#[test]
fn a_possible_binary_operator_keeps_the_word_a_name() {
    let result = parse_source("sin - x");
    assert!(result.errors.is_empty(), "{:?}", result.errors);
    let ExprKind::Binary(binary) = first_expr(&result) else {
        panic!("expected a subtraction: {:?}", first_expr(&result));
    };
    assert_eq!(binary.op, BinOp::Sub);
    assert!(matches!(binary.lhs.kind, ExprKind::Ident(_)));

    // `sin -x` reads the same way; the math form is `sin (-x)`.
    let result = parse_source("sin -x");
    assert!(
        matches!(first_expr(&result), ExprKind::Binary(binary) if binary.op == BinOp::Sub),
        "{:?}",
        first_expr(&result)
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
