//! Companion unit tests for literal classification, peer hints, and bitwise operand shaping.

use super::{
    is_numeric_literal, literal_joins_shape, numeric_literal_family, static_float_literal_value,
};
use crate::passes::typecheck::ops::{IntFamily, NumericShape};
use crate::passes::typecheck::test_support::{assert_accepts_la, assert_rejects_with_id_la};
use crate::{NumericWidth, Primitive};
use radix_hir::{HirExpression, HirExpressionKind, HirId, HirLiteral, HirUnOp};
use radix_lexer::{Span, Symbol};

fn expr(kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind,
        ty: None,
        span: Span::new(0, 0),
    }
}

fn neg(inner: HirExpression) -> HirExpression {
    expr(HirExpressionKind::Unary(HirUnOp::Neg, Box::new(inner)))
}

#[test]
fn numeric_literal_classifiers_recognize_plain_and_negated_literals() {
    let int_lit = expr(HirExpressionKind::Literal(HirLiteral::Int(7)));
    let neg_int = neg(expr(HirExpressionKind::Literal(HirLiteral::Int(7))));
    let float_lit = expr(HirExpressionKind::Literal(HirLiteral::Float(2.5)));
    let neg_float_text = neg(expr(HirExpressionKind::Literal(HirLiteral::FloatText {
        value: 1.25,
        text: Symbol(1),
        atom: None,
    })));
    let bool_lit = expr(HirExpressionKind::Literal(HirLiteral::Bool(true)));

    assert!(is_numeric_literal(&int_lit));
    assert!(is_numeric_literal(&neg_int));
    assert!(is_numeric_literal(&float_lit));
    assert!(is_numeric_literal(&neg_float_text));
    assert!(!is_numeric_literal(&bool_lit));

    assert_eq!(numeric_literal_family(&int_lit), Some(Primitive::Int));
    assert_eq!(numeric_literal_family(&neg_int), Some(Primitive::Int));
    assert_eq!(numeric_literal_family(&float_lit), Some(Primitive::Float));
    assert_eq!(
        numeric_literal_family(&neg_float_text),
        Some(Primitive::Float)
    );
    assert_eq!(numeric_literal_family(&bool_lit), None);

    assert_eq!(static_float_literal_value(&float_lit), Some(2.5));
    assert_eq!(static_float_literal_value(&neg_float_text), Some(-1.25));
    assert_eq!(static_float_literal_value(&int_lit), None);
}

#[test]
fn decimal_shape_accepts_float_text_literals_but_not_binary_float_literals() {
    let d64 = NumericShape {
        prim: Primitive::Int,
        width: Some(NumericWidth::D64),
        family: IntFamily::Plain,
    };
    let text_frac = expr(HirExpressionKind::Literal(HirLiteral::FloatText {
        value: 0.5,
        text: Symbol(2),
        atom: None,
    }));
    let neg_text_frac = neg(expr(HirExpressionKind::Literal(HirLiteral::FloatText {
        value: 0.5,
        text: Symbol(2),
        atom: None,
    })));
    let binary_float = expr(HirExpressionKind::Literal(HirLiteral::Float(0.5)));

    assert!(literal_joins_shape(&text_frac, Primitive::Float, d64));
    assert!(literal_joins_shape(&neg_text_frac, Primitive::Float, d64));
    assert!(!literal_joins_shape(&binary_float, Primitive::Float, d64));
}

#[test]
fn bitwise_operand_shaping_checks_same_width_and_shift_counts() {
    assert_accepts_la("functio mask(u32 a) → u32 { redde a ∧ 255 }");
    assert_accepts_la("functio sh(u32 a) → u32 { redde a ⇐ 4 }");
    assert_rejects_with_id_la(
        "functio bad(u32 a, f32 b) → u32 { redde a ∧ b }",
        radix_diagnostics::DiagnosticId::SemanticIntegerOperandsRequired011,
    );
}
