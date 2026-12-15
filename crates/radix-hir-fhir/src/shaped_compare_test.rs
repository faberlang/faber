//! `HirExpressionKind::ShapedCompare` round-trip and validation on the FHIR wire (schema 119).

use crate::artifact::SCHEMA_VERSION;
use crate::test_support::text_stub_artifact as stub_artifact;
use crate::{decode_sexp as decode, encode_sexp as encode};
use radix_hir::{HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral};
use radix_lexer::Span;
use radix_types::shaped_compare::{
    ShapedCompare, ShapedCompareOp, ShapedCompareOperands, ShapedCompareType, ShapedFamily,
};
use radix_types::{IndexExpr, Primitive, TypeTable};

#[test]
fn shaped_compare_round_trips_through_fhir_for_all_ops_families_and_broadcasts() {
    const { assert!(SCHEMA_VERSION >= 119) };
    let mut types = TypeTable::new();
    let f64_ty = types.primitive(Primitive::Float);
    let bool_ty = types.primitive(Primitive::Bool);
    let shape_id = types.intern_index(IndexExpr::Literal(4));

    for op in [
        ShapedCompareOp::Below,
        ShapedCompareOp::BelowEq,
        ShapedCompareOp::Above,
        ShapedCompareOp::AboveEq,
    ] {
        for family in [
            ShapedFamily::Tensor,
            ShapedFamily::Vector,
            ShapedFamily::Matrix,
        ] {
            for mode in 0..3 {
                let left = Box::new(HirExpression {
                    id: HirId(10),
                    kind: HirExpressionKind::Literal(HirLiteral::Float(1.0)),
                    ty: Some(f64_ty),
                    span: Span::default(),
                });
                let right = Box::new(HirExpression {
                    id: HirId(11),
                    kind: HirExpressionKind::Literal(HirLiteral::Float(2.0)),
                    ty: Some(f64_ty),
                    span: Span::default(),
                });
                let operands = match mode {
                    0 => ShapedCompareOperands::Shapes { left, right },
                    1 => ShapedCompareOperands::ShapeScalar { left, right },
                    _ => ShapedCompareOperands::ScalarShape { left, right },
                };
                let compare = ShapedCompare {
                    op,
                    ty: ShapedCompareType {
                        family,
                        element: f64_ty,
                        shape: shape_id,
                    },
                    operands,
                };
                let mut artifact = stub_artifact();
                artifact.types = types.snapshot();
                artifact.hir.entry = Some(HirBlock::simple(
                    Vec::new(),
                    Some(Box::new(HirExpression {
                        id: HirId(12),
                        kind: HirExpressionKind::ShapedCompare(compare.clone()),
                        ty: Some(bool_ty),
                        span: Span::default(),
                    })),
                    Span::default(),
                ));
                let encoded = encode(&artifact).expect("encode FHIR");
                let decoded = decode(&encoded).expect("decode FHIR");
                let tail = decoded
                    .hir
                    .entry
                    .as_ref()
                    .and_then(|block| block.expr.as_deref())
                    .expect("entry tail");
                assert_eq!(tail.ty, Some(bool_ty));
                assert_eq!(tail.kind, HirExpressionKind::ShapedCompare(compare));
            }
        }
    }
}
