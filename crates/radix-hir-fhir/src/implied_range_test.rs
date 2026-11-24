//! FHIR validation for implied range-start presentation witnesses.

use crate::decode::{decode, encode};
use crate::error::HirArtifactError;
use crate::test_support::stub_artifact;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirItemKind, HirLiteral, HirRangeKind,
};
use radix_lexer::Span;

#[test]
fn implied_range_witness_requires_an_interval_with_literal_zero_start() {
    let mut artifact = stub_artifact();
    let range_id = HirId(77);
    let range = HirExpression {
        id: range_id,
        kind: HirExpressionKind::Intervallum {
            start: Box::new(HirExpression {
                id: HirId(78),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: None,
                span: Span::default(),
            }),
            end: Box::new(HirExpression {
                id: HirId(79),
                kind: HirExpressionKind::Literal(HirLiteral::Int(4)),
                ty: None,
                span: Span::default(),
            }),
            step: None,
            kind: HirRangeKind::Exclusive,
        },
        ty: None,
        span: Span::default(),
    };
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("stub artifact item must be a function");
    };
    function.body = Some(HirBlock::simple(
        Vec::new(),
        Some(Box::new(range)),
        Span::default(),
    ));
    artifact.presentation.implied_range_starts.push(range_id);

    let bytes = encode(&artifact).expect("encode artifact");
    let error = decode(&bytes).expect_err("nonzero implied start must be rejected");
    assert!(matches!(
        error,
        HirArtifactError::InvalidPresentation {
            issue: "implied_range_start_not_zero",
            anchor: 77
        }
    ));
}
