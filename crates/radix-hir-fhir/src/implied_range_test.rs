//! FHIR validation for implied range-start presentation witnesses.

use crate::decode::{decode, encode};
use crate::error::HirArtifactError;
use crate::test_support::stub_artifact;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirItemKind, HirLiteral, HirRangeKind,
};
use radix_lexer::Span;

fn range_start(start: HirLiteral, witnesses: &[HirId]) -> Result<(), HirArtifactError> {
    let mut artifact = stub_artifact();
    let range = HirExpression {
        id: HirId(77),
        kind: HirExpressionKind::Intervallum {
            start: Box::new(HirExpression {
                id: HirId(78),
                kind: HirExpressionKind::Literal(start),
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
    artifact
        .presentation
        .implied_range_starts
        .extend_from_slice(witnesses);

    let bytes = encode(&artifact).expect("encode artifact");
    decode(&bytes).map(|_| ())
}

#[test]
fn implied_range_witness_requires_an_interval_with_literal_zero_start() {
    let error = range_start(HirLiteral::Int(1), &[HirId(77)])
        .expect_err("nonzero implied start must be rejected");
    assert!(matches!(
        error,
        HirArtifactError::InvalidPresentation {
            issue: "implied_range_start_not_zero",
            anchor: 77
        }
    ));
}

#[test]
fn witness_validation_cases() {
    range_start(HirLiteral::Int(0), &[HirId(77)]).expect("zero start is valid");
    // Explicit intervals do not require a zero lower bound.
    range_start(HirLiteral::Int(1), &[]).expect("explicit nonzero start is valid");
    assert!(matches!(
        range_start(HirLiteral::Bool(false), &[HirId(77)]),
        Err(HirArtifactError::InvalidPresentation {
            issue: "implied_range_start_not_zero",
            anchor: 77
        })
    ));
    assert!(matches!(
        range_start(HirLiteral::Int(0), &[HirId(78)]),
        Err(HirArtifactError::InvalidPresentation {
            issue: "implied_range_start_not_range",
            anchor: 78
        })
    ));
    assert!(matches!(
        range_start(HirLiteral::Int(0), &[HirId(77), HirId(77)]),
        Err(HirArtifactError::InvalidPresentation {
            issue: "duplicate_implied_range_start",
            anchor: 77
        })
    ));
}
