//! FHIR validation for implied range-start presentation witnesses.

use crate::decode::{decode, encode};
use crate::error::HirArtifactError;
use crate::test_support::stub_artifact;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirItemKind, HirLiteral, HirRangeKind,
};
use radix_lexer::Span;

fn range_artifact(
    start: HirLiteral,
    implied_start: bool,
    witnesses: &[HirId],
) -> crate::artifact::HirArtifact {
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
            implied_start,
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

    artifact
}

fn range_start(
    start: HirLiteral,
    implied_start: bool,
    witnesses: &[HirId],
) -> Result<(), HirArtifactError> {
    let artifact = range_artifact(start, implied_start, witnesses);
    let bytes = encode(&artifact).expect("encode artifact");
    decode(&bytes).map(|_| ())
}

#[test]
fn implied_range_witness_requires_an_interval_with_literal_zero_start() {
    let error = range_start(HirLiteral::Int(1), true, &[HirId(77)])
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
    range_start(HirLiteral::Int(0), true, &[HirId(77)]).expect("zero start is valid");
    // Explicit intervals do not require a zero lower bound.
    range_start(HirLiteral::Int(1), false, &[]).expect("explicit nonzero start is valid");
    // An authored zero start (`0 ‥ n`) is not an implied origin.
    range_start(HirLiteral::Int(0), false, &[])
        .expect("authored zero start without witness is valid");
    assert!(matches!(
        range_start(HirLiteral::Bool(false), true, &[HirId(77)]),
        Err(HirArtifactError::InvalidPresentation {
            issue: "implied_range_start_not_zero",
            anchor: 77
        })
    ));
    assert!(matches!(
        range_start(HirLiteral::Int(0), true, &[HirId(78)]),
        Err(HirArtifactError::InvalidPresentation {
            issue: "implied_range_start_not_range",
            anchor: 78
        })
    ));
    assert!(matches!(
        range_start(HirLiteral::Int(0), true, &[HirId(77), HirId(77)]),
        Err(HirArtifactError::InvalidPresentation {
            issue: "duplicate_implied_range_start",
            anchor: 77
        })
    ));
    // A witnessed interval must carry the semantic implied-zero origin, and a
    // semantically implied interval must carry its witness.
    assert!(matches!(
        range_start(HirLiteral::Int(0), false, &[HirId(77)]),
        Err(HirArtifactError::InvalidPresentation {
            issue: "implied_range_start_not_implied",
            anchor: 77
        })
    ));
    assert!(matches!(
        range_start(HirLiteral::Int(0), true, &[]),
        Err(HirArtifactError::InvalidPresentation {
            issue: "implied_range_start_unwitnessed",
            anchor: 77
        })
    ));
}

#[test]
fn semantic_implied_start_requires_zero_even_without_presentation_witness() {
    let mut artifact = range_artifact(HirLiteral::Int(1), false, &[]);
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("expected function");
    };
    let range = function.body.as_mut().unwrap().expr.as_mut().unwrap();
    let HirExpressionKind::Intervallum { implied_start, .. } = &mut range.kind else {
        panic!("expected interval");
    };
    *implied_start = true;
    let bytes = encode(&artifact).expect("encode malformed semantic range");
    assert!(matches!(
        decode(&bytes),
        Err(HirArtifactError::InvalidPresentation {
            issue: "implied_range_start_not_zero",
            anchor: 77
        })
    ));
}

#[test]
fn implied_and_explicit_ranges_survive_both_wire_formats() {
    for implied in [true, false] {
        let witnesses = if implied { &[HirId(77)][..] } else { &[] };
        let mut artifact = range_artifact(HirLiteral::Int(0), implied, witnesses);
        let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
            panic!("expected function");
        };
        let range = function.body.as_mut().unwrap().expr.as_mut().unwrap();
        let HirExpressionKind::Intervallum { step, kind, .. } = &mut range.kind else {
            panic!("expected interval");
        };
        if implied {
            *kind = HirRangeKind::Inclusive;
            *step = Some(Box::new(HirExpression {
                id: HirId(80),
                kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
                ty: None,
                span: Span::default(),
            }));
        }
        let postcard =
            decode(&encode(&artifact).expect("encode postcard")).expect("decode postcard");
        let msgpack = crate::msgpack::decode_msgpack(
            &crate::msgpack::encode_msgpack(&artifact).expect("encode msgpack"),
        )
        .expect("decode msgpack");
        for decoded in [&postcard, &msgpack] {
            assert_eq!(decoded.presentation.implied_range_starts, witnesses);
            let HirItemKind::Function(function) = &decoded.hir.items[0].kind else {
                panic!("expected function");
            };
            let range = function.body.as_ref().unwrap().expr.as_ref().unwrap();
            assert_eq!(range.id, HirId(77));
            let HirExpressionKind::Intervallum {
                start,
                end,
                step,
                kind,
                implied_start,
                ..
            } = &range.kind
            else {
                panic!("expected interval");
            };
            assert_eq!(*implied_start, implied);
            assert!(matches!(
                start.kind,
                HirExpressionKind::Literal(HirLiteral::Int(0))
            ));
            assert!(matches!(
                end.kind,
                HirExpressionKind::Literal(HirLiteral::Int(4))
            ));
            if implied {
                assert!(matches!(kind, HirRangeKind::Inclusive));
                assert!(matches!(
                    step.as_deref().map(|value| &value.kind),
                    Some(HirExpressionKind::Literal(HirLiteral::Int(2)))
                ));
            } else {
                assert!(matches!(kind, HirRangeKind::Exclusive));
                assert!(step.is_none());
            }
        }
    }
}

#[test]
fn msgpack_rejects_invalid_implied_start_but_accepts_explicit_start() {
    let explicit = range_artifact(HirLiteral::Int(1), false, &[]);
    let bytes = crate::msgpack::encode_msgpack(&explicit).expect("encode explicit range");
    crate::msgpack::decode_msgpack(&bytes).expect("nonzero explicit start is valid");

    for start in [HirLiteral::Int(1), HirLiteral::Bool(false)] {
        let artifact = range_artifact(start, true, &[HirId(77)]);
        let bytes = crate::msgpack::encode_msgpack(&artifact).expect("encode malformed range");
        assert!(matches!(
            crate::msgpack::decode_msgpack(&bytes),
            Err(crate::msgpack::MsgpackError::Invalid(
                HirArtifactError::InvalidPresentation {
                    issue: "implied_range_start_not_zero",
                    anchor: 77
                }
            ))
        ));
    }
}
