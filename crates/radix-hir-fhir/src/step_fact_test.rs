//! Decode-boundary re-derivation of range step facts.

use crate::test_support::text_stub_artifact as stub_artifact;
use crate::{decode_sexp as decode, encode_sexp as encode};
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirItemKind, HirLiteral, HirRangeKind,
    HirRangeStepFact, HirUnOp,
};
use radix_lexer::Span;

fn step_artifact(
    step: Option<HirExpression>,
    fact: HirRangeStepFact,
) -> crate::artifact::HirArtifact {
    let mut artifact = stub_artifact();
    let range = HirExpression {
        id: HirId(77),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(HirExpression {
                id: HirId(78),
                kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
                ty: None,
                span: Span::default(),
            }),
            end: Box::new(HirExpression {
                id: HirId(79),
                kind: HirExpressionKind::Literal(HirLiteral::Int(4)),
                ty: None,
                span: Span::default(),
            }),
            step: step.map(Box::new),
            step_fact: fact,
            implied_start: false,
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
}

fn literal(value: u64) -> HirExpression {
    HirExpression {
        id: HirId(80),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: None,
        span: Span::default(),
    }
}

/// A non-literal step: a block wrapping a positive literal, so no boundary
/// rule can fold it without an evaluator.
fn folded_step() -> HirExpression {
    HirExpression {
        id: HirId(81),
        kind: HirExpressionKind::Block(HirBlock::simple(
            Vec::new(),
            Some(Box::new(literal(2))),
            Span::default(),
        )),
        ty: None,
        span: Span::default(),
    }
}

/// The decoded fact after the wire boundary re-derives it.
fn decoded_fact(artifact: &crate::artifact::HirArtifact) -> HirRangeStepFact {
    let bytes = encode(artifact).expect("encode text");
    let artifact = decode(&bytes).expect("decode text");
    let HirItemKind::Function(function) = &artifact.hir.items[0].kind else {
        panic!("stub artifact item must be a function");
    };
    let range = function.body.as_ref().unwrap().expr.as_ref().unwrap();
    let HirExpressionKind::Range { step_fact, .. } = &range.kind else {
        panic!("expected interval");
    };
    *step_fact
}

#[test]
fn unprovable_wire_claims_decode_as_unknown() {
    // A lying `known-positive` beside a step the boundary cannot fold must
    // not skip the consumer's runtime `RangeStep` guard.
    for claim in [
        HirRangeStepFact::KnownPositive,
        HirRangeStepFact::KnownNonpositive,
    ] {
        let artifact = step_artifact(Some(folded_step()), claim);
        assert_eq!(decoded_fact(&artifact), HirRangeStepFact::Unknown);
    }
    // `absent` beside a written step is equally unprovable.
    let artifact = step_artifact(Some(folded_step()), HirRangeStepFact::Absent);
    assert_eq!(decoded_fact(&artifact), HirRangeStepFact::Unknown);
}

#[test]
fn literal_step_facts_are_re_derived_from_the_step() {
    assert_eq!(
        decoded_fact(&step_artifact(
            Some(literal(3)),
            HirRangeStepFact::KnownPositive
        )),
        HirRangeStepFact::KnownPositive
    );
    // A lying positive claim over a nonpositive literal is corrected.
    assert_eq!(
        decoded_fact(&step_artifact(
            Some(literal(0)),
            HirRangeStepFact::KnownPositive
        )),
        HirRangeStepFact::KnownNonpositive
    );
    let negated = HirExpression {
        id: HirId(82),
        kind: HirExpressionKind::Unary(HirUnOp::Neg, Box::new(literal(2))),
        ty: None,
        span: Span::default(),
    };
    assert_eq!(
        decoded_fact(&step_artifact(Some(negated), HirRangeStepFact::Unknown)),
        HirRangeStepFact::KnownNonpositive
    );
}

#[test]
fn a_range_without_a_step_decodes_absent() {
    for claim in [HirRangeStepFact::Absent, HirRangeStepFact::KnownPositive] {
        let artifact = step_artifact(None, claim);
        assert_eq!(decoded_fact(&artifact), HirRangeStepFact::Absent);
    }
}
