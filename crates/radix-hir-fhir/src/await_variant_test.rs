//! `HirExpressionKind::Await` and `ReturnAwait` on the FHIR wire (schema 75).
//!
//! The two await IR variants are distinct: return-await produces the awaited
//! payload, await discards it. Both are legal HIR shapes and must survive the
//! positional unit codec as themselves rather than collapsing into one another.

use crate::decode::{decode, encode};
use crate::test_support::stub_artifact;
use radix_hir::{HirBlock, HirExpression, HirExpressionKind, HirId, HirItemKind, HirLiteral};
use radix_lexer::Span;

fn inner() -> Box<HirExpression> {
    Box::new(HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Nil),
        ty: None,
        span: Span::default(),
    })
}

fn round_trip_tail(kind: HirExpressionKind) -> HirExpressionKind {
    let mut artifact = stub_artifact();
    let body = HirBlock::simple(
        Vec::new(),
        Some(Box::new(HirExpression {
            id: HirId(1),
            kind,
            ty: None,
            span: Span::default(),
        })),
        Span::default(),
    );
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("stub artifact item must be a function");
    };
    function.body = Some(body);

    let decoded = decode(&encode(&artifact).expect("encode")).expect("decode");
    let HirItemKind::Function(function) = &decoded.hir.items[0].kind else {
        panic!("stub artifact item must be a function");
    };
    let body = function.body.as_ref().expect("function body");
    body.expr.as_ref().expect("tail expression").kind.clone()
}

#[test]
fn await_variant_round_trips_as_await() {
    let kind = round_trip_tail(HirExpressionKind::Await(inner()));
    assert!(matches!(kind, HirExpressionKind::Await(_)), "{kind:?}");
}

#[test]
fn return_await_variant_round_trips_as_return_await() {
    let kind = round_trip_tail(HirExpressionKind::ReturnAwait(inner()));
    assert!(
        matches!(kind, HirExpressionKind::ReturnAwait(_)),
        "{kind:?}"
    );
}

#[test]
fn renamed_await_variants_carry_a_newer_schema_version() {
    assert!(
        crate::artifact::SCHEMA_VERSION >= 75,
        "the await HIR variant rename is part of the serialized unit schema from version 75"
    );
}
