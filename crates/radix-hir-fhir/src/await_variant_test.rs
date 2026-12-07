//! `HirExpressionKind::Await` and `ReturnAwait` on the FHIR wire (schema 75).
//!
//! The two await IR variants are distinct: return-await produces the awaited
//! payload, await discards it. Both are legal HIR shapes and must survive the
//! text unit codec as themselves rather than collapsing into one another.

use crate::test_support::text_stub_artifact as stub_artifact;
use crate::{decode_sexp as decode, encode_sexp as encode};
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

fn await_artifact() -> crate::artifact::HirArtifact {
    let mut artifact = stub_artifact();
    let ty = radix_types::TypeId(0);
    let awaiter = |id: u32, kind: HirExpressionKind| HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::default(),
    };
    let awaited_local = radix_hir::HirLocal {
        def_id: radix_types::DefId(5),
        name: radix_lexer::Symbol(0),
        ty: Some(ty),
        init: Some(awaiter(3, HirExpressionKind::ReturnAwait(inner()))),
        mutable: false,
        is_await: true,
        runtime_provided: false,
        await_store: Some(radix_hir::HirStoreSite {
            kind: radix_hir::HirStoreKind::AwaitBinding,
            slot: Some(radix_lexer::Symbol(0)),
            inferred_from: None,
            inferred_text: None,
        }),
        size: radix_hir::HirLocalSize::None,
    };
    let discard = radix_hir::HirStatement {
        id: HirId(4),
        kind: radix_hir::HirStatementKind::Expr(awaiter(5, HirExpressionKind::Await(inner()))),
        span: Span::default(),
    };
    let bind = radix_hir::HirStatement {
        id: HirId(6),
        kind: radix_hir::HirStatementKind::Local(awaited_local),
        span: Span::default(),
    };
    let body = HirBlock {
        discipline: Default::default(),
        statements: vec![bind, discard],
        expr: Some(Box::new(awaiter(
            7,
            HirExpressionKind::ReturnAwait(inner()),
        ))),
        span: Span::default(),
        breakable: None,
        end: None,
    };
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("stub artifact item must be a function");
    };
    function.body = Some(body);
    artifact
}

#[test]
fn await_forms_and_an_awaited_store_validate_and_round_trip() {
    let artifact = await_artifact();
    let decoded = decode(&encode(&artifact).expect("encode")).expect("decode");
    let HirItemKind::Function(function) = &decoded.hir.items[0].kind else {
        panic!("stub artifact item must be a function");
    };
    let body = function.body.as_ref().expect("function body");

    let radix_hir::HirStatementKind::Local(local) = &body.statements[0].kind else {
        panic!("awaited local");
    };
    assert!(local.is_await);
    let site = local.await_store.as_ref().expect("await store site");
    assert_eq!(site.kind, radix_hir::HirStoreKind::AwaitBinding);
    assert_eq!(site.slot, Some(radix_lexer::Symbol(0)));
    assert!(matches!(
        local.init.as_ref().expect("await initializer").kind,
        HirExpressionKind::ReturnAwait(_)
    ));

    let radix_hir::HirStatementKind::Expr(discard) = &body.statements[1].kind else {
        panic!("await-discard expression statement");
    };
    assert!(matches!(discard.kind, HirExpressionKind::Await(_)));

    let tail = body.expr.as_ref().expect("tail expression");
    assert!(matches!(tail.kind, HirExpressionKind::ReturnAwait(_)));
}
