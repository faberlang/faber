//! FHIR wire round-trip and validation tests for `CarriedReduce`, `ReduceNext`, and `ReduceStop` (schema 91).

use crate::artifact::SCHEMA_VERSION;
use crate::test_support::text_stub_artifact as stub_artifact;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirForMode, HirId, HirItemKind, HirLiteral,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_types::TypeId;

fn carried_reduce_artifact(state_ty: Option<TypeId>) -> crate::artifact::HirArtifact {
    let mut artifact = stub_artifact();
    let carry = (DefId(100), Symbol(0));
    let item_def = DefId(101);
    let init = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
        ty: Some(TypeId(0)),
        span: Span::default(),
    };
    let next_val = HirExpression {
        id: HirId(5),
        kind: HirExpressionKind::Path(carry.0),
        ty: Some(TypeId(0)),
        span: Span::default(),
    };
    let loop_body = HirBlock::simple(
        vec![
            HirStatement {
                id: HirId(6),
                kind: HirStatementKind::ReduceStop,
                span: Span::default(),
            },
            HirStatement {
                id: HirId(7),
                kind: HirStatementKind::ReduceNext(next_val),
                span: Span::default(),
            },
        ],
        None,
        Span::default(),
    );
    let nest = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: Vec::new(),
            filum: None,
            binding: item_def,
            binding_name: Symbol(0),
            binding_ty: Some(TypeId(0)),
            iter: Box::new(HirExpression {
                id: HirId(4),
                kind: HirExpressionKind::Array(Vec::new()),
                ty: Some(TypeId(0)),
                span: Span::default(),
            }),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: loop_body,
            mutable: false,
        },
        ty: Some(TypeId(0)),
        span: Span::default(),
    };
    let body = HirBlock::simple(
        Vec::new(),
        Some(Box::new(HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::CarriedReduce {
                init: Box::new(init),
                carry,
                state_ty,
                levels: 1,
                nest: Box::new(nest),
            },
            ty: Some(TypeId(0)),
            span: Span::default(),
        })),
        Span::default(),
    );
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("stub artifact item must be a function");
    };
    function.body = Some(body);
    artifact
}

#[test]
fn carried_reduction_round_trips_through_fhir() {
    let mut artifact = carried_reduce_artifact(None);
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("stub artifact item must be a function");
    };
    let tail = function
        .body
        .as_mut()
        .and_then(|body| body.expr.as_mut())
        .expect("tail expression");
    let (init, carry, walk) = match &tail.kind {
        HirExpressionKind::CarriedReduce {
            init, carry, nest, ..
        } => (init.clone(), *carry, nest.clone()),
        other => panic!("expected CarriedReduce, got {other:?}"),
    };
    tail.kind = HirExpressionKind::CarriedReduction { init, carry, walk };

    let decoded =
        crate::decode_sexp(&crate::encode_sexp(&artifact).expect("encode")).expect("decode");
    let HirItemKind::Function(function) = &decoded.hir.items[0].kind else {
        panic!("stub artifact item must be a function");
    };
    let tail = function
        .body
        .as_ref()
        .and_then(|body| body.expr.as_ref())
        .expect("tail expression");
    assert!(matches!(
        tail.kind,
        HirExpressionKind::CarriedReduction { .. }
    ));
}

#[test]
fn carried_reduce_schema_version_is_bumped() {
    const { assert!(SCHEMA_VERSION >= 91) };
}

#[test]
fn carried_reduce_round_trips_through_fhir() {
    let artifact = carried_reduce_artifact(Some(TypeId(0)));
    let decoded =
        crate::decode_sexp(&crate::encode_sexp(&artifact).expect("encode")).expect("decode");
    let HirItemKind::Function(function) = &decoded.hir.items[0].kind else {
        panic!("stub artifact item must be a function");
    };
    let tail = function
        .body
        .as_ref()
        .and_then(|body| body.expr.as_ref())
        .expect("tail expression");
    let HirExpressionKind::CarriedReduce {
        carry,
        state_ty,
        levels,
        nest,
        ..
    } = &tail.kind
    else {
        panic!("expected CarriedReduce, got {:?}", tail.kind);
    };
    assert_eq!(*carry, (DefId(100), Symbol(0)));
    assert_eq!(*state_ty, Some(TypeId(0)));
    assert_eq!(*levels, 1);
    let HirExpressionKind::For { body, .. } = &nest.kind else {
        panic!("expected Itera nest, got {:?}", nest.kind);
    };
    assert!(matches!(
        body.statements[0].kind,
        HirStatementKind::ReduceStop
    ));
    assert!(matches!(
        body.statements[1].kind,
        HirStatementKind::ReduceNext(_)
    ));
}

#[test]
fn carried_reduce_with_dangling_state_type_fails_closed() {
    let artifact = carried_reduce_artifact(Some(TypeId(9_999)));
    let err = crate::validate::validate_referential_integrity(
        &artifact,
        artifact.types.type_count(),
        artifact.interner.len(),
    )
    .expect_err("a dangling carried-reduce state_ty must fail closed");
    assert!(
        matches!(
            err,
            crate::error::HirArtifactError::DanglingIndex {
                kind: "TypeId",
                index: 9_999,
                arena_size: _,
            }
        ),
        "unexpected error: {err:?}"
    );
}
