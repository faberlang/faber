//! Focused lockstep-reduction coverage for the borrow-region contract.
//!
//! Typecheck refuses authored lockstep heads, so the fixture plants hand-made HIR. Two
//! facts are pinned: the CFG builder counts each joined source among the enclosing-flow
//! reads of a reduction with a term body, and the region engine accepts the planted
//! module whose term body reads the second binder.

use super::borrow_region;
use super::borrow_region_cfg::{build_cfg, value_children};
use crate::access_facts::AccessFactTable;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirLocal, HirLocalSize,
    HirModule, HirReductionLockstep, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{DefId, Primitive, TypeTable};

const XS: DefId = DefId(201);
const YS: DefId = DefId(202);
const FIRST: DefId = DefId(203);
const SECOND: DefId = DefId(204);

fn int_literal(value: u64, ty: radix_types::TypeId, id: HirId) -> HirExpression {
    HirExpression {
        id,
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(ty),
        span: Span::default(),
    }
}

fn path(def: DefId, id: HirId) -> HirExpression {
    HirExpression {
        id,
        kind: HirExpressionKind::Path(def),
        ty: None,
        span: Span::default(),
    }
}

/// `reduce via sum from xs with ys let a with b { return a * b }` as planted HIR.
fn lockstep_module(integer: radix_types::TypeId) -> HirModule {
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(9),
            kind: HirStatementKind::Expr(path(SECOND, HirId(10))),
            span: Span::default(),
        }],
        None,
        Span::default(),
    );
    let reduction = HirExpression {
        id: HirId(11),
        kind: HirExpressionKind::Reduction {
            op: radix_hir::HirReductionOp::Sum,
            source: Box::new(path(XS, HirId(12))),
            lockstep: vec![HirReductionLockstep {
                source: path(YS, HirId(13)),
                binding: (SECOND, Symbol(5)),
                raw_binding: None,
            }],
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: false,
            binding: Some((FIRST, Symbol(4))),
            filter: None,
            body: Some(body),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        ty: Some(integer),
        span: Span::default(),
    };
    let local = |def: DefId, name: Symbol, value: u64, id: HirId| HirStatement {
        id,
        kind: HirStatementKind::Local(HirLocal {
            def_id: def,
            name,
            ty: Some(integer),
            init: Some(int_literal(value, integer, HirId(id.0 + 50))),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: Span::default(),
    };
    HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![
                local(XS, Symbol(1), 1, HirId(2)),
                local(YS, Symbol(2), 2, HirId(3)),
                HirStatement {
                    id: HirId(14),
                    kind: HirStatementKind::Expr(reduction.clone()),
                    span: Span::default(),
                },
            ],
            None,
            Span::default(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

#[test]
fn lockstep_joined_source_is_an_enclosing_flow_read_and_the_body_binder_is_accepted() {
    let types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let module = lockstep_module(integer);
    let HirStatementKind::Expr(_) = &module.entry.as_ref().unwrap().statements[2].kind else {
        unreachable!()
    };
    // A body-less reduction exposes its operands as enclosing-flow reads through
    // `value_children`; the joined source belongs beside the single source there.
    let bodyless = HirExpression {
        id: HirId(21),
        kind: HirExpressionKind::Reduction {
            op: radix_hir::HirReductionOp::Sum,
            source: Box::new(path(XS, HirId(22))),
            lockstep: vec![HirReductionLockstep {
                source: path(YS, HirId(23)),
                binding: (SECOND, Symbol(5)),
                raw_binding: None,
            }],
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: false,
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        ty: Some(integer),
        span: Span::default(),
    };
    let HirExpressionKind::Reduction {
        source, lockstep, ..
    } = &bodyless.kind
    else {
        unreachable!()
    };
    let children = value_children(&bodyless.kind);
    assert_eq!(
        children,
        vec![&**source, &lockstep[0].source],
        "the joined source counts as an enclosing-flow read beside the single source"
    );

    // The region engine accepts the planted module: the term body reading the second
    // binder is a body-scoped local, not an unlocated or unassigned read.
    build_cfg(&module).expect("the lockstep reduction builds a CFG");
    let interner = Interner::new();
    let facts = AccessFactTable::default();
    let result = borrow_region::analyze_with_interner(&module, &types, &facts, &interner);
    assert!(
        result.is_ok(),
        "the lockstep reduction with a second-binder body is region-accepted: {result:?}"
    );
}
