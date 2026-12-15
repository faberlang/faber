use super::*;
use radix_hir::{HirId, HirLiteral};

#[test]
fn sort_key_probe_ignores_nested_collection_bodies() {
    let types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let boolean = types.primitive(Primitive::Bool);
    let span = Span::default();
    let literal = |id, ty| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
        ty: Some(ty),
        span,
    };
    let block = |id, ty| {
        HirBlock::simple(
            vec![HirStatement { id: HirId(id), kind: HirStatementKind::Return(Some(literal(id + 1, ty))), span }],
            None,
            span,
        )
    };
    let reduction = HirExpression {
        id: HirId(10),
        ty: Some(integer),
        span,
        kind: HirExpressionKind::Reduction {
            op: radix_hir::HirReductionOp::Sum,
            source: Box::new(literal(11, integer)),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: None,
            filum: None,
            binding: None,
            filter: None,
            body: Some(block(12, boolean)),
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
    };
    let nested = HirExpression {
        id: HirId(20),
        ty: Some(integer),
        span,
        kind: HirExpressionKind::Sort {
            direction: radix_hir::HirSortDirection::Ascending,
            source_mode: radix_hir::HirSortSource::Keys,
            source: Box::new(reduction.clone()),
            binding: None,
            body: Some(block(21, boolean)),
            mutable: false,
        },
    };
    let scan = HirExpression {
        id: HirId(25),
        ty: Some(integer),
        span,
        kind: HirExpressionKind::Scan {
            op: radix_hir::HirReductionOp::Sum,
            total: radix_hir::HirScanTotal::Inclusive,
            source: Box::new(nested.clone()),
            coordinates: Vec::new(),
            group: None,
            directive: radix_hir::HirFilumDirective::Lane,
            group_domain: None,
            order: radix_hir::HirSortDirection::Ascending,
            binding: (DefId(1), Symbol(1)),
            body: block(26, boolean),
        },
    };
    for expression in [reduction, nested, scan] {
        let outer = HirBlock::simple(
            vec![HirStatement { id: HirId(30), kind: HirStatementKind::Return(Some(expression)), span }],
            None,
            span,
        );
        let mut probe = SortKeyType { ty: None, nested_bodies: Vec::new() };
        probe.visit_block(&outer);
        assert_eq!(probe.ty, Some(integer));
    }

    // A return in the source expression is selector-owned, not callback-owned.
    let source =
        HirExpression { id: HirId(40), ty: Some(integer), span, kind: HirExpressionKind::Block(block(41, boolean)) };
    let nested = HirExpression {
        id: HirId(43),
        ty: Some(integer),
        span,
        kind: HirExpressionKind::Sort {
            direction: radix_hir::HirSortDirection::Ascending,
            source_mode: radix_hir::HirSortSource::Keys,
            source: Box::new(source),
            binding: None,
            body: Some(block(44, integer)),
            mutable: false,
        },
    };
    let outer = HirBlock::simple(
        vec![HirStatement { id: HirId(46), kind: HirStatementKind::Expr(nested), span }],
        None,
        span,
    );
    let mut probe = SortKeyType { ty: None, nested_bodies: Vec::new() };
    probe.visit_block(&outer);
    assert_eq!(probe.ty, Some(boolean));
}

#[test]
fn sort_key_probe_keeps_first_selector_return_type() {
    let types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let boolean = types.primitive(Primitive::Bool);
    let span = Span::default();
    let return_value = |id, ty| HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Return(Some(HirExpression {
            id: HirId(id + 1),
            kind: HirExpressionKind::Literal(if ty == boolean {
                HirLiteral::Bool(true)
            } else {
                HirLiteral::Int(1)
            }),
            ty: Some(ty),
            span,
        })),
        span,
    };
    let body = HirBlock::simple(vec![return_value(1, integer), return_value(3, boolean)], None, span);
    let mut probe = SortKeyType { ty: None, nested_bodies: Vec::new() };
    probe.visit_block(&body);
    assert_eq!(probe.ty, Some(integer));
}

#[test]
fn sort_key_probe_visits_return_value_before_enclosing_return() {
    let types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let boolean = types.primitive(Primitive::Bool);
    let span = Span::default();
    let inner = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
        ty: Some(boolean),
        span,
    };
    let value = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Block(HirBlock::simple(
            vec![HirStatement { id: HirId(3), kind: HirStatementKind::Return(Some(inner)), span }],
            None,
            span,
        )),
        ty: Some(integer),
        span,
    };
    let body = HirBlock::simple(
        vec![HirStatement { id: HirId(4), kind: HirStatementKind::Return(Some(value)), span }],
        None,
        span,
    );
    let mut probe = SortKeyType { ty: None, nested_bodies: Vec::new() };
    probe.visit_block(&body);
    assert_eq!(probe.ty, Some(boolean));
}

#[test]
fn sort_key_probe_keeps_a_tuple_key_type() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let key = types.intern(Type::Tuple(vec![integer, integer]));
    let span = Span::default();
    let literal = |id| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
        ty: Some(integer),
        span,
    };
    let tuple = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Tuple(vec![literal(2), literal(3)], None),
        ty: Some(key),
        span,
    };
    let body = HirBlock::simple(
        vec![HirStatement { id: HirId(4), kind: HirStatementKind::Return(Some(tuple)), span }],
        None,
        span,
    );
    let mut probe = SortKeyType { ty: None, nested_bodies: Vec::new() };
    probe.visit_block(&body);
    assert_eq!(probe.ty, Some(key));
}
