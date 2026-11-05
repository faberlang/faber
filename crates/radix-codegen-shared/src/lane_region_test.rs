//! Focused structural proofs for the borrowed lane-region query.

use crate::lane_region::{grid_reduction_from_expr, select_lane_region, LaneRegionError, LaneRegionKind};
use radix_hir::{HirBlock, HirExpression, HirExpressionKind, HirId, HirIteraMode, HirReductionOp, HirStatement, HirStatementKind};
use radix_lexer::{Span, Symbol};
use radix_types::DefId;

fn expression(id: u32, kind: HirExpressionKind, span: Span) -> HirExpression {
    HirExpression { id: HirId(id), kind, ty: None, span }
}
fn iteration(id: u32, mode: HirIteraMode, binder: Option<(DefId, Symbol)>, span: Span) -> HirExpression {
    expression(id, HirExpressionKind::Itera {
        mode, coordinates: Vec::new(), filum: binder, binding: DefId(90), binding_name: Symbol(90),
        iter: Box::new(expression(91, HirExpressionKind::Vacua, span)),
        body: HirBlock::simple(Vec::new(), None, span), mutable: false,
    }, span)
}
fn reduction(id: u32, op: HirReductionOp, group: bool, span: Span) -> HirExpression {
    expression(id, HirExpressionKind::Reduction {
        op, source: Box::new(expression(92, HirExpressionKind::Vacua, span)), coordinates: Vec::new(),
        group: group.then(|| Box::new(expression(93, HirExpressionKind::Vacua, span))),
        filum: Some((DefId(7), Symbol(8))), binding: None, body: None, identity: None, mutable: false,
    }, span)
}
fn statement(id: u32, kind: HirStatementKind, span: Span) -> HirStatement { HirStatement { id: HirId(id), kind, span } }
fn block(statements: Vec<HirStatement>, tail: Option<HirExpression>) -> HirBlock {
    HirBlock::simple(statements, tail.map(Box::new), Span::new(0, 50))
}

#[test]
fn selects_only_top_level_lane_regions() {
    let loop_expr = iteration(1, HirIteraMode::Ex, Some((DefId(4), Symbol(5))), Span::new(1, 2));
    let input = block(vec![statement(2, HirStatementKind::Expr(loop_expr.clone()), loop_expr.span)], None);
    let result = select_lane_region(&input);
    let selected = result.expect("valid selection").expect("region");
    assert_eq!(selected.expression.id, HirId(1));
    assert_eq!(selected.lane_binding, (DefId(4), Symbol(5)));
    assert_eq!(selected.kind, LaneRegionKind::Iteration);
    for candidate in [
        iteration(3, HirIteraMode::Ex, None, Span::new(3, 4)),
        iteration(4, HirIteraMode::De, Some((DefId(4), Symbol(5))), Span::new(4, 5)),
    ] {
        assert!(select_lane_region(&block(vec![statement(8, HirStatementKind::Expr(candidate), Span::new(1, 2))], None)).expect("scan").is_none());
    }
}

#[test]
fn reduction_selection_preserves_outer_identity() {
    let inner = reduction(10, HirReductionOp::Product, false, Span::new(2, 3));
    let wrapped = expression(11, HirExpressionKind::Conversio {
        source: Box::new(inner), target: radix_hir::HirConversioTarget::Type(radix_types::TypeId(0)),
        params: Vec::new(), recovery: None, route: None, implicit: Some(radix_hir::HirStoreSite { kind: radix_hir::HirStoreKind::Assignment, slot: None, inferred_from: None, inferred_text: None }),
    }, Span::new(1, 4));
    assert_eq!(grid_reduction_from_expr(&wrapped).map(|expr| expr.id), Some(HirId(10)));
    let input = block(vec![statement(12, HirStatementKind::Expr(wrapped), Span::new(1, 4))], None);
    let result = select_lane_region(&input).expect("scan").expect("region");
    assert_eq!(result.expression.id, HirId(11));
    assert_eq!(result.kind, LaneRegionKind::Reduction);
}

#[test]
fn grouped_selection_preserves_context_rules() {
    let expr = reduction(20, HirReductionOp::Sum, true, Span::new(1, 2));
    assert!(select_lane_region(&block(vec![statement(21, HirStatementKind::Expr(expr), Span::new(1, 2))], None)).expect("scan").is_some());
    let ungrouped = reduction(22, HirReductionOp::Product, true, Span::new(1, 2));
    assert!(select_lane_region(&block(vec![statement(23, HirStatementKind::Expr(ungrouped), Span::new(1, 2))], None)).expect("scan").is_none());
}

#[test]
fn second_region_precedes_post_loop_refusal() {
    let first = iteration(30, HirIteraMode::Ex, Some((DefId(1), Symbol(1))), Span::new(1, 2));
    let second = iteration(31, HirIteraMode::Ex, Some((DefId(2), Symbol(2))), Span::new(9, 12));
    let input = block(vec![
        statement(32, HirStatementKind::Expr(first), Span::new(1, 2)),
        statement(33, HirStatementKind::Tacet, Span::new(3, 4)),
        statement(34, HirStatementKind::Expr(second), Span::new(9, 12)),
    ], None);
    let result = select_lane_region(&input);
    assert_eq!(result, Err(LaneRegionError::SecondRegion { first_span: Span::new(1, 2), second_span: Span::new(9, 12) }));
}

#[test]
fn post_loop_rules_are_unchanged() {
    let iteration = iteration(40, HirIteraMode::Ex, Some((DefId(1), Symbol(1))), Span::new(1, 2));
    let input = block(vec![statement(41, HirStatementKind::Expr(iteration.clone()), iteration.span), statement(42, HirStatementKind::Rumpe, Span::new(5, 6))], None);
    let error = select_lane_region(&input);
    assert_eq!(error, Err(LaneRegionError::PostLoopStatement { region_span: iteration.span, statement_span: Span::new(5, 6) }));
    let reduction = reduction(43, HirReductionOp::Sum, false, Span::new(1, 2));
    assert!(select_lane_region(&block(vec![statement(44, HirStatementKind::Expr(reduction), Span::new(1, 2)), statement(45, HirStatementKind::Rumpe, Span::new(5, 6))], None)).expect("scan").is_some());
}

#[test]
fn selection_uses_ids_not_spans() {
    let outer = iteration(50, HirIteraMode::Ex, Some((DefId(5), Symbol(5))), Span::new(1, 2));
    let sibling = iteration(51, HirIteraMode::Ex, Some((DefId(6), Symbol(6))), Span::new(1, 2));
    let input = block(vec![statement(52, HirStatementKind::Expr(outer), Span::new(1, 2))], Some(sibling));
    let result = select_lane_region(&input);
    assert_eq!(result, Err(LaneRegionError::SecondRegion { first_span: Span::new(1, 2), second_span: Span::new(1, 2) }));
}
