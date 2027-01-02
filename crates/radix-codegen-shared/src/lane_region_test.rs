//! Focused structural proofs for the borrowed lane-region query.

use crate::lane_region::{
    LaneRegionError, LaneRegionKind, grid_reduction_from_expr, select_lane_region,
};
use radix_hir::{
    HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirForMode, HirId, HirLocal,
    HirReductionOp, HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_types::DefId;

fn expression(id: u32, kind: HirExpressionKind, span: Span) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: None,
        span,
    }
}

fn iteration(id: u32, mode: HirForMode, lane_domain: Option<u32>, span: Span) -> HirExpression {
    expression(
        id,
        HirExpressionKind::For {
            mode,
            coordinates: Vec::new(),
            filum: lane_domain.map(|domain| radix_hir::HirFilum {
                mode: radix_hir::HirFilumMode::Lane,
                domain,
            }),
            binding: DefId(90),
            binding_name: Symbol(90),
            binding_ty: None,
            iter: Box::new(expression(91, HirExpressionKind::Empty, span)),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(Vec::new(), None, span),
            mutable: false,
        },
        span,
    )
}

fn reduction(id: u32, op: HirReductionOp, group: bool, span: Span) -> HirExpression {
    expression(
        id,
        HirExpressionKind::Reduction {
            op,
            source: Box::new(expression(92, HirExpressionKind::Empty, span)),
            lockstep: Vec::new(),
            coordinates: Vec::new(),
            walk_coordinates: Vec::new(),
            group: group.then(|| Box::new(expression(93, HirExpressionKind::Empty, span))),
            filum: Some(radix_hir::HirFilumDirective::Lane),
            binding: None,
            filter: None,
            body: None,
            identity: None,
            mutable: false,
            prelude: Vec::new(),
            raw_binding: None,
        },
        span,
    )
}

fn statement(id: u32, kind: HirStatementKind, span: Span) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind,
        span,
    }
}

fn local(def_id: DefId, init: HirExpression) -> HirLocal {
    HirLocal {
        def_id,
        name: Symbol(def_id.0),
        ty: None,
        init: Some(init),
        mutable: false,
        is_await: false,
        runtime_provided: false,
        await_store: None,
        size: radix_hir::HirLocalSize::None,
    }
}

fn block(statements: Vec<HirStatement>, tail: Option<HirExpression>) -> HirBlock {
    HirBlock::simple(statements, tail.map(Box::new), Span::new(0, 50))
}

#[test]
fn selects_only_top_level_lane_regions() {
    let loop_expr = iteration(1, HirForMode::From, Some(4), Span::new(1, 2));
    let input = block(
        vec![statement(
            2,
            HirStatementKind::Expr(loop_expr.clone()),
            loop_expr.span,
        )],
        None,
    );
    let result = select_lane_region(&input);
    let selected = result.expect("valid selection").expect("region");
    assert_eq!(selected.expression.id, HirId(1));
    assert!(selected.filum_authored);
    assert_eq!(selected.kind, LaneRegionKind::Iteration);
    for candidate in [
        iteration(3, HirForMode::From, None, Span::new(3, 4)),
        iteration(4, HirForMode::Ref, Some(4), Span::new(4, 5)),
    ] {
        assert!(
            select_lane_region(&block(
                vec![statement(
                    8,
                    HirStatementKind::Expr(candidate),
                    Span::new(1, 2)
                )],
                None
            ))
            .expect("scan")
            .is_none()
        );
    }
}

#[test]
fn reduction_selection_preserves_outer_identity() {
    let inner = reduction(10, HirReductionOp::Product, false, Span::new(2, 3));
    let wrapped = expression(
        11,
        HirExpressionKind::Conversion {
            source: Box::new(expression(
                12,
                HirExpressionKind::Binary(
                    HirBinOp::Coalesce,
                    Box::new(inner),
                    Box::new(expression(13, HirExpressionKind::Empty, Span::new(2, 3))),
                ),
                Span::new(2, 3),
            )),
            target: radix_hir::HirConversionTarget::Type(radix_types::TypeId(0)),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: Some(radix_hir::HirStoreSite {
                kind: radix_hir::HirStoreKind::Assignment,
                slot: None,
                inferred_from: None,
                inferred_text: None,
            }),
        },
        Span::new(1, 4),
    );
    assert_eq!(
        grid_reduction_from_expr(&wrapped).map(|expr| expr.id),
        Some(HirId(10))
    );
    let input = block(
        vec![statement(
            12,
            HirStatementKind::Expr(wrapped),
            Span::new(1, 4),
        )],
        None,
    );
    let result = select_lane_region(&input).expect("scan").expect("region");
    assert_eq!(result.expression.id, HirId(11));
    assert_eq!(result.kind, LaneRegionKind::Reduction);
}

#[test]
fn an_explicit_annotation_to_the_reduction_type_is_selected() {
    let span = Span::new(1, 5);
    let mut inner = reduction(14, HirReductionOp::ArgMax, false, span);
    inner.ty = Some(radix_types::TypeId(0));
    let mut wrapped = expression(
        15,
        HirExpressionKind::Conversion {
            source: Box::new(inner),
            target: radix_hir::HirConversionTarget::Type(radix_types::TypeId(0)),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        span,
    );
    wrapped.ty = Some(radix_types::TypeId(0));
    let input = block(
        vec![statement(16, HirStatementKind::Expr(wrapped), span)],
        None,
    );
    let selected = select_lane_region(&input)
        .expect("scan")
        .expect("annotated reduction region");
    assert_eq!(selected.expression.id, HirId(15));
    assert_eq!(selected.kind, LaneRegionKind::Reduction);
}

#[test]
fn an_explicit_conversion_to_another_type_is_not_a_grid_region() {
    let span = Span::new(1, 5);
    let mut inner = reduction(17, HirReductionOp::ArgMax, false, span);
    inner.ty = Some(radix_types::TypeId(0));
    let mut wrapped = expression(
        18,
        HirExpressionKind::Conversion {
            source: Box::new(inner),
            target: radix_hir::HirConversionTarget::Type(radix_types::TypeId(1)),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        span,
    );
    wrapped.ty = Some(radix_types::TypeId(1));
    let input = block(
        vec![statement(19, HirStatementKind::Expr(wrapped), span)],
        None,
    );
    assert!(
        select_lane_region(&input).expect("scan").is_none(),
        "a real conversion is not only an annotation"
    );
}

#[test]
fn assignment_rhs_reduction_is_selected_by_its_own_identity() {
    let span = Span::new(1, 5);
    let rhs = reduction(20, HirReductionOp::Product, false, span);
    let assign = expression(
        21,
        HirExpressionKind::Assign(
            Box::new(expression(22, HirExpressionKind::Path(DefId(3)), span)),
            Box::new(rhs),
        ),
        span,
    );
    let input = block(
        vec![statement(23, HirStatementKind::Expr(assign), span)],
        None,
    );
    let selected = select_lane_region(&input)
        .expect("scan")
        .expect("assignment RHS region");
    assert_eq!(selected.expression.id, HirId(20));
    assert_eq!(selected.kind, LaneRegionKind::Reduction);
}

#[test]
fn coalesce_reduction_keeps_outer_expression_and_inner_binder() {
    let span = Span::new(1, 5);
    let reduce = reduction(30, HirReductionOp::Product, false, span);
    let coalesce = expression(
        31,
        HirExpressionKind::Binary(
            HirBinOp::Coalesce,
            Box::new(reduce),
            Box::new(expression(32, HirExpressionKind::Empty, span)),
        ),
        span,
    );
    assert_eq!(
        grid_reduction_from_expr(&coalesce).map(|expr| expr.id),
        Some(HirId(30))
    );
    let input = block(
        vec![statement(33, HirStatementKind::Expr(coalesce), span)],
        None,
    );
    let selected = select_lane_region(&input)
        .expect("scan")
        .expect("coalesced region");
    assert_eq!(selected.expression.id, HirId(31));
    assert!(selected.filum_authored);
    assert_eq!(selected.kind, LaneRegionKind::Reduction);
}

#[test]
fn grouped_sum_count_max_and_min_are_selected_in_local_and_return_positions() {
    for op in [
        HirReductionOp::Sum,
        HirReductionOp::Count,
        HirReductionOp::Max,
        HirReductionOp::Min,
    ] {
        let span = Span::new(1, 3);
        let init = reduction(40, op, true, span);
        let local_block = block(
            vec![statement(
                41,
                HirStatementKind::Local(local(DefId(42), init)),
                span,
            )],
            None,
        );
        let selected = select_lane_region(&local_block)
            .expect("local scan")
            .expect("local region");
        assert_eq!(selected.expression.id, HirId(40));
        assert_eq!(selected.kind, LaneRegionKind::Reduction);

        let returned = reduction(43, op, true, span);
        let return_block = block(
            vec![statement(
                44,
                HirStatementKind::Return(Some(returned)),
                span,
            )],
            None,
        );
        let selected = select_lane_region(&return_block)
            .expect("return scan")
            .expect("return region");
        assert_eq!(selected.expression.id, HirId(43));
        assert_eq!(selected.kind, LaneRegionKind::Reduction);
    }

    // Without a `thread lane` binder the region has no lane name.
    let mut unbound = reduction(50, HirReductionOp::Max, true, Span::new(1, 3));
    if let HirExpressionKind::Reduction { filum, .. } = &mut unbound.kind {
        *filum = None;
    }
    let unbound_block = block(
        vec![statement(
            51,
            HirStatementKind::Return(Some(unbound)),
            Span::new(1, 3),
        )],
        None,
    );
    let selected = select_lane_region(&unbound_block)
        .expect("unbound scan")
        .expect("an unbound grouped reduction is a region");
    assert_eq!(selected.expression.id, HirId(50));
    assert!(!selected.filum_authored);

    let non_sum = reduction(45, HirReductionOp::Product, true, Span::new(1, 3));
    assert!(
        select_lane_region(&block(
            vec![statement(
                46,
                HirStatementKind::Local(local(DefId(47), non_sum)),
                Span::new(1, 3)
            )],
            None,
        ))
        .expect("non-sum local scan")
        .is_none()
    );
    let non_count = reduction(48, HirReductionOp::Product, true, Span::new(1, 3));
    assert!(
        select_lane_region(&block(
            vec![statement(
                49,
                HirStatementKind::Return(Some(non_count)),
                Span::new(1, 3)
            )],
            None,
        ))
        .expect("non-count return scan")
        .is_none()
    );

    for op in [HirReductionOp::ArgMax, HirReductionOp::ArgMin] {
        let span = Span::new(1, 3);
        let bound = reduction(52, op, true, span);
        let bound_block = block(
            vec![statement(53, HirStatementKind::Return(Some(bound)), span)],
            None,
        );
        let selected = select_lane_region(&bound_block)
            .expect("bound grouped arg scan")
            .expect("bound grouped arg region");
        assert_eq!(selected.expression.id, HirId(52));
        assert_eq!(selected.kind, LaneRegionKind::Reduction);
        assert!(selected.filum_authored);

        let mut unbound_arg = reduction(54, op, true, span);
        if let HirExpressionKind::Reduction { filum, .. } = &mut unbound_arg.kind {
            *filum = None;
        }
        let unbound_block = block(
            vec![statement(
                55,
                HirStatementKind::Return(Some(unbound_arg)),
                span,
            )],
            None,
        );
        let selected = select_lane_region(&unbound_block)
            .expect("unbound grouped arg scan")
            .expect("unbound grouped arg region");
        assert_eq!(selected.expression.id, HirId(54));
        assert_eq!(selected.kind, LaneRegionKind::Reduction);
        assert!(!selected.filum_authored);
    }
}

#[test]
fn an_ungrouped_reduction_is_selected_in_the_return_position() {
    let span = Span::new(1, 3);
    for op in [
        HirReductionOp::Sum,
        HirReductionOp::Product,
        HirReductionOp::Max,
        HirReductionOp::Min,
    ] {
        let returned = reduction(60, op, false, span);
        let input = block(
            vec![statement(
                61,
                HirStatementKind::Return(Some(returned)),
                span,
            )],
            None,
        );
        let selected = select_lane_region(&input)
            .expect("return scan")
            .expect("an ungrouped returned reduction is a region");
        assert_eq!(selected.expression.id, HirId(60));
        assert_eq!(selected.kind, LaneRegionKind::Reduction);
        assert!(selected.filum_authored);
    }

    // Only a `thread lane` reduction is a grid: a sequential one stays an ordinary fold.
    let mut sequential = reduction(62, HirReductionOp::Max, false, span);
    if let HirExpressionKind::Reduction { filum, .. } = &mut sequential.kind {
        *filum = None;
    }
    assert!(
        select_lane_region(&block(
            vec![statement(
                63,
                HirStatementKind::Return(Some(sequential)),
                span
            )],
            None,
        ))
        .expect("sequential scan")
        .is_none()
    );
}

#[test]
fn returned_local_alias_remains_exempt_after_its_grouped_region() {
    let span = Span::new(1, 3);
    let initializer = reduction(50, HirReductionOp::Sum, true, span);
    let returned_alias = expression(52, HirExpressionKind::Path(DefId(51)), Span::new(4, 5));
    let input = block(
        vec![
            statement(
                53,
                HirStatementKind::Local(local(DefId(51), initializer)),
                span,
            ),
            statement(
                54,
                HirStatementKind::Return(Some(returned_alias)),
                Span::new(4, 5),
            ),
        ],
        None,
    );
    let selected = select_lane_region(&input)
        .expect("scan")
        .expect("grouped region");
    assert_eq!(selected.expression.id, HirId(50));
    assert_eq!(selected.kind, LaneRegionKind::Reduction);
}

#[test]
fn nested_block_and_closure_candidates_are_not_selected() {
    let span = Span::new(1, 4);
    let nested_block = expression(
        60,
        HirExpressionKind::Block(HirBlock::simple(
            vec![statement(
                61,
                HirStatementKind::Expr(iteration(62, HirForMode::From, Some(1), span)),
                span,
            )],
            None,
            span,
        )),
        span,
    );
    let closure = expression(
        63,
        HirExpressionKind::Closure(
            Vec::new(),
            None,
            None,
            Box::new(iteration(64, HirForMode::From, Some(2), span)),
        ),
        span,
    );
    for candidate in [nested_block, closure] {
        assert!(
            select_lane_region(&block(
                vec![statement(65, HirStatementKind::Expr(candidate), span)],
                None,
            ))
            .expect("top-level-only scan")
            .is_none()
        );
    }
}

#[test]
fn second_region_precedes_post_loop_refusal() {
    let first = iteration(30, HirForMode::From, Some(1), Span::new(1, 2));
    let second = iteration(31, HirForMode::From, Some(1), Span::new(9, 12));
    let input = block(
        vec![
            statement(32, HirStatementKind::Expr(first), Span::new(1, 2)),
            statement(33, HirStatementKind::Pass, Span::new(3, 4)),
            statement(34, HirStatementKind::Expr(second), Span::new(9, 12)),
        ],
        None,
    );
    let result = select_lane_region(&input);
    assert_eq!(
        result,
        Err(LaneRegionError::SecondRegion {
            first_span: Span::new(1, 2),
            second_span: Span::new(9, 12),
        })
    );
}

#[test]
fn loop_followed_by_grid_reduction_requires_two_regions() {
    let first_span = Span::new(1, 5);
    let second_span = Span::new(10, 15);
    let first = iteration(70, HirForMode::From, Some(1), first_span);
    let second = reduction(71, HirReductionOp::Sum, false, second_span);
    let input = block(
        vec![
            statement(72, HirStatementKind::Expr(first), first_span),
            statement(73, HirStatementKind::Expr(second), second_span),
        ],
        None,
    );
    assert_eq!(
        select_lane_region(&input),
        Err(LaneRegionError::SecondRegion {
            first_span,
            second_span,
        })
    );
}

#[test]
fn two_lane_grids_are_refused_with_or_without_a_cross_grid_read() {
    let first_span = Span::new(1, 5);
    let second_span = Span::new(10, 15);
    let intermediate = DefId(100);
    for reads_intermediate in [true, false] {
        let mut first = iteration(80, HirForMode::From, Some(1), first_span);
        let HirExpressionKind::For { body, .. } = &mut first.kind else {
            unreachable!()
        };
        body.statements.push(statement(
            81,
            HirStatementKind::Expr(expression(
                82,
                HirExpressionKind::Assign(
                    Box::new(expression(
                        83,
                        HirExpressionKind::Path(intermediate),
                        first_span,
                    )),
                    Box::new(expression(84, HirExpressionKind::Empty, first_span)),
                ),
                first_span,
            )),
            first_span,
        ));
        let mut second = iteration(85, HirForMode::From, Some(1), second_span);
        let HirExpressionKind::For { iter, .. } = &mut second.kind else {
            unreachable!()
        };
        *iter = Box::new(expression(
            86,
            HirExpressionKind::Path(if reads_intermediate {
                intermediate
            } else {
                DefId(101)
            }),
            second_span,
        ));
        let input = block(
            vec![
                statement(87, HirStatementKind::Expr(first), first_span),
                statement(88, HirStatementKind::Expr(second), second_span),
            ],
            None,
        );
        assert_eq!(
            select_lane_region(&input),
            Err(LaneRegionError::SecondRegion {
                first_span,
                second_span
            })
        );
    }
}

#[test]
fn post_loop_rules_are_unchanged() {
    let loop_expr = iteration(40, HirForMode::From, Some(1), Span::new(1, 2));
    let input = block(
        vec![
            statement(
                41,
                HirStatementKind::Expr(loop_expr.clone()),
                loop_expr.span,
            ),
            statement(42, HirStatementKind::Break(None), Span::new(5, 6)),
        ],
        None,
    );
    assert_eq!(
        select_lane_region(&input),
        Err(LaneRegionError::PostLoopStatement {
            region_span: loop_expr.span,
            statement_span: Span::new(5, 6),
        })
    );
    let reduce = reduction(43, HirReductionOp::Sum, false, Span::new(1, 2));
    assert!(
        select_lane_region(&block(
            vec![
                statement(44, HirStatementKind::Expr(reduce), Span::new(1, 2)),
                statement(45, HirStatementKind::Break(None), Span::new(5, 6)),
            ],
            None
        ))
        .expect("scan")
        .is_some()
    );
    let loop_expr = iteration(46, HirForMode::From, Some(1), Span::new(1, 2));
    for exempt in [HirStatementKind::Pass, HirStatementKind::Return(None)] {
        assert!(
            select_lane_region(&block(
                vec![
                    statement(
                        47,
                        HirStatementKind::Expr(loop_expr.clone()),
                        loop_expr.span
                    ),
                    statement(48, exempt, Span::new(5, 6)),
                ],
                None
            ))
            .expect("exempt tail statement")
            .is_some()
        );
    }
}

#[test]
fn selection_uses_ids_not_spans() {
    let outer = iteration(50, HirForMode::From, Some(1), Span::new(1, 2));
    let sibling = iteration(51, HirForMode::From, Some(1), Span::new(1, 2));
    let input = block(
        vec![statement(
            52,
            HirStatementKind::Expr(outer),
            Span::new(1, 2),
        )],
        Some(sibling),
    );
    assert_eq!(
        select_lane_region(&input),
        Err(LaneRegionError::SecondRegion {
            first_span: Span::new(1, 2),
            second_span: Span::new(1, 2),
        })
    );
}
