//! Tests for [`ForGuardView`] parity and zero-clone borrowing vs [`materialize_for_guards`].

use std::borrow::Cow;

use radix_hir::visit::{HirVisitor, walk_block, walk_expr, walk_stmt};
use radix_hir::{
    DefId, HirBlock, HirBlockEnd, HirBreakableKind, HirExpression, HirExpressionKind, HirForMode,
    HirId, HirLiteral, HirLoopGuard, HirLoopGuardPolarity, HirRangeKind, HirRangeStepFact,
    HirSourceAnchorId, HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_types::TypeId;

use super::{
    ForGuardView, SYNTHETIC_FILTER_IF_ID, SYNTHETIC_FILTER_STMT_ID, SYNTHETIC_GUARD_BREAK_ID,
    SYNTHETIC_GUARD_IF_ID, SYNTHETIC_GUARD_NOT_ID, SYNTHETIC_GUARD_STMT_ID, materialize_for_guards,
};

fn is_synthetic(id: HirId) -> bool {
    matches!(
        id,
        SYNTHETIC_GUARD_IF_ID
            | SYNTHETIC_GUARD_STMT_ID
            | SYNTHETIC_GUARD_BREAK_ID
            | SYNTHETIC_FILTER_IF_ID
            | SYNTHETIC_FILTER_STMT_ID
            | SYNTHETIC_GUARD_NOT_ID
    )
}

fn int_expr(id: u32, value: u64, span: Span) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: None,
        span,
    }
}

fn bool_expr(id: u32, value: bool, span: Span) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Bool(value)),
        ty: None,
        span,
    }
}

fn expr_stmt(id: u32, expr: HirExpression) -> HirStatement {
    let span = expr.span;
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(expr),
        span,
    }
}

fn collect_non_synthetic_order(visit: impl FnOnce(&mut OrderRecorder)) -> Vec<HirId> {
    let mut recorder = OrderRecorder::default();
    visit(&mut recorder);
    recorder.ids
}

#[derive(Default)]
struct OrderRecorder {
    ids: Vec<HirId>,
}

impl HirVisitor for OrderRecorder {
    fn visit_stmt(&mut self, stmt: &HirStatement) {
        if !is_synthetic(stmt.id) {
            self.ids.push(stmt.id);
        }
        walk_stmt(self, stmt);
    }

    fn visit_expr(&mut self, expr: &HirExpression) {
        if !is_synthetic(expr.id) {
            self.ids.push(expr.id);
        }
        walk_expr(self, expr);
    }
}

fn count_expr_nodes(block: &HirBlock) -> usize {
    struct Counter(usize);
    impl HirVisitor for Counter {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if !is_synthetic(expr.id) {
                self.0 += 1;
            }
            walk_expr(self, expr);
        }
    }
    let mut counter = Counter(0);
    walk_block(&mut counter, block);
    counter.0
}

fn nested_guarded_loop(depth: usize) -> HirExpression {
    let leaf = HirBlock::simple(
        vec![expr_stmt(9000, int_expr(9001, 42, Span::new(10, 12)))],
        None,
        Span::new(10, 12),
    );
    let mut current_body = leaf;
    for level in (0..depth).rev() {
        let base = (level as u32) * 100;
        let span = Span::new(level as u32, level as u32 + 5);
        let range = HirExpression {
            id: HirId(base + 1),
            kind: HirExpressionKind::Range {
                start: Box::new(int_expr(base + 2, 0, span)),
                end: Box::new(int_expr(base + 3, 10, span)),
                step: None,
                step_fact: HirRangeStepFact::Unknown,
                kind: HirRangeKind::Exclusive,
                descending: false,
                implied_start: false,
            },
            ty: None,
            span,
        };
        let polarity = if level % 2 == 0 {
            HirLoopGuardPolarity::While
        } else {
            HirLoopGuardPolarity::Until
        };
        let loop_expr = HirExpression {
            id: HirId(base),
            kind: HirExpressionKind::For {
                mode: HirForMode::Range,
                coordinates: Vec::new(),
                binding: DefId(base + 4),
                binding_name: Symbol(base + 5),
                binding_ty: None,
                mutable: false,
                filum: None,
                iter: Box::new(range),
                guard_prelude_len: 1,
                guard: Some(HirLoopGuard {
                    polarity,
                    cond: Box::new(bool_expr(base + 6, true, span)),
                }),
                filter: Some(Box::new(bool_expr(base + 7, false, span))),
                body: current_body,
            },
            ty: None,
            span,
        };
        current_body = HirBlock::simple(
            vec![
                expr_stmt(base + 8, int_expr(base + 9, level as u64, span)),
                expr_stmt(base + 10, loop_expr),
            ],
            None,
            span,
        );
    }
    let HirStatementKind::Expr(outer) = current_body.statements.pop().expect("outer loop").kind
    else {
        panic!("expected outer for expression");
    };
    outer
}

#[test]
fn unguarded_view_borrows_original_block() {
    let body = HirBlock {
        discipline: Default::default(),
        statements: vec![expr_stmt(1, int_expr(2, 7, Span::new(1, 2)))],
        expr: Some(Box::new(int_expr(3, 9, Span::new(3, 4)))),
        end: Some(HirBlockEnd {
            id: HirSourceAnchorId(1),
            span: Span::new(4, 5),
        }),
        breakable: Some(HirBreakableKind::Do),
        span: Span::new(0, 5),
    };
    let view = ForGuardView::new(&body, 0, None, None, Some(TypeId(1)));
    assert!(!view.has_guards());
    assert!(std::ptr::eq(
        view.as_unguarded_block().expect("unguarded block"),
        &body
    ));
    assert!(matches!(
        view.materialize(),
        Cow::Borrowed(borrowed) if std::ptr::eq(borrowed, &body)
    ));
    assert!(view.guard_break_block().is_none());
}

#[test]
fn view_matches_materialize_order_and_metadata_across_combinations() {
    let span = Span::new(1, 20);
    let body = HirBlock {
        discipline: Default::default(),
        statements: vec![
            expr_stmt(10, int_expr(11, 1, span)),
            expr_stmt(20, int_expr(21, 2, span)),
            expr_stmt(30, int_expr(31, 3, span)),
        ],
        expr: Some(Box::new(int_expr(40, 4, span))),
        end: Some(HirBlockEnd {
            id: HirSourceAnchorId(2),
            span: Span::new(20, 21),
        }),
        breakable: Some(HirBreakableKind::Do),
        span,
    };
    let while_guard = HirLoopGuard {
        polarity: HirLoopGuardPolarity::While,
        cond: Box::new(bool_expr(50, true, Span::new(2, 3))),
    };
    let until_guard = HirLoopGuard {
        polarity: HirLoopGuardPolarity::Until,
        cond: Box::new(bool_expr(51, false, Span::new(4, 5))),
    };
    let filter_expr = bool_expr(60, true, Span::new(6, 7));
    let loop_ty = Some(TypeId(12));

    for prelude_len in [0, 1, 10] {
        for guard in [None, Some(&while_guard), Some(&until_guard)] {
            for filter in [None, Some(&filter_expr)] {
                let view = ForGuardView::new(&body, prelude_len, guard, filter, loop_ty);
                let materialized =
                    materialize_for_guards(&body, prelude_len, guard, filter, loop_ty);

                let view_ids = collect_non_synthetic_order(|r| view.visit_with(r));
                let mat_ids = collect_non_synthetic_order(|r| walk_block(r, &materialized));
                assert_eq!(
                    view_ids, mat_ids,
                    "prelude_len={prelude_len}, guard={guard:?}, filter={filter:?}"
                );
                assert_eq!(view.has_guards(), guard.is_some() || filter.is_some());
                assert_eq!(view.body.span, body.span);
                assert_eq!(view.body.end, body.end);
                assert_eq!(view.body.breakable, body.breakable);
                assert_eq!(view.loop_ty, loop_ty);
                assert!(std::ptr::eq(view.body, &body));
            }
        }
    }
}

#[test]
fn nested_guarded_loops_avoid_quadratic_subtree_cloning() {
    fn count_materialized_copies(expr: &HirExpression) -> usize {
        let HirExpressionKind::For {
            guard_prelude_len,
            guard,
            filter,
            body,
            ..
        } = &expr.kind
        else {
            return 0;
        };
        let materialized = materialize_for_guards(
            body,
            *guard_prelude_len,
            guard.as_ref(),
            filter.as_deref(),
            expr.ty,
        );
        let copied_here = match &materialized {
            Cow::Borrowed(_) => 0,
            Cow::Owned(owned) => count_expr_nodes(owned),
        };
        let mut total = copied_here;
        struct NestedFor<'a>(&'a mut usize);
        impl HirVisitor for NestedFor<'_> {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if matches!(expr.kind, HirExpressionKind::For { .. }) {
                    *self.0 += count_materialized_copies(expr);
                    return;
                }
                walk_expr(self, expr);
            }
        }
        walk_block(&mut NestedFor(&mut total), &materialized);
        total
    }

    fn count_view_copies(expr: &HirExpression) -> usize {
        let HirExpressionKind::For {
            guard_prelude_len,
            guard,
            filter,
            body,
            ..
        } = &expr.kind
        else {
            return 0;
        };
        let view = ForGuardView::new(
            body,
            *guard_prelude_len,
            guard.as_ref(),
            filter.as_deref(),
            expr.ty,
        );
        assert!(std::ptr::eq(view.body, body));
        if let Some(g) = guard.as_ref() {
            assert!(std::ptr::eq(view.guard.expect("guard"), g));
        }
        if let Some(f) = filter.as_deref() {
            assert!(std::ptr::eq(view.filter.expect("filter"), f));
        }
        let mut total = 0;
        struct NestedFor<'a>(&'a mut usize);
        impl HirVisitor for NestedFor<'_> {
            fn visit_expr(&mut self, expr: &HirExpression) {
                if matches!(expr.kind, HirExpressionKind::For { .. }) {
                    *self.0 += count_view_copies(expr);
                    return;
                }
                walk_expr(self, expr);
            }
        }
        view.visit_with(&mut NestedFor(&mut total));
        total
    }

    let n = 4;
    let loop_n = nested_guarded_loop(n);
    let loop_2n = nested_guarded_loop(2 * n);

    let mat_n = count_materialized_copies(&loop_n);
    let mat_2n = count_materialized_copies(&loop_2n);
    assert!(
        mat_2n > mat_n * 3,
        "expected super-linear materialize copies: N={mat_n}, 2N={mat_2n}"
    );
    assert_eq!(count_view_copies(&loop_n), 0);
    assert_eq!(count_view_copies(&loop_2n), 0);
}
