//! Lowering carries authored implied-zero range information on the range node.

use crate::test_support::analyze_ok_la;
use radix_hir::{HirExpressionKind, HirStatementKind};

#[test]
fn only_implied_range_nodes_carry_the_flag() {
    let fixture = analyze_ok_la(
        "incipit {\n    itera ante 4 sit i { nota i }\n    itera ab 0 ‥ 4 sit j { nota j }\n}",
    );
    let hir = fixture.result.hir.as_ref().expect("analyzed HIR");
    let entry = hir.entry.as_ref().expect("entry block");
    let implied = entry
        .statements
        .iter()
        .map(|statement| {
            let HirStatementKind::Expr(expression) = &statement.kind else {
                panic!("expected loop expression");
            };
            let HirExpressionKind::Itera { iter, .. } = &expression.kind else {
                panic!("expected loop expression HIR");
            };
            let HirExpressionKind::Intervallum { implied_start, .. } = &iter.kind else {
                panic!("expected interval HIR");
            };
            *implied_start
        })
        .collect::<Vec<_>>();
    assert_eq!(implied, [true, false]);
}

#[test]
fn implied_reduction_ranges_are_flagged_with_and_without_bodies() {
    use radix_hir::visit::HirVisitor;
    use radix_hir::{HirExpression, HirLiteral, HirRangeKind};

    let fixture = analyze_ok_la(
        "incipit {\n    nota reducta via summa ante 4\n    nota reducta via summa usque 4 sit k { redde k }\n    nota reducta via summa ex 0 ‥ 4\n}",
    );
    #[derive(Default)]
    struct Ranges(Vec<(HirRangeKind, bool)>);
    impl HirVisitor for Ranges {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::Intervallum {
                start,
                kind,
                implied_start,
                ..
            } = &expr.kind
            {
                assert!(matches!(
                    start.kind,
                    HirExpressionKind::Literal(HirLiteral::Int(0))
                ));
                self.0.push((*kind, *implied_start));
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut ranges = Ranges::default();
    radix_hir::visit::walk_program(&mut ranges, fixture.result.hir.as_ref().unwrap());
    assert_eq!(ranges.0.len(), 3);
    assert_eq!(ranges.0[0], (HirRangeKind::Exclusive, true));
    assert_eq!(ranges.0[1], (HirRangeKind::Inclusive, true));
    assert_eq!(ranges.0[2], (HirRangeKind::Exclusive, false));
}

#[test]
fn implied_loop_with_negative_bound_and_step_keeps_its_node_flag() {
    use radix_hir::{HirLiteral, HirRangeKind, HirUnOp};

    let fixture = analyze_ok_la(
        "incipit {\n    itera usque -3 per 2 sit i { nota i }\n    itera ab 0 ‥ -3 per 2 sit j { nota j }\n}",
    );
    let entry = fixture.result.hir.as_ref().unwrap().entry.as_ref().unwrap();
    for (index, statement) in entry.statements.iter().enumerate() {
        let HirStatementKind::Expr(expression) = &statement.kind else {
            panic!("expected loop expression");
        };
        let HirExpressionKind::Itera { iter, .. } = &expression.kind else {
            panic!("expected loop HIR");
        };
        let HirExpressionKind::Intervallum {
            start,
            end,
            step,
            kind,
            implied_start,
        } = &iter.kind
        else {
            panic!("expected interval");
        };
        // The node flag carries the same fact as the witness list: the
        // `usque` head implies the zero start, the written `ab 0` does not.
        assert_eq!(*implied_start, index == 0);
        assert!(matches!(
            start.kind,
            HirExpressionKind::Literal(HirLiteral::Int(0))
        ));
        let HirExpressionKind::Unary(HirUnOp::Neg, magnitude) = &end.kind else {
            panic!("expected a negative bound");
        };
        assert!(matches!(
            magnitude.kind,
            HirExpressionKind::Literal(HirLiteral::Int(3))
        ));
        assert!(matches!(
            step.as_deref().map(|step| &step.kind),
            Some(HirExpressionKind::Literal(HirLiteral::Int(2)))
        ));
        assert!(matches!(
            (index, kind),
            (0, HirRangeKind::Inclusive) | (1, HirRangeKind::Exclusive)
        ));
        assert_eq!(*implied_start, index == 0);
    }
    assert_eq!(entry.statements.len(), 2);
}
