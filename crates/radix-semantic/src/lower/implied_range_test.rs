//! Lowering retains authored zero-start range-head presentation facts.

use crate::test_support::analyze_ok_la;
use radix_hir::{HirExpressionKind, HirStatementKind};

#[test]
fn only_implied_range_starts_are_recorded_for_reemission() {
    let fixture = analyze_ok_la(
        "incipit {\n    itera ante 4 sit i { nota i }\n    itera ab 0 ‥ 4 sit j { nota j }\n}",
    );
    let hir = fixture.result.hir.as_ref().expect("analyzed HIR");
    let entry = hir.entry.as_ref().expect("entry block");
    let mut range_ids = Vec::new();
    for (index, statement) in entry.statements.iter().enumerate() {
        let HirStatementKind::Expr(expression) = &statement.kind else {
            panic!("expected loop expression");
        };
        let HirExpressionKind::Itera { iter, .. } = &expression.kind else {
            panic!("expected loop expression HIR");
        };
        assert_eq!(
            matches!(
                &iter.kind,
                HirExpressionKind::Intervallum {
                    implied_start: true,
                    ..
                }
            ),
            index == 0
        );
        range_ids.push(iter.id);
    }
    assert_eq!(range_ids.len(), 2);
    assert!(
        fixture
            .result
            .presentation
            .implied_range_starts
            .contains(&range_ids[0])
    );
    assert!(
        !fixture
            .result
            .presentation
            .implied_range_starts
            .contains(&range_ids[1])
    );
}

#[test]
fn implied_reduction_ranges_are_recorded_with_and_without_bodies() {
    use radix_hir::visit::HirVisitor;
    use radix_hir::{HirExpression, HirId, HirLiteral, HirRangeKind};

    let fixture = analyze_ok_la(
        "incipit {\n    nota reducta via summa ante 4\n    nota reducta via summa usque 4 sit k { redde k }\n    nota reducta via summa ex 0 ‥ 4\n}",
    );
    #[derive(Default)]
    struct Ranges(Vec<(HirId, HirRangeKind, bool)>);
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
                self.0.push((expr.id, *kind, *implied_start));
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut ranges = Ranges::default();
    radix_hir::visit::walk_program(&mut ranges, fixture.result.hir.as_ref().unwrap());
    assert_eq!(ranges.0.len(), 3);
    assert!(matches!(ranges.0[0].1, HirRangeKind::Exclusive));
    assert!(matches!(ranges.0[1].1, HirRangeKind::Inclusive));
    assert!(ranges.0[0].2);
    assert!(ranges.0[1].2);
    assert!(!ranges.0[2].2);
    for (id, _, _) in &ranges.0[..2] {
        assert!(
            fixture
                .result
                .presentation
                .implied_range_starts
                .contains(id)
        );
    }
    assert!(
        !fixture
            .result
            .presentation
            .implied_range_starts
            .contains(&ranges.0[2].0)
    );
    assert_eq!(fixture.result.presentation.implied_range_starts.len(), 2);
}

#[test]
fn implied_loop_with_negative_bound_and_step_keeps_its_range_witness() {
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
            ..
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
        assert_eq!(
            fixture
                .result
                .presentation
                .implied_range_starts
                .contains(&iter.id),
            index == 0
        );
        // The semantic origin matches the presentation witness: the range
        // word implies the zero start, the authored `0 ‥` does not.
        assert_eq!(*implied_start, index == 0);
    }
    assert_eq!(entry.statements.len(), 2);
    assert_eq!(fixture.result.presentation.implied_range_starts.len(), 1);
}
