use super::*;

fn expr(kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind,
        ty: None,
        span: Span::default(),
    }
}

fn range(end: i64, kind: HirRangeKind, implied_start: bool, step: Option<i64>) -> HirExpression {
    fn integer(n: i64) -> HirExpression {
        let lit = expr(HirExpressionKind::Literal(HirLiteral::Int(
            n.unsigned_abs(),
        )));
        if n < 0 {
            expr(HirExpressionKind::Unary(HirUnOp::Neg, Box::new(lit)))
        } else {
            lit
        }
    }
    expr(HirExpressionKind::Range {
        start: Box::new(integer(0)),
        end: Box::new(integer(end)),
        step: step.map(|n| Box::new(integer(n))),
        step_fact: if step.is_some() {
            radix_hir::HirRangeStepFact::Unknown
        } else {
            radix_hir::HirRangeStepFact::Absent
        },
        kind,
        implied_start,
    })
}

#[test]
fn implied_range_unroll_direction() {
    for kind in [HirRangeKind::Exclusive, HirRangeKind::Inclusive] {
        assert_eq!(
            concrete_range_values(&range(-3, kind, true, None)),
            Some(vec![])
        );
        assert_eq!(
            concrete_range_values(&range(-3, kind, true, Some(-2))),
            None
        );
    }
    assert_eq!(
        concrete_range_values(&range(0, HirRangeKind::Inclusive, true, None)),
        Some(vec![0])
    );
    assert_eq!(
        concrete_range_values(&range(-3, HirRangeKind::Exclusive, false, None)),
        None
    );
}

#[test]
fn implied_range_unroll_zero_and_dynamic_bounds() {
    assert_eq!(
        concrete_range_values(&range(0, HirRangeKind::Exclusive, true, None)),
        Some(vec![])
    );
    assert_eq!(
        concrete_range_values(&range(0, HirRangeKind::Inclusive, true, Some(2))),
        Some(vec![0])
    );
    assert_eq!(
        concrete_range_values(&range(0, HirRangeKind::Inclusive, true, Some(0))),
        None
    );
    for kind in [HirRangeKind::Exclusive, HirRangeKind::Inclusive] {
        let mut dynamic = range(0, kind, true, None);
        let HirExpressionKind::Range { end, .. } = &mut dynamic.kind else {
            unreachable!()
        };
        **end = expr(HirExpressionKind::Path(DefId(42)));
        assert_eq!(concrete_range_values(&dynamic), None);
    }
    assert_eq!(
        concrete_range_values(&range(-3, HirRangeKind::Inclusive, false, Some(2))),
        None
    );
}

#[test]
fn ascending_unroll_stops_on_step_overflow() {
    let mut source = range(i64::MAX, HirRangeKind::Inclusive, false, Some(2));
    let HirExpressionKind::Range { start, .. } = &mut source.kind else {
        unreachable!()
    };
    **start = expr(HirExpressionKind::Literal(HirLiteral::Int(
        (i64::MAX - 1) as u64,
    )));
    assert_eq!(concrete_range_values(&source), Some(vec![i64::MAX - 1]));
}
