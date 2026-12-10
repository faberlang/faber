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
    // An inverted explicit walk is a valid empty head: zero visits, not a decline.
    for kind in [HirRangeKind::Exclusive, HirRangeKind::Inclusive] {
        assert_eq!(
            concrete_range_values(&range(-3, kind, false, None)),
            Some(vec![])
        );
        assert_eq!(
            concrete_range_values(&range(-3, kind, false, Some(2))),
            Some(vec![])
        );
    }
    assert_eq!(
        concrete_range_values(&range(3, HirRangeKind::Exclusive, false, None)),
        Some(vec![0, 1, 2])
    );
    assert_eq!(
        concrete_range_values(&range(3, HirRangeKind::Inclusive, false, Some(2))),
        Some(vec![0, 2])
    );
    assert_eq!(
        concrete_range_values(&range(0, HirRangeKind::Inclusive, false, None)),
        Some(vec![0])
    );
}

/// The step is classified before a head is folded: a literal nonpositive step, or a
/// step the analysis cannot resolve, declines an inverted explicit head so its entry
/// evaluation and `RangeStep` trap survive.
#[test]
fn inverted_explicit_unroll_keeps_invalid_or_unresolved_steps() {
    for kind in [HirRangeKind::Exclusive, HirRangeKind::Inclusive] {
        for step in [0, -1, -4] {
            assert_eq!(
                concrete_range_values(&range(-3, kind, false, Some(step))),
                None
            );
        }
        let mut dynamic = range(-3, kind, false, None);
        let HirExpressionKind::Range {
            step, step_fact, ..
        } = &mut dynamic.kind
        else {
            unreachable!()
        };
        *step = Some(Box::new(expr(HirExpressionKind::Path(DefId(42)))));
        *step_fact = radix_hir::HirRangeStepFact::Unknown;
        assert_eq!(concrete_range_values(&dynamic), None);
    }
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
        Some(vec![])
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
