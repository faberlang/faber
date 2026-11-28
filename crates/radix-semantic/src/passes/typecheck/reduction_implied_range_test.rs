use super::*;
use radix_hir::{HirId, HirLiteral, HirRangeKind, HirUnOp};

fn expr(kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind,
        ty: None,
        span: radix_lexer::Span::default(),
    }
}

fn range(end: i64, kind: HirRangeKind, implied_start: bool) -> HirExpression {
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
    expr(HirExpressionKind::Intervallum {
        start: Box::new(integer(0)),
        end: Box::new(integer(end)),
        step: None,
        kind,
        implied_start,
    })
}

#[test]
fn implied_range_nonempty_proof() {
    for kind in [HirRangeKind::Exclusive, HirRangeKind::Inclusive] {
        assert!(!range_proven_nonempty(&range(-3, kind, true)));
        assert!(range_proven_nonempty(&range(-3, kind, false)));
        assert!(range_proven_nonempty(&range(3, kind, true)));
    }
    assert!(!range_proven_nonempty(&range(
        0,
        HirRangeKind::Exclusive,
        true
    )));
    assert!(range_proven_nonempty(&range(
        0,
        HirRangeKind::Inclusive,
        true
    )));
}

#[test]
fn implied_range_direct_step_validation_is_deferred() {
    use crate::test_support::{analyze_ok_la, assert_rejects_with_issue_la};
    for step in ["0", "-2"] {
        for head in ["ante", "usque"] {
            let _ = analyze_ok_la(&format!(
                "incipit {{ itera {head} 0 per {step} sit i {{ }} }}"
            ));
            let _ = analyze_ok_la(&format!(
                "incipit {{ nota reducta via summa {head} 0 per {step} }}"
            ));
            let _ = analyze_ok_la(&format!(
                "incipit {{ nota reducta via summa {head} -3 per {step} sit i {{ redde i }} }}"
            ));
        }
        let _ = analyze_ok_la(&format!(
            "incipit {{ itera ante 2, usque 0 per {step} sit i, j {{ }} }}"
        ));
        assert_rejects_with_issue_la(
            &format!("incipit {{ itera ante 2 et usque 0 per {step} sit i et j {{ }} }}"),
            "itera_range_lockstep_sources_unsupported",
        );
        assert_rejects_with_issue_la(
            &format!("incipit {{ itera ab 0 ‥ 3 per {step} sit i {{ }} }}"),
            "range_step_not_positive",
        );
    }
    assert_rejects_with_issue_la(
        "incipit { itera ante 3 per verum sit i { } }",
        "range_step_must_be_numeric",
    );
    assert_rejects_with_issue_la(
        "incipit { sit intervallum<numerus> x ← 0 ‥ 3 per 0 }",
        "range_step_not_positive",
    );
}
