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
