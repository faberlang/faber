//! Focused unit tests for transport destination slot classification in `routes_classify`.

use super::super::routes::{RouteOperandRole, RouteOperandValue};
use super::{classify_route_expr, transport_destination_slots};
use radix_hir::{DefId, HirArrayElement, HirExpression, HirExpressionKind, HirId, HirLiteral};
use radix_lexer::{Interner, Span};

fn dummy_expr(id: u32, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        span: Span::new(0, 0),
        ty: None,
    }
}

#[test]
fn call_named_classifies_operation_slot_3_as_transport_destination_and_not_name_slot_2() {
    assert_eq!(
        transport_destination_slots("faber:mesh/call_async"),
        Some(&[2][..])
    );
    assert_eq!(
        transport_destination_slots("faber:mesh/call_named"),
        Some(&[3][..])
    );

    let mut interner = Interner::new();
    let r_call_named = interner.intern("faber:mesh/call_named");
    let s_name = interner.intern("builder");
    let s_operation = interner.intern("@mesh/work:echo");

    let opener = dummy_expr(
        10,
        HirExpressionKind::Array(vec![
            HirArrayElement::Expr(dummy_expr(11, HirExpressionKind::Path(DefId(1)))),
            HirArrayElement::Expr(dummy_expr(12, HirExpressionKind::Path(DefId(2)))),
            HirArrayElement::Expr(dummy_expr(
                13,
                HirExpressionKind::Literal(HirLiteral::String(s_name)),
            )),
            HirArrayElement::Expr(dummy_expr(
                14,
                HirExpressionKind::Literal(HirLiteral::String(s_operation)),
            )),
            HirArrayElement::Expr(dummy_expr(15, HirExpressionKind::Path(DefId(3)))),
        ]),
    );

    let classified = classify_route_expr(HirId(1), r_call_named, Some(&opener), &interner, None);
    assert!(classified.incomplete_reason.is_none());
    assert_eq!(classified.evidence.len(), 1);
    let ev = &classified.evidence[0];
    assert!(ev.is_builtin());
    assert!(ev.is_transport_operation());
    assert_eq!(ev.route.canonical, "faber:mesh/call_named");
    assert_eq!(ev.operands.len(), 5);

    assert_eq!(ev.operands[0].role, RouteOperandRole::OpenerPayload);
    assert_eq!(ev.operands[1].role, RouteOperandRole::OpenerPayload);
    assert_eq!(ev.operands[2].index, 2);
    assert_eq!(ev.operands[2].role, RouteOperandRole::OpenerPayload);
    assert_eq!(
        ev.operands[2].value,
        RouteOperandValue::LiteralString("builder".to_owned())
    );
    assert_eq!(ev.operands[3].index, 3);
    assert_eq!(
        ev.operands[3].role,
        RouteOperandRole::TransportDestinationPayload
    );
    assert_eq!(
        ev.operands[3].value,
        RouteOperandValue::LiteralString("@mesh/work:echo".to_owned())
    );
    assert_eq!(ev.operands[4].role, RouteOperandRole::OpenerPayload);
}
