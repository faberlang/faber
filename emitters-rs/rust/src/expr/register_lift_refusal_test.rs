use super::*;
use radix_hir::{DefId, HirId};
use radix_lexer::Span;

#[test]
fn register_lift_refusal_labels_are_english() {
    let expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(1)),
        ty: None,
        span: Span::new(0, 1),
    };
    for (op, expected) in [
        (HirBinOp::And, "and"),
        (HirBinOp::Or, "or"),
        (HirBinOp::Coalesce, "coalesce"),
        (HirBinOp::Eq, "operator"),
    ] {
        let label = Form::Binary(op, &expr, &expr).label();
        assert_eq!(label, expected);
        let error = refusal(Shape::Tensor, label);
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "op" && arg.value == expected)
        );
        assert!(
            error.args.iter().any(|arg| arg.name == "issue"
                && arg.value == "tensor_lift_unsupported_on_target_not_yet")
        );
    }
    assert_eq!(Form::Not(&expr).label(), "not");
}
