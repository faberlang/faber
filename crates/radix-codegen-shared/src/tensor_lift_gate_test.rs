use super::*;
use radix_hir::{DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::Span;
use radix_types::Primitive;

#[test]
fn shared_gate_defers_register_policy_to_owned_emitters() {
    assert!(emitter_owns_shaped_lift_policy(Target::HirGo));
    assert!(emitter_owns_shaped_lift_policy(Target::HirRust));
    assert!(emitter_owns_shaped_lift_policy(Target::HirTypeScript));
    assert!(!emitter_owns_shaped_lift_policy(Target::MirWasm));

    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Int);
    let dimension = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dimension, dimension]));
    let matrix = types.matrix_with_shape(element, shape);
    let scalar = types.primitive(Primitive::Int);
    let def = DefId(1);
    let span = Span::new(0, 1);
    let lhs = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Path(def),
        ty: Some(matrix),
        span,
    };
    let rhs = HirExpression {
        id: HirId(3),
        kind: HirExpressionKind::Literal(HirLiteral::Int(2)),
        ty: Some(scalar),
        span,
    };
    let lift = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Binary(HirBinOp::Mul, Box::new(lhs), Box::new(rhs)),
        ty: Some(matrix),
        span,
    };
    let module = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(Vec::new(), Some(Box::new(lift)), span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let interner = Interner::new();
    assert!(
        reject_tensor_lift(&module, &types, &interner, Target::HirGo).is_ok(),
        "Go matrix lift admission belongs to its emitter"
    );
    let Err(refused) =
        reject_emitter_owned_tensor_lift(&module, &types, &interner, Target::HirGo, |_| false)
    else {
        panic!("an emitter must refuse an unsupported matrix lift");
    };
    assert!(
        refused
            .args
            .iter()
            .any(|arg| { arg.name == "issue" && arg.value == crate::not_yet_issue(MATRIX_ISSUE) })
    );
}

#[test]
fn logical_lift_refusals_use_english_operator_labels() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Bool);
    let dimension = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dimension, dimension]));
    let matrix = types.matrix_with_shape(element, shape);
    let tensor = types.tensor_with_shape(element, shape);
    let interner = Interner::new();
    let span = Span::new(0, 1);
    for (ty, issue, op, expected) in [
        (matrix, MATRIX_ISSUE, Some(HirBinOp::And), "and"),
        (matrix, MATRIX_ISSUE, Some(HirBinOp::Or), "or"),
        (matrix, MATRIX_ISSUE, None, "not"),
        (tensor, ISSUE, Some(HirBinOp::And), "and"),
        (tensor, ISSUE, Some(HirBinOp::Or), "or"),
        (tensor, ISSUE, Some(HirBinOp::Coalesce), "coalesce"),
        (tensor, ISSUE, None, "not"),
    ] {
        let operand = || HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Path(DefId(1)),
            ty: Some(ty),
            span,
        };
        let kind = match op {
            Some(op) => HirExpressionKind::Binary(op, Box::new(operand()), Box::new(operand())),
            None => HirExpressionKind::Unary(HirUnOp::Not, Box::new(operand())),
        };
        let expr = HirExpression {
            id: HirId(3),
            kind,
            ty: Some(ty),
            span,
        };
        let module = HirModule {
            items: Vec::new(),
            entry: Some(HirBlock::simple(Vec::new(), Some(Box::new(expr)), span)),
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        };
        let error =
            reject_emitter_owned_tensor_lift(&module, &types, &interner, Target::HirGo, |_| false)
                .expect_err("logical lift must be refused");
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "op" && arg.value == expected)
        );
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "issue" && arg.value == crate::not_yet_issue(issue))
        );
    }
}
