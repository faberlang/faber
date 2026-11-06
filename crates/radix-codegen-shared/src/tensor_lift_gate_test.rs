use super::*;
use radix_hir::{DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirModule};
use radix_lexer::Span;
use radix_types::Primitive;

#[test]
fn go_matrix_lifts_bypass_shared_admission_for_the_emitter() {
    assert!(emitter_owns_shaped_lift_policy(Target::HirGo));
    assert!(emitter_owns_shaped_lift_policy(Target::HirRust));
    assert!(emitter_owns_shaped_lift_policy(Target::HirTypeScript));
    assert!(!emitter_owns_shaped_lift_policy(Target::HirSwift));
    assert!(!emitter_owns_shaped_lift_policy(Target::MirWasm));

    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Numerus);
    let dimension = types.intern_index(radix_types::IndexExpr::Literal(2));
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(vec![dimension, dimension]));
    let matrix = types.matrix_with_shape(element, shape);
    let scalar = types.primitive(Primitive::Numerus);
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
    let refused = match reject_tensor_lift(&module, &types, &interner, Target::HirSwift) {
        Err(error) => error,
        Ok(()) => panic!("Swift keeps the shared matrix-lift refusal"),
    };
    assert!(
        refused
            .args
            .iter()
            .any(|arg| { arg.name == "issue" && arg.value == MATRIX_ISSUE })
    );
}
