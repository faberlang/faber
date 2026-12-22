use super::*;
use radix_types::Primitive;

#[test]
fn tuple_key_comparison_is_recursive_and_rejects_unsupported_members() {
    let mut types = TypeTable::new();
    let int = types.intern(Type::Primitive(Primitive::Int));
    let float = types.intern(Type::Primitive(Primitive::Float));
    let bad = types.intern(Type::Array(int));
    let nested = types.intern(Type::Tuple(vec![float, int]));
    let key = types.intern(Type::Tuple(vec![int, nested]));
    let invalid = types.intern(Type::Tuple(vec![int, bad]));
    let names = |ty| {
        if ty == int {
            "i64"
        } else if ty == float {
            "f64"
        } else {
            "Vec<i64>"
        }
        .to_owned()
    };
    assert_eq!(
        key_comparison(key, &types, &names, "b.0", "a.0").as_deref(),
        Some(
            "b.0.0.cmp(&a.0.0).then_with(|| b.0.1.0.total_cmp(&a.0.1.0).then_with(|| b.0.1.1.cmp(&a.0.1.1)))"
        )
    );
    assert!(key_comparison(invalid, &types, &names, "a", "b").is_none());
    assert_eq!(
        key_comparison(float, &types, &names, "a", "b").as_deref(),
        Some("a.total_cmp(&b)")
    );
}

#[test]
fn sort_selector_prefers_first_return_to_discarded_tail() {
    use radix_hir::{HirBlock, HirId, HirLiteral, HirStatement, HirStatementKind};
    use radix_lexer::Span;

    let span = Span::default();
    let literal = |id, value| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: None,
        span,
    };
    let block = HirBlock::simple(
        vec![
            HirStatement {
                id: HirId(1),
                kind: HirStatementKind::Return(Some(literal(2, 7))),
                span,
            },
            HirStatement {
                id: HirId(3),
                kind: HirStatementKind::Return(Some(literal(4, 9))),
                span,
            },
        ],
        Some(Box::new(literal(5, 11))),
        span,
    );
    let term = selector_term(&block).unwrap();
    assert!(term.stmts.is_empty());
    assert_eq!(term.value.id, HirId(2));

    let tail_only = HirBlock::simple(Vec::new(), Some(Box::new(literal(6, 13))), span);
    assert_eq!(selector_term(&tail_only).unwrap().value.id, HirId(6));
}
