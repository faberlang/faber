use super::*;
use radix_hir::{HirLocal, HirLocalSize, HirStatement};
use radix_types::HirId;

fn expr(kind: HirExpressionKind, span: Span) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind,
        ty: None,
        span,
    }
}

fn block(statements: Vec<HirStatement>, tail: Option<HirExpression>, span: Span) -> HirExpression {
    expr(
        HirExpressionKind::Block(HirBlock::simple(statements, tail.map(Box::new), span)),
        span,
    )
}

fn local(init: HirExpression) -> HirStatement {
    HirStatement {
        id: HirId(0),
        span: init.span,
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(1),
            name: Symbol(0),
            ty: None,
            init: Some(init),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
    }
}

#[test]
fn block_predicate_leaf_diagnostics_and_fallback() {
    let source = "{ let t = limit; { t = 4 } }";
    let whole = Span::new(0, source.len() as u32);
    let limit = Span::new(10, 15);
    let mutation = Span::new(19, 24);
    let path = || expr(HirExpressionKind::Path(DefId(2)), limit);
    let assignment = expr(
        HirExpressionKind::Assign(
            Box::new(path()),
            Box::new(expr(
                HirExpressionKind::Literal(HirLiteral::Int(4)),
                mutation,
            )),
        ),
        mutation,
    );
    let nested = block(vec![], Some(assignment), Span::new(17, 26));
    let cases = [
        (
            block(vec![local(path())], None, whole),
            vec![("runtime", "limit")],
        ),
        (
            block(vec![local(nested)], None, whole),
            vec![("mutation", "t = 4")],
        ),
        (
            block(vec![], Some(expr(HirExpressionKind::Error, whole)), whole),
            vec![("unsupported", source)],
        ),
        (
            block(
                vec![],
                Some(block(vec![], Some(path()), Span::new(17, 26))),
                whole,
            ),
            vec![("runtime", "limit")],
        ),
    ];
    let ints = FxHashMap::default();
    let floats = FxHashMap::default();
    let bools = FxHashMap::default();
    let texts = FxHashMap::default();
    let env = SpacePredicateEnv {
        size_param_for_def: &|_| None,
        axis_type_for_def: &|_| None,
        const_int_values: &ints,
        is_static_const_int: &|_| false,
        const_float_values: &floats,
        const_bool_values: &bools,
        const_text_values: &texts,
        is_variant: &|_| false,
        is_space_axis: &|_| false,
        is_numeric: &|_, _| false,
        is_missing_symbol: &|_| false,
        error_type: TypeId(0),
    };
    for (input, expected) in cases {
        let mut types = TypeTable::new();
        let mut actual = Vec::new();
        let result =
            normalize_space_predicate_with(&input, None, &mut types, &env, &mut |failure, span| {
                let name = match failure {
                    SpacePredicateFail::RuntimeInput => "runtime",
                    SpacePredicateFail::MutationForbidden => "mutation",
                    SpacePredicateFail::UnsupportedExpr => "unsupported",
                    _ => panic!("unexpected diagnostic"),
                };
                actual.push((name, &source[span.start as usize..span.end as usize]));
            });
        assert!(result.is_err());
        assert_eq!(actual, expected);
    }
}
