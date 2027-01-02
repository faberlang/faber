//! Pure unit tests for `meaning` helpers that do not require compiling Faber source.

use super::{ClosureBodyCanonicalizer, format_index_expr_for_meaning};
use radix_diagnostics::Span;
use radix_hir::visit::HirVisitorMut;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirLiteral, HirStatement, HirStatementKind,
};
use radix_lexer::Symbol;
use radix_types::{
    DefId, FuncSig, IndexExpr, ParamType, Primitive, RuntimeExtentId, SemanticParamMode, Type,
    TypeTable,
};

#[test]
fn format_index_expr_wraps_runtime_expression_hir_ids() {
    let scalar = IndexExpr::Runtime(RuntimeExtentId::ScalarExpression { expression: 17 });
    assert_eq!(
        format_index_expr_for_meaning(&scalar),
        "Runtime(ScalarExpression { expression: HirId(17) })"
    );

    let axis = IndexExpr::Runtime(RuntimeExtentId::ExpressionAxis {
        expression: 28,
        axis: 1,
    });
    assert_eq!(
        format_index_expr_for_meaning(&axis),
        "Runtime(ExpressionAxis { expression: HirId(28), axis: 1 })"
    );

    let field_axis = IndexExpr::Runtime(RuntimeExtentId::ExpressionFieldAxis {
        expression: 42,
        fields: vec![Symbol(3), Symbol(7)],
        axis: 0,
    });
    assert_eq!(
        format_index_expr_for_meaning(&field_axis),
        "Runtime(ExpressionFieldAxis { expression: HirId(42), fields: [Symbol(3), Symbol(7)], axis: 0 })"
    );

    let non_expr = IndexExpr::Runtime(RuntimeExtentId::ScalarParameter { parameter: 2 });
    assert_eq!(
        format_index_expr_for_meaning(&non_expr),
        format!("{non_expr:?}")
    );
}

#[test]
fn closure_body_canonicalizer_peels_option_around_func_and_alias() {
    let mut types = TypeTable::new();
    let int_ty = types.intern(Type::Primitive(Primitive::Int));
    let func_ty = types.intern(Type::Func(FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: int_ty,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let alias_ty = types.intern(Type::Alias(DefId(1), func_ty));
    let opt_func_ty = types.intern(Type::Option(func_ty));
    let opt_alias_func_ty = types.intern(Type::Option(alias_ty));
    let opt_int_ty = types.intern(Type::Option(int_ty));

    let span = Span::new(0, 0);
    let make_closure = |ty| HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Closure(
            Vec::new(),
            None,
            None,
            Box::new(HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Block(HirBlock {
                    statements: vec![HirStatement {
                        id: HirId(3),
                        kind: HirStatementKind::Return(Some(HirExpression {
                            id: HirId(4),
                            kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                            ty: Some(int_ty),
                            span,
                        })),
                        span,
                    }],
                    span,
                    ..HirBlock::default()
                }),
                ty: Some(int_ty),
                span,
            }),
        ),
        ty: Some(ty),
        span,
    };

    let mut canon = ClosureBodyCanonicalizer { types: &types };

    let mut expr_opt_func = make_closure(opt_func_ty);
    canon.visit_expr_mut(&mut expr_opt_func);
    assert_eq!(expr_opt_func.ty, Some(func_ty));
    assert!(matches!(
        &expr_opt_func.kind,
        HirExpressionKind::Closure(_, _, _, body)
            if matches!(body.kind, HirExpressionKind::Literal(HirLiteral::Int(1)))
    ));

    let mut expr_opt_alias = make_closure(opt_alias_func_ty);
    canon.visit_expr_mut(&mut expr_opt_alias);
    assert_eq!(expr_opt_alias.ty, Some(func_ty));

    let mut expr_opt_int = make_closure(opt_int_ty);
    canon.visit_expr_mut(&mut expr_opt_int);
    assert_eq!(expr_opt_int.ty, Some(opt_int_ty));
}
