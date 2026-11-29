//! Prelaunch prefix HIR shape and type invariants.

use super::*;
use radix_hir::HirId;

fn expr(kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind,
        ty: None,
        span: Span::default(),
    }
}

#[test]
fn prelaunch_single_divergence_requires_one_statement_no_tail() {
    let payload = || Box::new(expr(HirExpressionKind::Path(DefId(1))));
    let statement = |kind| HirStatement {
        id: HirId(0),
        kind: HirStatementKind::Expr(expr(kind)),
        span: Span::default(),
    };
    for kind in [
        HirExpressionKind::Throw(payload()),
        HirExpressionKind::Panic(payload()),
    ] {
        let block = HirBlock::simple(vec![statement(kind.clone())], None, Span::default());
        assert!(single_prelaunch_error_expr(&block).is_some());
        let tail = HirBlock::simple(vec![], Some(Box::new(expr(kind.clone()))), Span::default());
        assert!(single_prelaunch_error_expr(&tail).is_none());
        let extra = HirBlock::simple(
            vec![
                statement(kind.clone()),
                statement(HirExpressionKind::Path(DefId(2))),
            ],
            None,
            Span::default(),
        );
        assert!(single_prelaunch_error_expr(&extra).is_none());
        let both = HirBlock::simple(vec![statement(kind)], Some(payload()), Span::default());
        assert!(single_prelaunch_error_expr(&both).is_none());
    }
}

#[test]
fn prelaunch_scalar_types_exclude_ranges_and_include_wrapped_scalars() {
    let mut types = TypeTable::new();
    let scalar = types.primitive(Primitive::Numerus);
    let range = types.intervallum(scalar);
    let scalar_ref = types.reference(crate::SemanticMutability::Immutable, scalar);
    let range_ref = types.reference(crate::SemanticMutability::Immutable, range);
    assert!(is_prelaunch_scalar_param_ty(&types, scalar));
    assert!(is_prelaunch_scalar_param_ty(&types, scalar_ref));
    assert!(!is_prelaunch_scalar_param_ty(&types, range));
    assert!(!is_prelaunch_scalar_param_ty(&types, range_ref));
}
