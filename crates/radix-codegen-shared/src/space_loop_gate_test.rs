use super::reject_space_loop;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirForMode, HirId, HirModule, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_target::Target;
use radix_types::{Type, TypeTable};

#[test]
fn space_loop_is_refused_only_for_source_targets() {
    let mut types = TypeTable::new();
    let space = types.intern(Type::Space(DefId(42)));
    let source = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(DefId(42)),
        ty: Some(space),
        span: Span::new(0, 1),
    };
    let loop_expr = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::For {
            mode: HirForMode::From,
            coordinates: vec![],
            filum: None,
            binding: DefId(1),
            binding_name: Symbol(1),
            binding_ty: None,
            iter: Box::new(source),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(vec![], None, Span::new(0, 1)),
            mutable: false,
        },
        ty: None,
        span: Span::new(0, 1),
    };
    let mut hir = HirModule {
        items: vec![],
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(3),
                kind: HirStatementKind::Expr(loop_expr),
                span: Span::new(0, 1),
            }],
            None,
            Span::new(0, 1),
        )),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    for target in [
        Target::HirRust,
        Target::HirC,
        Target::HirGo,
        Target::HirPython,
        Target::HirSwift,
        Target::HirTypeScript,
    ] {
        let error = reject_space_loop(&hir, &types, target).unwrap_err();
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "issue"
                    && arg.value == "space_loop_target_unsupported_not_yet")
        );
        assert!(
            error
                .args
                .iter()
                .any(|arg| arg.name == "target" && arg.value == target.as_str())
        );
    }
    for target in [Target::HirFaber, Target::HirFhir, Target::MirClif] {
        assert!(reject_space_loop(&hir, &types, target).is_ok());
    }
    let HirStatementKind::Expr(expr) = &mut hir.entry.as_mut().unwrap().statements[0].kind else {
        panic!()
    };
    let HirExpressionKind::For { iter, .. } = &mut expr.kind else {
        panic!()
    };
    iter.ty = None;
    assert!(reject_space_loop(&hir, &types, Target::HirRust).is_ok());
    let point = types.intern(Type::Point(radix_types::SpaceRef::Named(DefId(42))));
    let nested = types.intern(Type::Array(point));
    let HirStatementKind::Expr(expr) = &mut hir.entry.as_mut().unwrap().statements[0].kind else {
        panic!()
    };
    let HirExpressionKind::For { iter, .. } = &mut expr.kind else {
        panic!()
    };
    iter.ty = Some(nested);
    assert!(reject_space_loop(&hir, &types, Target::HirRust).is_err());
}
