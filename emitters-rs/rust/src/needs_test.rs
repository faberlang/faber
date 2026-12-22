use super::*;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind as E, HirForMode, HirId, HirModule,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};

#[test]
fn host_lane_copy_reserves_runtime_dependency() {
    let mut types = TypeTable::new();
    let scalar = types.primitive(Primitive::Bool);
    let list = types.intern(Type::Array(scalar));
    let span = Span::new(0, 1);
    let expr = |id, kind, ty| HirExpression {
        id: HirId(id),
        kind,
        ty,
        span,
    };
    let path = |id, def, ty| expr(id, E::Path(DefId(def)), Some(ty));
    let target = expr(
        4,
        E::Index(Box::new(path(5, 2, list)), Box::new(path(6, 3, scalar))),
        Some(scalar),
    );
    let assignment = expr(
        7,
        E::Assign(Box::new(target), Box::new(path(8, 4, scalar))),
        None,
    );
    let body = HirBlock::simple(
        vec![HirStatement {
            id: HirId(9),
            kind: HirStatementKind::Expr(assignment),
            span,
        }],
        None,
        span,
    );
    let lane = expr(
        1,
        E::For {
            mode: HirForMode::From,
            coordinates: vec![(DefId(3), Symbol(3))],
            binding: DefId(4),
            binding_name: Symbol(4),
            binding_ty: Some(scalar),
            mutable: false,
            filum: Some(radix_hir::HirFilum {
                mode: radix_hir::HirFilumMode::Lane,
                domain: 1,
            }),
            iter: Box::new(path(2, 1, list)),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body,
        },
        None,
    );
    let mut hir = HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(Vec::new(), Some(Box::new(lane)), span)),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    assert!(hir_has_host_lane_copy(&hir, &types));
    assert!(collect_rust_needs(&hir, &types, BTreeSet::new(), None).needs_faber_runtime);
    // An otherwise identical sequential iteration cannot produce a host launch.
    let E::For { filum, .. } = &mut hir.entry.as_mut().unwrap().expr.as_mut().unwrap().kind else {
        unreachable!()
    };
    *filum = None;
    assert!(!hir_has_host_lane_copy(&hir, &types));
}
