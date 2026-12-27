use crate::module::RustCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirId, HirItem, HirItemKind, HirModule,
    HirSpaceDecl, HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{SpaceRef, TypeTable};

#[test]
fn space_declaration_is_elided_but_point_value_is_refused() {
    let mut names = Interner::new();
    let name = names.intern("Patch");
    let span = Span::new(0, 1);
    let space = DefId(42);
    let mut types = TypeTable::new();
    let point = types.point(SpaceRef::Named(space));
    let mut hir = HirModule {
        items: vec![HirItem {
            annotations: vec![],
            id: HirId(1),
            def_id: space,
            span,
            kind: HirItemKind::Space(HirSpaceDecl {
                name,
                type_params: vec![],
                derived: None,
                axes: vec![],
                axis_lookup: Default::default(),
                constraints: vec![],
                methods: vec![],
                method_lookup: Default::default(),
            }),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&hir, &names, &types);
    assert!(codegen.generate(&hir, &types, &names).is_ok());

    hir.entry = Some(HirBlock::simple(
        vec![HirStatement {
            id: HirId(2),
            span,
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Path(space),
                ty: Some(point),
                span,
            }),
        }],
        None,
        span,
    ));
    let codegen = RustCodegen::new_with_types(&hir, &names, &types);
    let error = codegen.generate(&hir, &types, &names).unwrap_err();
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "space_loop_target_unsupported_not_yet")
    );
}
