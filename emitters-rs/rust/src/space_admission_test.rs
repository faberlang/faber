use crate::decl::{rust_clone_supported, zero_expression_for_type, zero_type_supported};
use crate::module::RustCodegen;
use crate::needs::{RustNeeds, record_rust_type_needs};
use crate::stmt::type_needs_faber_zero;
use handroll::FxHashSet;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind, HirField, HirId, HirItem, HirItemKind,
    HirModule, HirSpaceDecl, HirSpaceExpr, HirSpaceExprKind, HirStatement, HirStatementKind,
    HirStruct,
};
use radix_lexer::{Interner, Span};
use radix_types::{AppliedArg, Primitive, SpaceRef, Type, TypeTable};

fn space_decl_module(name: &mut Interner, space: DefId, span: Span) -> HirModule {
    let decl_name = name.intern("Patch");
    HirModule {
        items: vec![HirItem {
            annotations: vec![],
            id: HirId(1),
            def_id: space,
            span,
            kind: HirItemKind::Space(HirSpaceDecl {
                name: decl_name,
                type_params: vec![],
                witness_kinds: vec![],
                value_params: vec![],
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
    }
}

fn assert_space_refusal(error: &radix_codegen_shared::CodegenError) {
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "space_loop_target_unsupported_not_yet"),
        "expected space_loop_target_unsupported_not_yet, got: {error:?}"
    );
    assert!(
        error
            .args
            .iter()
            .any(|arg| arg.name == "target" && arg.value == "rust"),
        "expected target=rust, got: {error:?}"
    );
}

#[test]
fn space_declaration_is_elided_but_point_value_is_refused() {
    let mut names = Interner::new();
    let span = Span::new(0, 1);
    let space = DefId(42);
    let mut types = TypeTable::new();
    let point = types.point(SpaceRef::Named(space));
    let mut hir = space_decl_module(&mut names, space, span);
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
    assert_space_refusal(&error);
}

#[test]
fn space_value_point_construct_and_struct_fields_are_refused() {
    let mut names = Interner::new();
    let span = Span::new(0, 1);
    let space_def = DefId(42);
    let struct_def = DefId(43);
    let field_name = names.intern("coord");
    let struct_name = names.intern("Holder");
    let space_name = names.intern("Patch");
    let mut types = TypeTable::new();
    let space_ty = types.space(space_def);
    let point_ty = types.point(SpaceRef::Named(space_def));

    let mut space_val_hir = space_decl_module(&mut names, space_def, span);
    space_val_hir.entry = Some(HirBlock::simple(
        vec![HirStatement {
            id: HirId(2),
            span,
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Path(space_def),
                ty: Some(space_ty),
                span,
            }),
        }],
        None,
        span,
    ));
    let codegen = RustCodegen::new_with_types(&space_val_hir, &names, &types);
    assert_space_refusal(
        &codegen
            .generate(&space_val_hir, &types, &names)
            .unwrap_err(),
    );

    let mut construct_hir = space_decl_module(&mut names, space_def, span);
    construct_hir.entry = Some(HirBlock::simple(
        vec![HirStatement {
            id: HirId(4),
            span,
            kind: HirStatementKind::Expr(HirExpression {
                id: HirId(5),
                kind: HirExpressionKind::PointConstruct {
                    space: HirSpaceExpr {
                        id: HirId(7),
                        span,
                        kind: HirSpaceExprKind::Named {
                            def_id: Some(space_def),
                            path: vec![space_name],
                        },
                    },
                    target: point_ty,
                    fields: vec![],
                },
                ty: Some(point_ty),
                span,
            }),
        }],
        None,
        span,
    ));
    let codegen = RustCodegen::new_with_types(&construct_hir, &names, &types);
    assert_space_refusal(
        &codegen
            .generate(&construct_hir, &types, &names)
            .unwrap_err(),
    );

    for field_ty in [space_ty, point_ty] {
        let mut struct_hir = space_decl_module(&mut names, space_def, span);
        struct_hir.items.push(HirItem {
            annotations: vec![],
            id: HirId(6),
            def_id: struct_def,
            span,
            kind: HirItemKind::Struct(HirStruct {
                name: struct_name,
                type_params: vec![],
                fields: vec![HirField {
                    def_id: DefId(44),
                    name: field_name,
                    ty: field_ty,
                    modifier: None,
                    sponte: false,
                    annotations: vec![],
                    init: None,
                    span,
                }],
                methods: vec![],
                implements: vec![],
            }),
        });
        let codegen = RustCodegen::new_with_types(&struct_hir, &names, &types);
        assert_space_refusal(&codegen.generate(&struct_hir, &types, &names).unwrap_err());
    }
}

#[test]
fn explicit_space_and_point_type_helpers_fail_closed() {
    let mut names = Interner::new();
    let span = Span::new(0, 1);
    let space_def = DefId(42);
    let param_name = names.intern("T");
    let field_name = names.intern("x");
    let mut types = TypeTable::new();
    let space_ty = types.space(space_def);
    let point_ty = types.point(SpaceRef::Named(space_def));
    let param_ty = types.intern(Type::Param(param_name));
    let int_ty = types.primitive(Primitive::Int);
    let specialized_param_point = types.point(SpaceRef::Specialize {
        base: Box::new(SpaceRef::Named(space_def)),
        args: vec![AppliedArg::Type(param_ty)],
    });
    let specialized_concrete_point = types.point(SpaceRef::Specialize {
        base: Box::new(SpaceRef::Named(space_def)),
        args: vec![AppliedArg::Type(int_ty)],
    });
    let record_ty = types.intern(Type::Record([(field_name, int_ty)].into_iter().collect()));
    let tuple_with_param_point =
        types.intern(Type::Tuple(vec![specialized_param_point, record_ty]));
    let tuple_with_concrete_point =
        types.intern(Type::Tuple(vec![specialized_concrete_point, record_ty]));

    // `needs::record_rust_type_needs` adds no runtime/import needs for Space/Point.
    for ty in [space_ty, point_ty] {
        let mut needs = RustNeeds::default();
        record_rust_type_needs(types.get(ty), &types, &mut needs);
        assert_eq!(needs, RustNeeds::default());
    }

    // `stmt::type_needs_faber_zero` returns false for Space/Point and walks
    // specialized point type arguments in `contains_type_param`.
    assert!(!type_needs_faber_zero(space_ty, &types));
    assert!(!type_needs_faber_zero(point_ty, &types));
    assert!(!type_needs_faber_zero(tuple_with_param_point, &types));
    assert!(type_needs_faber_zero(tuple_with_concrete_point, &types));

    // `decl` clone/zero helpers refuse Space/Point explicitly by name.
    let hir = space_decl_module(&mut names, space_def, span);
    let codegen = RustCodegen::new_with_types(&hir, &names, &types);
    for ty in [space_ty, point_ty] {
        assert!(!rust_clone_supported(ty, &types, &mut FxHashSet::default()));
        assert!(!zero_type_supported(&codegen, ty, &types));
        assert_space_refusal(&zero_expression_for_type(&codegen, ty, &types).unwrap_err());
    }
}
