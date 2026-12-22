use super::*;
use radix_codegen_shared::Codegen;
use radix_hir::{HirConst, HirFunction, HirItem, HirItemKind, HirLocal, HirModule};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;

fn span() -> Span {
    Span::new(0, 0)
}

fn empty_module() -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn path_expr(def_id: DefId, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(def_id),
        ty,
        span: span(),
    }
}

fn classify(
    hir: &HirModule,
    types: &TypeTable,
    interner: &Interner,
    def_id: DefId,
    ty: Option<TypeId>,
    in_const_item: bool,
    populate_bindings: bool,
) -> ConstUseShape {
    let codegen = RustCodegen::new_with_types(hir, interner, types);
    if populate_bindings {
        codegen
            .generate(hir, types, interner)
            .expect("fixture module must emit so binding facts are populated");
    }
    let mut writer = CodeWriter::new();
    let policy = ExprEmitPolicy::new(false, false, false).with_const_item(in_const_item);
    let emitter = ExprEmitter::new(&codegen, types, &mut writer, policy);
    const_use_shape(&emitter, def_id, &path_expr(def_id, ty))
}

#[test]
fn unbound_text_path_is_const_text() {
    let interner = Interner::new();
    let types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let hir = empty_module();
    assert_eq!(
        classify(&hir, &types, &interner, DefId(1), Some(text), false, false),
        ConstUseShape::ConstText
    );
}

#[test]
fn unbound_list_path_is_const_list() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let list = types.array(number);
    let hir = empty_module();
    assert_eq!(
        classify(&hir, &types, &interner, DefId(2), Some(list), false, false),
        ConstUseShape::ConstList
    );
}

#[test]
fn const_item_initializer_is_never_a_const_use() {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let list = types.array(types.primitive(Primitive::Int));
    let hir = empty_module();
    assert_eq!(
        classify(&hir, &types, &interner, DefId(1), Some(text), true, false),
        ConstUseShape::NotConst
    );
    assert_eq!(
        classify(&hir, &types, &interner, DefId(2), Some(list), true, false),
        ConstUseShape::NotConst
    );
}

#[test]
fn params_and_locals_are_not_const_uses() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let list = types.array(types.primitive(Primitive::Int));
    let hi = interner.intern("hi");
    let f_name = interner.intern("f");
    let p_name = interner.intern("p");
    let x_name = interner.intern("x");
    let items_name = interner.intern("items");
    let const_name = interner.intern("HELLO");
    let const_def = DefId(1);
    let list_const_def = DefId(2);
    let fn_def = DefId(3);
    let param_def = DefId(4);
    let local_def = DefId(5);

    let const_item = HirItem {
        annotations: Vec::new(),
        id: HirId(10),
        def_id: const_def,
        kind: HirItemKind::Constant(HirConst {
            name: const_name,
            ty: Some(text),
            value: HirExpression {
                id: HirId(11),
                kind: HirExpressionKind::Literal(HirLiteral::String(hi)),
                ty: Some(text),
                span: span(),
            },
            mutable: false,
            is_await: false,
            statica: None,
        }),
        span: span(),
    };
    let list_const_item = HirItem {
        annotations: Vec::new(),
        id: HirId(12),
        def_id: list_const_def,
        kind: HirItemKind::Constant(HirConst {
            name: items_name,
            ty: Some(list),
            value: HirExpression {
                id: HirId(13),
                kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(HirExpression {
                    id: HirId(14),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                    ty: Some(types.primitive(Primitive::Int)),
                    span: span(),
                })]),
                ty: Some(list),
                span: span(),
            },
            mutable: false,
            is_await: false,
            statica: None,
        }),
        span: span(),
    };
    let func = HirFunction {
        name: f_name,
        type_params: Vec::new(),
        params: vec![HirParam {
            def_id: param_def,
            name: p_name,
            ty: text,
            mode: HirParamMode::Owned,
            optional: false,
            sponte: false,
            default: None,
            span: span(),
        }],
        cli_args: None,
        ret_ty: Some(text),
        err_ty: None,
        body: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(20),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: local_def,
                    name: x_name,
                    ty: Some(text),
                    init: Some(HirExpression {
                        id: HirId(21),
                        kind: HirExpressionKind::Literal(HirLiteral::String(hi)),
                        ty: Some(text),
                        span: span(),
                    }),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span: span(),
            }],
            Some(Box::new(path_expr(param_def, Some(text)))),
            span(),
        )),
        posture: CallablePosture::SyncFinite,
        is_async: false,
        is_generator: false,
        is_kernel: false,
        is_arena: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let hir = HirModule {
        items: vec![
            const_item,
            list_const_item,
            HirItem {
                annotations: Vec::new(),
                id: HirId(30),
                def_id: fn_def,
                kind: HirItemKind::Function(Box::new(func)),
                span: span(),
            },
        ],
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    assert_eq!(
        classify(&hir, &types, &interner, const_def, Some(text), false, true),
        ConstUseShape::ConstText
    );
    assert_eq!(
        classify(
            &hir,
            &types,
            &interner,
            list_const_def,
            Some(list),
            false,
            true
        ),
        ConstUseShape::ConstList
    );
    assert_eq!(
        classify(&hir, &types, &interner, param_def, Some(text), false, true),
        ConstUseShape::NotConst
    );
    assert_eq!(
        classify(&hir, &types, &interner, local_def, Some(text), false, true),
        ConstUseShape::NotConst
    );
}
