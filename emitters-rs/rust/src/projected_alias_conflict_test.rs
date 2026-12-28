//! Projected alias conflict handling in `faber-emit-rust` (#1442):
//! - Disjoint sibling-field mutations preserve native Rust split-borrows.
//! - Whole-root `&mut self` calls demote immutable projected binds on unmutated
//!   owner fields to owned clones instead of refusing.
//! - Owned map/set/tensor handles never conflict with rebinds of their source.
//! - Mutating the same projected field path before last use still fails closed.

use crate::module::RustCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirExpression, HirExpressionKind, HirField, HirFunction, HirId,
    HirItem, HirItemKind, HirLiteral, HirLocal, HirLocalSize, HirMethod, HirModule, HirParam,
    HirParamMode, HirReceiver, HirStatement, HirStatementKind, HirStruct,
};
use radix_lexer::{Interner, Span};
use radix_syntax::{CallablePosture, DoDiscipline, FieldModifier};
use radix_types::{Primitive, Type, TypeId, TypeTable};
use std::cell::Cell;

struct Ids {
    next: Cell<u32>,
}

impl Ids {
    fn new() -> Self {
        Self { next: Cell::new(1) }
    }

    fn hir(&self) -> HirId {
        let id = self.next.get();
        self.next.set(id + 1);
        HirId(id)
    }

    fn def(&self) -> DefId {
        let id = self.next.get();
        self.next.set(id + 1);
        DefId(id)
    }
}

fn span() -> Span {
    Span::new(0, 0)
}

fn expr(ids: &Ids, ty: TypeId, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: ids.hir(),
        kind,
        ty: Some(ty),
        span: span(),
    }
}

fn path_expr(ids: &Ids, def: DefId, ty: TypeId) -> HirExpression {
    expr(ids, ty, HirExpressionKind::Path(def))
}

fn field_expr(
    ids: &Ids,
    base: HirExpression,
    field: radix_lexer::Symbol,
    ty: TypeId,
) -> HirExpression {
    expr(ids, ty, HirExpressionKind::Field(Box::new(base), field))
}

fn index_expr(ids: &Ids, base: HirExpression, idx: HirExpression, ty: TypeId) -> HirExpression {
    expr(
        ids,
        ty,
        HirExpressionKind::Index(Box::new(base), Box::new(idx)),
    )
}

fn assign_stmt(
    ids: &Ids,
    void_ty: TypeId,
    target: HirExpression,
    value: HirExpression,
) -> HirStatement {
    HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(expr(
            ids,
            void_ty,
            HirExpressionKind::Assign(Box::new(target), Box::new(value)),
        )),
        span: span(),
    }
}

fn local_stmt(
    ids: &Ids,
    def: DefId,
    name: radix_lexer::Symbol,
    ty: TypeId,
    init: HirExpression,
) -> HirStatement {
    HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Local(HirLocal {
            def_id: def,
            name,
            ty: Some(ty),
            init: Some(init),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: span(),
    }
}

fn field_decl(ids: &Ids, name: radix_lexer::Symbol, ty: TypeId, mutable: bool) -> HirField {
    HirField {
        def_id: ids.def(),
        name,
        ty,
        modifier: Some(if mutable {
            FieldModifier::Mut
        } else {
            FieldModifier::Let
        }),
        sponte: false,
        annotations: Vec::new(),
        init: None,
        span: span(),
    }
}

fn simple_func(
    name: radix_lexer::Symbol,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    statements: Vec<HirStatement>,
    tail: Option<HirExpression>,
) -> HirFunction {
    HirFunction {
        name,
        type_params: Vec::new(),
        params,
        cli_args: None,
        ret_ty: Some(ret_ty),
        err_ty: None,
        body: Some(HirBlock {
            statements,
            expr: tail.map(Box::new),
            span: span(),
            discipline: DoDiscipline::default(),
            breakable: None,
            end: None,
        }),
        posture: CallablePosture::default(),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
        is_kernel: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
    }
}

fn simple_method(
    ids: &Ids,
    name: radix_lexer::Symbol,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    statements: Vec<HirStatement>,
    tail: Option<HirExpression>,
) -> HirMethod {
    HirMethod {
        def_id: ids.def(),
        func: simple_func(name, params, ret_ty, statements, tail),
        annotations: Vec::new(),
        receiver: HirReceiver::MutRef,
        span: span(),
    }
}

fn param(def: DefId, name: radix_lexer::Symbol, ty: TypeId, mode: HirParamMode) -> HirParam {
    HirParam {
        def_id: def,
        name,
        ty,
        mode,
        optional: false,
        sponte: false,
        default: None,
        span: span(),
    }
}

fn module_with(items: Vec<HirItem>) -> HirModule {
    HirModule {
        items,
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn struct_item(
    ids: &Ids,
    def: DefId,
    name: radix_lexer::Symbol,
    fields: Vec<HirField>,
    methods: Vec<HirMethod>,
) -> HirItem {
    HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: def,
        kind: HirItemKind::Struct(HirStruct {
            name,
            type_params: Vec::new(),
            fields,
            methods,
            implements: Vec::new(),
        }),
        span: span(),
    }
}

#[test]
fn immediate_empty_field_replacement_transfers_the_original_list() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);
    let list_ty = types.intern(Type::Array(int_ty));
    let holder = ids.def();
    let holder_ty = types.intern(Type::Struct(holder));
    let h = ids.def();
    let row = ids.def();
    let holder_name = interner.intern("Holder");
    let field = interner.intern("items");
    let h_name = interner.intern("h");
    let row_name = interner.intern("row");
    let fun_name = interner.intern("take_items");
    let place = field_expr(&ids, path_expr(&ids, h, holder_ty), field, list_ty);
    let bind = local_stmt(&ids, row, row_name, list_ty, place.clone());
    let reset = assign_stmt(
        &ids,
        void_ty,
        place,
        expr(&ids, list_ty, HirExpressionKind::Array(vec![])),
    );
    let func = simple_func(
        fun_name,
        vec![param(h, h_name, holder_ty, HirParamMode::Owned)],
        list_ty,
        vec![bind, reset],
        Some(path_expr(&ids, row, list_ty)),
    );
    let mut hir = module_with(vec![
        struct_item(
            &ids,
            holder,
            holder_name,
            vec![field_decl(&ids, field, list_ty, true)],
            vec![],
        ),
        HirItem {
            annotations: Vec::new(),
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Function(Box::new(func)),
            span: span(),
        },
    ]);
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("adjacent replacement can transfer the list");
    assert!(
        output.code.contains("std::mem::take(&mut p_h.items)"),
        "{}",
        output.code
    );
    assert!(
        !output.code.contains("p_h.items ="),
        "the field is reset by take: {}",
        output.code
    );
    let mutable_holder = types.access_marker(radix_types::AccessMarker::Mut, holder_ty);
    if let HirItemKind::Function(func) = &mut hir.items[1].kind {
        func.params[0].mode = HirParamMode::Mut;
        func.params[0].ty = mutable_holder;
    }
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("mutable receiver also transfers the list");
    assert!(output.code.contains("p_h: &mut Holder"), "{}", output.code);
    assert!(
        output.code.contains("std::mem::take(&mut (*p_h).items)"),
        "{}",
        output.code
    );
}

#[test]
fn evacuation_requires_the_same_field_and_an_empty_replacement() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);
    let list_ty = types.intern(Type::Array(int_ty));
    let owner = ids.def();
    let owner_ty = types.intern(Type::Struct(owner));
    let root = ids.def();
    let field = interner.intern("items");
    let other = interner.intern("other");
    let name = interner.intern("row");
    let place = field_expr(&ids, path_expr(&ids, root, owner_ty), field, list_ty);
    let bind = local_stmt(&ids, ids.def(), name, list_ty, place.clone());
    let empty = expr(&ids, list_ty, HirExpressionKind::Array(vec![]));
    let other_field = field_expr(&ids, path_expr(&ids, root, owner_ty), other, list_ty);
    let wrong_field = assign_stmt(&ids, void_ty, other_field, empty);
    assert!(crate::stmt::evacuated_list_field(&bind, &wrong_field, &types).is_none());
    let nonempty = expr(
        &ids,
        list_ty,
        HirExpressionKind::Array(vec![radix_hir::HirArrayElement::Expr(expr(
            &ids,
            int_ty,
            HirExpressionKind::Literal(HirLiteral::Int(1)),
        ))]),
    );
    let wrong_value = assign_stmt(&ids, void_ty, place, nonempty);
    assert!(crate::stmt::evacuated_list_field(&bind, &wrong_value, &types).is_none());
}

#[test]
fn disjoint_sibling_field_mutation_keeps_borrowed_projected_alias() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);

    let unit_def = ids.def();
    let unit_ty = types.intern(Type::Struct(unit_def));
    let units_list_ty = types.intern(Type::Array(unit_ty));
    let builder_def = ids.def();
    let builder_ty = types.intern(Type::Struct(builder_def));

    let s_unit = interner.intern("Unit");
    let s_tree_idx = interner.intern("tree_idx");
    let s_builder = interner.intern("Builder");
    let s_units = interner.intern("units");
    let s_htree = interner.intern("htree");
    let s_other = interner.intern("other");
    let s_select = interner.intern("select_unit");
    let s_self = interner.intern("ego");
    let s_uid = interner.intern("uid");
    let s_info = interner.intern("info");

    let self_def = ids.def();
    let uid_def = ids.def();
    let info_def = ids.def();

    let init = index_expr(
        &ids,
        field_expr(
            &ids,
            path_expr(&ids, self_def, builder_ty),
            s_units,
            units_list_ty,
        ),
        path_expr(&ids, uid_def, int_ty),
        unit_ty,
    );
    let stmts = vec![
        local_stmt(&ids, info_def, s_info, unit_ty, init),
        assign_stmt(
            &ids,
            void_ty,
            field_expr(&ids, path_expr(&ids, self_def, builder_ty), s_htree, int_ty),
            field_expr(&ids, path_expr(&ids, info_def, unit_ty), s_tree_idx, int_ty),
        ),
        assign_stmt(
            &ids,
            void_ty,
            field_expr(&ids, path_expr(&ids, self_def, builder_ty), s_other, int_ty),
            field_expr(&ids, path_expr(&ids, info_def, unit_ty), s_tree_idx, int_ty),
        ),
    ];

    let method = simple_method(
        &ids,
        s_select,
        vec![
            param(self_def, s_self, builder_ty, HirParamMode::Mut),
            param(uid_def, s_uid, int_ty, HirParamMode::Owned),
        ],
        void_ty,
        stmts,
        None,
    );
    let hir = module_with(vec![
        struct_item(
            &ids,
            unit_def,
            s_unit,
            vec![field_decl(&ids, s_tree_idx, int_ty, false)],
            vec![],
        ),
        struct_item(
            &ids,
            builder_def,
            s_builder,
            vec![
                field_decl(&ids, s_units, units_list_ty, true),
                field_decl(&ids, s_htree, int_ty, true),
                field_decl(&ids, s_other, int_ty, true),
            ],
            vec![method],
        ),
    ]);

    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("disjoint sibling-field mutation must not fail with alias conflict");
    assert!(
        output.code.contains("let l_info: &Unit = &"),
        "expected native split-borrow for disjoint sibling-field write, got:\n{}",
        output.code
    );
}

#[test]
fn unmutated_projected_alias_clones_across_whole_root_mut_call() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);

    let bind_struct_def = ids.def();
    let bind_struct_ty = types.intern(Type::Struct(bind_struct_def));
    let bindings_list_ty = types.intern(Type::Array(bind_struct_ty));
    let writer_def = ids.def();
    let writer_ty = types.intern(Type::Struct(writer_def));

    let s_binding = interner.intern("Binding");
    let s_value = interner.intern("value");
    let s_writer = interner.intern("Writer");
    let s_bindings = interner.intern("bindings");
    let s_out = interner.intern("out");
    let s_lower = interner.intern("lower");
    let s_bind_stmt = interner.intern("bind_stmt");
    let s_self = interner.intern("ego");
    let s_v = interner.intern("v");
    let s_idx = interner.intern("idx");
    let s_bind = interner.intern("bind");

    let lower_v = ids.def();
    let lower = simple_method(
        &ids,
        s_lower,
        vec![param(lower_v, s_v, int_ty, HirParamMode::Owned)],
        void_ty,
        vec![assign_stmt(
            &ids,
            void_ty,
            field_expr(&ids, path_expr(&ids, writer_def, writer_ty), s_out, int_ty),
            path_expr(&ids, lower_v, int_ty),
        )],
        None,
    );

    let self_def = ids.def();
    let idx_def = ids.def();
    let bind_def = ids.def();
    let init = index_expr(
        &ids,
        field_expr(
            &ids,
            path_expr(&ids, self_def, writer_ty),
            s_bindings,
            bindings_list_ty,
        ),
        path_expr(&ids, idx_def, int_ty),
        bind_struct_ty,
    );
    let call_lower = HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(expr(
            &ids,
            void_ty,
            HirExpressionKind::MethodCall(
                Box::new(path_expr(&ids, self_def, writer_ty)),
                s_lower,
                Vec::new(),
                vec![HirCallArg {
                    name: None,
                    spread: false,
                    marker: None,
                    expr: field_expr(
                        &ids,
                        path_expr(&ids, bind_def, bind_struct_ty),
                        s_value,
                        int_ty,
                    ),
                    span: span(),
                }],
                None,
            ),
        )),
        span: span(),
    };
    let bind_stmt = simple_method(
        &ids,
        s_bind_stmt,
        vec![
            param(self_def, s_self, writer_ty, HirParamMode::Mut),
            param(idx_def, s_idx, int_ty, HirParamMode::Owned),
        ],
        void_ty,
        vec![
            local_stmt(&ids, bind_def, s_bind, bind_struct_ty, init),
            call_lower,
            assign_stmt(
                &ids,
                void_ty,
                field_expr(&ids, path_expr(&ids, self_def, writer_ty), s_out, int_ty),
                field_expr(
                    &ids,
                    path_expr(&ids, bind_def, bind_struct_ty),
                    s_value,
                    int_ty,
                ),
            ),
        ],
        None,
    );

    let hir = module_with(vec![
        struct_item(
            &ids,
            bind_struct_def,
            s_binding,
            vec![field_decl(&ids, s_value, int_ty, false)],
            vec![],
        ),
        struct_item(
            &ids,
            writer_def,
            s_writer,
            vec![
                field_decl(&ids, s_bindings, bindings_list_ty, false),
                field_decl(&ids, s_out, int_ty, true),
            ],
            vec![lower, bind_stmt],
        ),
    ]);

    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("unmutated projected index bind should clone across &mut self call");
    assert!(
        output.code.contains("let l_bind: Binding = "),
        "expected owned cloned local for unmutated projected bind, got:\n{}",
        output.code
    );
    assert!(
        output.code.contains(".cloned()"),
        "expected index read to clone element, got:\n{}",
        output.code
    );
}

#[test]
fn earlier_mutable_field_alias_prevents_projected_clone() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);

    let bind_struct_def = ids.def();
    let bind_struct_ty = types.intern(Type::Struct(bind_struct_def));
    let bindings_list_ty = types.intern(Type::Array(bind_struct_ty));
    let writer_def = ids.def();
    let writer_ty = types.intern(Type::Struct(writer_def));

    let s_binding = interner.intern("Binding");
    let s_value = interner.intern("value");
    let s_writer = interner.intern("Writer");
    let s_bindings = interner.intern("bindings");
    let s_out = interner.intern("out");
    let s_lower = interner.intern("lower");
    let s_bind_stmt = interner.intern("bind_stmt");
    let s_self = interner.intern("ego");
    let s_v = interner.intern("v");
    let s_idx = interner.intern("idx");
    let s_bind = interner.intern("bind");

    let lower_v = ids.def();
    let lower = simple_method(
        &ids,
        s_lower,
        vec![param(lower_v, s_v, int_ty, HirParamMode::Owned)],
        void_ty,
        vec![assign_stmt(
            &ids,
            void_ty,
            field_expr(&ids, path_expr(&ids, writer_def, writer_ty), s_out, int_ty),
            path_expr(&ids, lower_v, int_ty),
        )],
        None,
    );

    let self_def = ids.def();
    let idx_def = ids.def();
    let bind_def = ids.def();
    let view_def = ids.def();
    let s_view = interner.intern("view");
    let mut view = local_stmt(
        &ids,
        view_def,
        s_view,
        bindings_list_ty,
        field_expr(
            &ids,
            path_expr(&ids, self_def, writer_ty),
            s_bindings,
            bindings_list_ty,
        ),
    );
    if let HirStatementKind::Local(local) = &mut view.kind {
        local.mutable = true;
    }
    let init = index_expr(
        &ids,
        field_expr(
            &ids,
            path_expr(&ids, self_def, writer_ty),
            s_bindings,
            bindings_list_ty,
        ),
        path_expr(&ids, idx_def, int_ty),
        bind_struct_ty,
    );
    let call_lower = HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(expr(
            &ids,
            void_ty,
            HirExpressionKind::MethodCall(
                Box::new(path_expr(&ids, self_def, writer_ty)),
                s_lower,
                Vec::new(),
                vec![HirCallArg {
                    name: None,
                    spread: false,
                    marker: None,
                    expr: field_expr(
                        &ids,
                        path_expr(&ids, bind_def, bind_struct_ty),
                        s_value,
                        int_ty,
                    ),
                    span: span(),
                }],
                None,
            ),
        )),
        span: span(),
    };
    let bind_stmt = simple_method(
        &ids,
        s_bind_stmt,
        vec![
            param(self_def, s_self, writer_ty, HirParamMode::Mut),
            param(idx_def, s_idx, int_ty, HirParamMode::Owned),
        ],
        void_ty,
        vec![
            view,
            local_stmt(&ids, bind_def, s_bind, bind_struct_ty, init),
            assign_stmt(
                &ids,
                void_ty,
                field_expr(
                    &ids,
                    index_expr(
                        &ids,
                        path_expr(&ids, view_def, bindings_list_ty),
                        path_expr(&ids, idx_def, int_ty),
                        bind_struct_ty,
                    ),
                    s_value,
                    int_ty,
                ),
                expr(
                    &ids,
                    int_ty,
                    HirExpressionKind::Literal(HirLiteral::Int(99)),
                ),
            ),
            call_lower,
            assign_stmt(
                &ids,
                void_ty,
                field_expr(&ids, path_expr(&ids, self_def, writer_ty), s_out, int_ty),
                field_expr(
                    &ids,
                    path_expr(&ids, bind_def, bind_struct_ty),
                    s_value,
                    int_ty,
                ),
            ),
        ],
        None,
    );

    let hir = module_with(vec![
        struct_item(
            &ids,
            bind_struct_def,
            s_binding,
            vec![field_decl(&ids, s_value, int_ty, true)],
            vec![],
        ),
        struct_item(
            &ids,
            writer_def,
            s_writer,
            vec![
                field_decl(&ids, s_bindings, bindings_list_ty, true),
                field_decl(&ids, s_out, int_ty, true),
            ],
            vec![lower, bind_stmt],
        ),
    ]);

    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let err = codegen
        .generate(&hir, &types, &interner)
        .expect_err("mutation through earlier field alias must prevent cloning");
    assert!(
        err.args.iter().any(|arg| arg.name == "issue"
            && arg.value == "rust_projected_alias_conflict_unsupported_not_yet"),
        "unexpected diagnostic: {err:?}"
    );
    assert!(
        codegen.unsupported_alias_conflict(bind_def),
        "projected bind must not be cloned"
    );
}

#[test]
fn projected_alias_conflict_ends_before_projected_mutation() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);

    let bind_struct_def = ids.def();
    let bind_struct_ty = types.intern(Type::Struct(bind_struct_def));
    let bindings_list_ty = types.intern(Type::Array(bind_struct_ty));
    let writer_def = ids.def();
    let writer_ty = types.intern(Type::Struct(writer_def));

    let s_binding = interner.intern("Binding");
    let s_value = interner.intern("value");
    let s_writer = interner.intern("Writer");
    let s_bindings = interner.intern("bindings");
    let s_out = interner.intern("out");
    let s_lower = interner.intern("lower");
    let s_bind_stmt = interner.intern("bind_stmt");
    let s_self = interner.intern("ego");
    let s_v = interner.intern("v");
    let s_idx = interner.intern("idx");
    let s_bind = interner.intern("bind");

    let lower_v = ids.def();
    let lower = simple_method(
        &ids,
        s_lower,
        vec![param(lower_v, s_v, int_ty, HirParamMode::Owned)],
        void_ty,
        vec![assign_stmt(
            &ids,
            void_ty,
            field_expr(&ids, path_expr(&ids, writer_def, writer_ty), s_out, int_ty),
            path_expr(&ids, lower_v, int_ty),
        )],
        None,
    );

    let self_def = ids.def();
    let idx_def = ids.def();
    let bind_def = ids.def();
    let saved_def = ids.def();
    let s_saved = interner.intern("saved");
    let init = index_expr(
        &ids,
        field_expr(
            &ids,
            path_expr(&ids, self_def, writer_ty),
            s_bindings,
            bindings_list_ty,
        ),
        path_expr(&ids, idx_def, int_ty),
        bind_struct_ty,
    );
    let call_lower = HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(expr(
            &ids,
            void_ty,
            HirExpressionKind::MethodCall(
                Box::new(path_expr(&ids, self_def, writer_ty)),
                s_lower,
                Vec::new(),
                vec![HirCallArg {
                    name: None,
                    spread: false,
                    marker: None,
                    expr: field_expr(
                        &ids,
                        path_expr(&ids, bind_def, bind_struct_ty),
                        s_value,
                        int_ty,
                    ),
                    span: span(),
                }],
                None,
            ),
        )),
        span: span(),
    };
    let bind_stmt = simple_method(
        &ids,
        s_bind_stmt,
        vec![
            param(self_def, s_self, writer_ty, HirParamMode::Mut),
            param(idx_def, s_idx, int_ty, HirParamMode::Owned),
        ],
        void_ty,
        vec![
            local_stmt(&ids, bind_def, s_bind, bind_struct_ty, init),
            call_lower,
            local_stmt(
                &ids,
                saved_def,
                s_saved,
                int_ty,
                field_expr(
                    &ids,
                    path_expr(&ids, bind_def, bind_struct_ty),
                    s_value,
                    int_ty,
                ),
            ),
            assign_stmt(
                &ids,
                void_ty,
                field_expr(
                    &ids,
                    index_expr(
                        &ids,
                        field_expr(
                            &ids,
                            path_expr(&ids, self_def, writer_ty),
                            s_bindings,
                            bindings_list_ty,
                        ),
                        path_expr(&ids, idx_def, int_ty),
                        bind_struct_ty,
                    ),
                    s_value,
                    int_ty,
                ),
                path_expr(&ids, saved_def, int_ty),
            ),
        ],
        None,
    );

    let hir = module_with(vec![
        struct_item(
            &ids,
            bind_struct_def,
            s_binding,
            vec![field_decl(&ids, s_value, int_ty, true)],
            vec![],
        ),
        struct_item(
            &ids,
            writer_def,
            s_writer,
            vec![
                field_decl(&ids, s_bindings, bindings_list_ty, true),
                field_decl(&ids, s_out, int_ty, true),
            ],
            vec![lower, bind_stmt],
        ),
    ]);

    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("unmutated projected index bind should clone across &mut self call");
    assert!(
        output.code.contains("let l_bind: Binding = "),
        "expected owned cloned local for unmutated projected bind, got:\n{}",
        output.code
    );
    assert!(
        output.code.contains(".cloned()"),
        "expected index read to clone element, got:\n{}",
        output.code
    );
}

#[test]
fn unmutated_field_projected_alias_clones_across_whole_root_mut_call() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);

    let inner_def = ids.def();
    let inner_ty = types.intern(Type::Struct(inner_def));
    let writer_def = ids.def();
    let writer_ty = types.intern(Type::Struct(writer_def));

    let s_inner_ty = interner.intern("Inner");
    let s_v = interner.intern("v");
    let s_writer = interner.intern("Writer");
    let s_inner = interner.intern("inner");
    let s_out = interner.intern("out");
    let s_lower = interner.intern("lower");
    let s_run = interner.intern("run");
    let s_self = interner.intern("ego");
    let s_snap = interner.intern("snap");

    let lower_v = ids.def();
    let lower = simple_method(
        &ids,
        s_lower,
        vec![param(lower_v, s_v, int_ty, HirParamMode::Owned)],
        void_ty,
        vec![assign_stmt(
            &ids,
            void_ty,
            field_expr(&ids, path_expr(&ids, writer_def, writer_ty), s_out, int_ty),
            path_expr(&ids, lower_v, int_ty),
        )],
        None,
    );

    let self_def = ids.def();
    let snap_def = ids.def();
    let call_lower = HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(expr(
            &ids,
            void_ty,
            HirExpressionKind::MethodCall(
                Box::new(path_expr(&ids, self_def, writer_ty)),
                s_lower,
                Vec::new(),
                vec![HirCallArg {
                    name: None,
                    spread: false,
                    marker: None,
                    expr: field_expr(&ids, path_expr(&ids, snap_def, inner_ty), s_v, int_ty),
                    span: span(),
                }],
                None,
            ),
        )),
        span: span(),
    };
    let run = simple_method(
        &ids,
        s_run,
        vec![param(self_def, s_self, writer_ty, HirParamMode::Mut)],
        void_ty,
        vec![
            local_stmt(
                &ids,
                snap_def,
                s_snap,
                inner_ty,
                field_expr(
                    &ids,
                    path_expr(&ids, self_def, writer_ty),
                    s_inner,
                    inner_ty,
                ),
            ),
            call_lower,
            assign_stmt(
                &ids,
                void_ty,
                field_expr(&ids, path_expr(&ids, self_def, writer_ty), s_out, int_ty),
                field_expr(&ids, path_expr(&ids, snap_def, inner_ty), s_v, int_ty),
            ),
        ],
        None,
    );

    let hir = module_with(vec![
        struct_item(
            &ids,
            inner_def,
            s_inner_ty,
            vec![field_decl(&ids, s_v, int_ty, false)],
            vec![],
        ),
        struct_item(
            &ids,
            writer_def,
            s_writer,
            vec![
                field_decl(&ids, s_inner, inner_ty, false),
                field_decl(&ids, s_out, int_ty, true),
            ],
            vec![lower, run],
        ),
    ]);

    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("unmutated projected field bind should clone across &mut self call");
    assert!(
        output
            .code
            .contains("let l_snap: Inner = self.inner.clone();")
            || output
                .code
                .contains("let l_snap: Inner = (*p_ego).inner.clone();")
            || output
                .code
                .contains("let l_snap: Inner = p_ego.inner.clone();"),
        "expected cloned field initialization without moving out of receiver, got:\n{}",
        output.code
    );
    assert!(
        !output.code.contains(".clone().clone()"),
        "must not double-clone projected field, got:\n{}",
        output.code
    );
}

#[test]
fn projected_map_handle_allows_source_rebind_without_conflict() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let str_ty = types.primitive(Primitive::String);
    let void_ty = types.primitive(Primitive::Void);
    let map_ty = types.intern(Type::Map(str_ty, int_ty));

    let rt_def = ids.def();
    let rt_ty = types.intern(Type::Struct(rt_def));

    let s_routine = interner.intern("Routine");
    let s_hoisted = interner.intern("hoisted");
    let s_fn = interner.intern("save_and_restore");
    let s_rt = interner.intern("rt");
    let s_saved = interner.intern("saved");

    let rt_param = ids.def();
    let saved_def = ids.def();
    let func_def = ids.def();
    let func = simple_func(
        s_fn,
        vec![param(rt_param, s_rt, rt_ty, HirParamMode::Mut)],
        void_ty,
        vec![
            local_stmt(
                &ids,
                saved_def,
                s_saved,
                map_ty,
                field_expr(&ids, path_expr(&ids, rt_param, rt_ty), s_hoisted, map_ty),
            ),
            assign_stmt(
                &ids,
                void_ty,
                field_expr(&ids, path_expr(&ids, rt_param, rt_ty), s_hoisted, map_ty),
                expr(&ids, map_ty, HirExpressionKind::Empty),
            ),
            assign_stmt(
                &ids,
                void_ty,
                field_expr(&ids, path_expr(&ids, rt_param, rt_ty), s_hoisted, map_ty),
                path_expr(&ids, saved_def, map_ty),
            ),
        ],
        None,
    );

    let hir = module_with(vec![
        struct_item(
            &ids,
            rt_def,
            s_routine,
            vec![field_decl(&ids, s_hoisted, map_ty, true)],
            vec![],
        ),
        HirItem {
            annotations: Vec::new(),
            id: ids.hir(),
            def_id: func_def,
            kind: HirItemKind::Function(Box::new(func)),
            span: span(),
        },
    ]);

    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("owned map handle alias must not fail with projected alias conflict");
    assert!(
        output.code.contains("Rc<std::cell::RefCell<") && output.code.contains("let l_saved:"),
        "expected shared Rc<RefCell<...>> handle clone for saved map, got:\n{}",
        output.code
    );
}

#[test]
fn mutated_projected_field_still_refuses_alias_conflict() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);

    let item_def = ids.def();
    let item_ty = types.intern(Type::Struct(item_def));
    let items_list_ty = types.intern(Type::Array(item_ty));
    let holder_def = ids.def();
    let holder_ty = types.intern(Type::Struct(holder_def));

    let s_item = interner.intern("Item");
    let s_v = interner.intern("v");
    let s_holder = interner.intern("Holder");
    let s_items = interner.intern("items");
    let s_demo = interner.intern("demo");
    let s_h = interner.intern("h");
    let s_x = interner.intern("x");

    let h_param = ids.def();
    let x_def = ids.def();
    let zero = expr(&ids, int_ty, HirExpressionKind::Literal(HirLiteral::Int(0)));
    let ninety_nine = expr(
        &ids,
        int_ty,
        HirExpressionKind::Literal(HirLiteral::Int(99)),
    );
    let init = index_expr(
        &ids,
        field_expr(
            &ids,
            path_expr(&ids, h_param, holder_ty),
            s_items,
            items_list_ty,
        ),
        zero.clone(),
        item_ty,
    );
    let mutate_same_field = assign_stmt(
        &ids,
        void_ty,
        field_expr(
            &ids,
            index_expr(
                &ids,
                field_expr(
                    &ids,
                    path_expr(&ids, h_param, holder_ty),
                    s_items,
                    items_list_ty,
                ),
                zero,
                item_ty,
            ),
            s_v,
            int_ty,
        ),
        ninety_nine,
    );
    let tail = field_expr(&ids, path_expr(&ids, x_def, item_ty), s_v, int_ty);
    let func_def = ids.def();
    let func = simple_func(
        s_demo,
        vec![param(h_param, s_h, holder_ty, HirParamMode::Mut)],
        int_ty,
        vec![
            local_stmt(&ids, x_def, s_x, item_ty, init),
            mutate_same_field,
        ],
        Some(tail),
    );

    let hir = module_with(vec![
        struct_item(
            &ids,
            item_def,
            s_item,
            vec![field_decl(&ids, s_v, int_ty, true)],
            vec![],
        ),
        struct_item(
            &ids,
            holder_def,
            s_holder,
            vec![field_decl(&ids, s_items, items_list_ty, true)],
            vec![],
        ),
        HirItem {
            annotations: Vec::new(),
            id: ids.hir(),
            def_id: func_def,
            kind: HirItemKind::Function(Box::new(func)),
            span: span(),
        },
    ]);

    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let err = codegen
        .generate(&hir, &types, &interner)
        .expect_err("mutating the same projected field must still refuse alias conflict");
    assert!(
        err.args.iter().any(|arg| arg.name == "issue"
            && arg.value == "rust_projected_alias_conflict_unsupported_not_yet"),
        "expected rust_projected_alias_conflict_unsupported_not_yet, got: {err:?}"
    );
}

#[test]
fn projected_bind_clones_when_only_unrelated_method_mutates_field() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);

    let fn_decl_def = ids.def();
    let fn_decl_ty = types.intern(Type::Struct(fn_decl_def));
    let fn_decls_ty = types.intern(Type::Array(fn_decl_ty));
    let em_def = ids.def();
    let em_ty = types.intern(Type::Struct(em_def));

    let s_fn_decl = interner.intern("FnDecl");
    let s_val = interner.intern("val");
    let s_em = interner.intern("Emitter");
    let s_fn_decls = interner.intern("fn_decls");
    let s_out = interner.intern("out");
    let s_emit_wrapper = interner.intern("emit_wrapper");
    let s_mutate_decls = interner.intern("mutate_decls");
    let s_emit_all = interner.intern("emit_all");
    let s_self = interner.intern("ego");
    let s_v = interner.intern("v");
    let s_idx = interner.intern("idx");
    let s_fd = interner.intern("fd");

    let w_v = ids.def();
    let emit_wrapper = simple_method(
        &ids,
        s_emit_wrapper,
        vec![param(w_v, s_v, int_ty, HirParamMode::Owned)],
        void_ty,
        vec![assign_stmt(
            &ids,
            void_ty,
            field_expr(&ids, path_expr(&ids, em_def, em_ty), s_out, int_ty),
            path_expr(&ids, w_v, int_ty),
        )],
        None,
    );

    let mutate_decls = simple_method(
        &ids,
        s_mutate_decls,
        vec![],
        void_ty,
        vec![assign_stmt(
            &ids,
            void_ty,
            field_expr(
                &ids,
                index_expr(
                    &ids,
                    field_expr(
                        &ids,
                        path_expr(&ids, em_def, em_ty),
                        s_fn_decls,
                        fn_decls_ty,
                    ),
                    expr(&ids, int_ty, HirExpressionKind::Literal(HirLiteral::Int(0))),
                    fn_decl_ty,
                ),
                s_val,
                int_ty,
            ),
            expr(&ids, int_ty, HirExpressionKind::Literal(HirLiteral::Int(1))),
        )],
        None,
    );

    let self_def = ids.def();
    let idx_def = ids.def();
    let fd_def = ids.def();
    let init = index_expr(
        &ids,
        field_expr(
            &ids,
            path_expr(&ids, self_def, em_ty),
            s_fn_decls,
            fn_decls_ty,
        ),
        path_expr(&ids, idx_def, int_ty),
        fn_decl_ty,
    );
    let call_wrapper = HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(expr(
            &ids,
            void_ty,
            HirExpressionKind::MethodCall(
                Box::new(path_expr(&ids, self_def, em_ty)),
                s_emit_wrapper,
                Vec::new(),
                vec![HirCallArg {
                    name: None,
                    spread: false,
                    marker: None,
                    expr: field_expr(&ids, path_expr(&ids, fd_def, fn_decl_ty), s_val, int_ty),
                    span: span(),
                }],
                None,
            ),
        )),
        span: span(),
    };
    let emit_all = simple_method(
        &ids,
        s_emit_all,
        vec![
            param(self_def, s_self, em_ty, HirParamMode::Mut),
            param(idx_def, s_idx, int_ty, HirParamMode::Owned),
        ],
        void_ty,
        vec![
            local_stmt(&ids, fd_def, s_fd, fn_decl_ty, init),
            call_wrapper,
            assign_stmt(
                &ids,
                void_ty,
                field_expr(&ids, path_expr(&ids, self_def, em_ty), s_out, int_ty),
                field_expr(&ids, path_expr(&ids, fd_def, fn_decl_ty), s_val, int_ty),
            ),
        ],
        None,
    );

    let hir = module_with(vec![
        struct_item(
            &ids,
            fn_decl_def,
            s_fn_decl,
            vec![field_decl(&ids, s_val, int_ty, true)],
            vec![],
        ),
        struct_item(
            &ids,
            em_def,
            s_em,
            vec![
                field_decl(&ids, s_fn_decls, fn_decls_ty, true),
                field_decl(&ids, s_out, int_ty, true),
            ],
            vec![emit_wrapper, mutate_decls, emit_all],
        ),
    ]);

    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let output = codegen
        .generate(&hir, &types, &interner)
        .expect("mutation in an unrelated method must not poison projected clone");
    assert!(
        output.code.contains("let l_fd: FnDecl = "),
        "expected owned clone for fd across non-mutating self method, got:\n{}",
        output.code
    );
}

#[test]
fn transitive_callee_mutation_of_projected_field_still_refuses() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_ty = types.primitive(Primitive::Int);
    let void_ty = types.primitive(Primitive::Void);

    let item_def = ids.def();
    let item_ty = types.intern(Type::Struct(item_def));
    let items_ty = types.intern(Type::Array(item_ty));
    let holder_def = ids.def();
    let holder_ty = types.intern(Type::Struct(holder_def));

    let s_item = interner.intern("Item");
    let s_v = interner.intern("v");
    let s_holder = interner.intern("Holder");
    let s_items = interner.intern("items");
    let s_clobber = interner.intern("clobber");
    let s_helper = interner.intern("helper");
    let s_run = interner.intern("run");
    let s_self = interner.intern("ego");
    let s_x = interner.intern("x");

    let clobber = simple_method(
        &ids,
        s_clobber,
        vec![],
        void_ty,
        vec![assign_stmt(
            &ids,
            void_ty,
            field_expr(
                &ids,
                index_expr(
                    &ids,
                    field_expr(
                        &ids,
                        path_expr(&ids, holder_def, holder_ty),
                        s_items,
                        items_ty,
                    ),
                    expr(&ids, int_ty, HirExpressionKind::Literal(HirLiteral::Int(0))),
                    item_ty,
                ),
                s_v,
                int_ty,
            ),
            expr(
                &ids,
                int_ty,
                HirExpressionKind::Literal(HirLiteral::Int(99)),
            ),
        )],
        None,
    );
    let helper = simple_method(
        &ids,
        s_helper,
        vec![],
        void_ty,
        vec![HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Expr(expr(
                &ids,
                void_ty,
                HirExpressionKind::MethodCall(
                    Box::new(path_expr(&ids, holder_def, holder_ty)),
                    s_clobber,
                    Vec::new(),
                    Vec::new(),
                    None,
                ),
            )),
            span: span(),
        }],
        None,
    );

    let self_def = ids.def();
    let x_def = ids.def();
    let run = simple_method(
        &ids,
        s_run,
        vec![param(self_def, s_self, holder_ty, HirParamMode::Mut)],
        int_ty,
        vec![
            local_stmt(
                &ids,
                x_def,
                s_x,
                item_ty,
                index_expr(
                    &ids,
                    field_expr(
                        &ids,
                        path_expr(&ids, self_def, holder_ty),
                        s_items,
                        items_ty,
                    ),
                    expr(&ids, int_ty, HirExpressionKind::Literal(HirLiteral::Int(0))),
                    item_ty,
                ),
            ),
            HirStatement {
                id: ids.hir(),
                kind: HirStatementKind::Expr(expr(
                    &ids,
                    void_ty,
                    HirExpressionKind::MethodCall(
                        Box::new(path_expr(&ids, self_def, holder_ty)),
                        s_helper,
                        Vec::new(),
                        Vec::new(),
                        None,
                    ),
                )),
                span: span(),
            },
        ],
        Some(field_expr(
            &ids,
            path_expr(&ids, x_def, item_ty),
            s_v,
            int_ty,
        )),
    );

    let hir = module_with(vec![
        struct_item(
            &ids,
            item_def,
            s_item,
            vec![field_decl(&ids, s_v, int_ty, true)],
            vec![],
        ),
        struct_item(
            &ids,
            holder_def,
            s_holder,
            vec![field_decl(&ids, s_items, items_ty, true)],
            vec![clobber, helper, run],
        ),
    ]);

    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let err = codegen
        .generate(&hir, &types, &interner)
        .expect_err("transitive callee mutation of projected field must still refuse");
    assert!(
        err.args.iter().any(|arg| arg.name == "issue"
            && arg.value == "rust_projected_alias_conflict_unsupported_not_yet"),
        "expected rust_projected_alias_conflict_unsupported_not_yet, got: {err:?}"
    );
}

#[path = "list_cell_index_test.rs"]
mod list_cell_index_test;
