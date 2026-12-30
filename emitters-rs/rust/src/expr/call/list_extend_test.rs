use super::*;
use crate::expr::ExprEmitPolicy;
use crate::module::RustCodegen;
use radix_codegen_shared::{CodeWriter, Codegen};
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

fn mk_expr(ids: &Ids, ty: TypeId, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: ids.hir(),
        kind,
        ty: Some(ty),
        span: span(),
    }
}

fn path_expr(ids: &Ids, def: DefId, ty: TypeId) -> HirExpression {
    mk_expr(ids, ty, HirExpressionKind::Path(def))
}

fn field_expr(
    ids: &Ids,
    base: HirExpression,
    field: radix_lexer::Symbol,
    ty: TypeId,
) -> HirExpression {
    mk_expr(ids, ty, HirExpressionKind::Field(Box::new(base), field))
}

fn extend_call(
    ids: &Ids,
    interner: &mut Interner,
    void_ty: TypeId,
    receiver: HirExpression,
    source: HirExpression,
) -> HirStatement {
    let method = interner.intern(IntrinsicId::Extend.canonical_key());
    let call = mk_expr(
        ids,
        void_ty,
        HirExpressionKind::MethodCall(
            Box::new(receiver),
            method,
            Vec::new(),
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                expr: source,
                span: span(),
            }],
            None,
        ),
    );
    HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Expr(call),
        span: span(),
    }
}

fn let_local(
    ids: &Ids,
    def_id: DefId,
    name: radix_lexer::Symbol,
    ty: TypeId,
    mutable: bool,
    init: Option<HirExpression>,
) -> HirStatement {
    HirStatement {
        id: ids.hir(),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty: Some(ty),
            mutable,
            init,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: span(),
    }
}

fn param(def_id: DefId, name: radix_lexer::Symbol, ty: TypeId, mode: HirParamMode) -> HirParam {
    HirParam {
        def_id,
        name,
        ty,
        mode,
        optional: false,
        sponte: false,
        default: None,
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
    result: Option<HirExpression>,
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
            expr: result.map(Box::new),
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

fn simple_method(ids: &Ids, receiver: HirReceiver, func: HirFunction) -> HirMethod {
    HirMethod {
        def_id: ids.def(),
        func,
        annotations: Vec::new(),
        receiver,
        span: span(),
    }
}

fn empty_vec_expr(ids: &Ids, list_ty: TypeId) -> HirExpression {
    mk_expr(ids, list_ty, HirExpressionKind::Array(Vec::new()))
}

fn line_containing<'a>(code: &'a str, needle: &str) -> &'a str {
    code.lines()
        .find(|line| line.contains(needle))
        .unwrap_or_else(|| panic!("missing line containing `{needle}` in:\n{code}"))
        .trim()
        .trim_end_matches(';')
}

fn extract_fn_body_extend_line(code: &str, fn_name: &str) -> String {
    let marker = format!("fn {fn_name}(");
    let start = code
        .find(&marker)
        .unwrap_or_else(|| panic!("missing `{marker}` in:\n{code}"));
    let slice = &code[start..];
    line_containing(slice, ".extend(").to_owned()
}

fn assert_direct_extend(stmt: &str, label: &str) {
    assert!(stmt.contains(".extend("), "{label}: {stmt}");
    assert!(stmt.contains(".iter().cloned()"), "{label}: {stmt}");
    assert!(
        !stmt.contains(": Vec<_>"),
        "{label} must not allocate temporary Vec: {stmt}"
    );
    assert!(
        !stmt.contains(".collect()"),
        "{label} must not collect into temporary Vec: {stmt}"
    );
}

fn assert_snapshot_extend(stmt: &str, label: &str) {
    assert!(
        stmt.contains(": Vec<_> = "),
        "{label} must snapshot into Vec<_>: {stmt}"
    );
    assert!(
        stmt.contains(".iter().cloned().collect(); "),
        "{label} must collect snapshot before extend: {stmt}"
    );
    assert!(stmt.contains(".extend("), "{label}: {stmt}");
}

#[test]
fn list_extend_disjoint_and_snapshot_semantics() {
    let ids = Ids::new();
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let void_ty = types.primitive(Primitive::Void);
    let int_ty = types.primitive(Primitive::Int);
    let byte_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U8);
    let list_int = types.intern(Type::Array(int_ty));
    let nested_list = types.intern(Type::Array(list_int));
    let list_byte = types.intern(Type::Array(byte_ty));
    let cap8 = types.intern_index(radix_types::IndexExpr::Literal(8));
    let bounded_bytes = types.intern(Type::BoundedBytes { capacity: cap8 });
    let deque_def = ids.def();
    let deque_ty = types.intern(Type::Struct(deque_def));
    let f_head = interner.intern("head");
    let f_tail = interner.intern("tail");
    let f_buf = interner.intern("buf");

    let proj_alias_def = ids.def();
    let alias_carrier_def = ids.def();
    let captured_out_def = ids.def();
    let rebound_alias_def = ids.def();
    let mut items = vec![HirItem {
        annotations: Vec::new(),
        id: ids.hir(),
        def_id: deque_def,
        kind: HirItemKind::Struct(HirStruct {
            name: interner.intern("Deque"),
            type_params: Vec::new(),
            fields: vec![
                field_decl(&ids, f_head, nested_list, true),
                field_decl(&ids, f_tail, nested_list, true),
                field_decl(&ids, f_buf, bounded_bytes, false),
            ],
            methods: vec![
                // Direct: fresh local extended from `self.tail` (Deque.to_list shape).
                {
                    let out_def = ids.def();
                    let out_name = interner.intern("out");
                    let func = simple_func(
                        interner.intern("direct_from_field"),
                        Vec::new(),
                        nested_list,
                        vec![
                            let_local(
                                &ids,
                                out_def,
                                out_name,
                                nested_list,
                                true,
                                Some(empty_vec_expr(&ids, nested_list)),
                            ),
                            extend_call(
                                &ids,
                                &mut interner,
                                void_ty,
                                path_expr(&ids, out_def, nested_list),
                                field_expr(
                                    &ids,
                                    path_expr(&ids, deque_def, deque_ty),
                                    f_tail,
                                    nested_list,
                                ),
                            ),
                        ],
                        Some(path_expr(&ids, out_def, nested_list)),
                    );
                    simple_method(&ids, HirReceiver::Ref, func)
                },
                // Direct: fresh local extended from `self.buf` (BoundedBytes field).
                {
                    let out_def = ids.def();
                    let out_name = interner.intern("out");
                    let func = simple_func(
                        interner.intern("direct_from_bounded_bytes_field"),
                        Vec::new(),
                        list_byte,
                        vec![
                            let_local(
                                &ids,
                                out_def,
                                out_name,
                                list_byte,
                                true,
                                Some(empty_vec_expr(&ids, list_byte)),
                            ),
                            extend_call(
                                &ids,
                                &mut interner,
                                void_ty,
                                path_expr(&ids, out_def, list_byte),
                                field_expr(
                                    &ids,
                                    path_expr(&ids, deque_def, deque_ty),
                                    f_buf,
                                    bounded_bytes,
                                ),
                            ),
                        ],
                        Some(path_expr(&ids, out_def, list_byte)),
                    );
                    simple_method(&ids, HirReceiver::Ref, func)
                },
                // Direct: distinct fields on the same plain root (`self.head.extend(self.tail)`).
                simple_method(
                    &ids,
                    HirReceiver::MutRef,
                    simple_func(
                        interner.intern("direct_disjoint_self_fields"),
                        Vec::new(),
                        void_ty,
                        vec![extend_call(
                            &ids,
                            &mut interner,
                            void_ty,
                            field_expr(
                                &ids,
                                path_expr(&ids, deque_def, deque_ty),
                                f_head,
                                nested_list,
                            ),
                            field_expr(
                                &ids,
                                path_expr(&ids, deque_def, deque_ty),
                                f_tail,
                                nested_list,
                            ),
                        )],
                        None,
                    ),
                ),
                // Snapshot: same field self-extension (`self.tail.extend(self.tail)`).
                simple_method(
                    &ids,
                    HirReceiver::MutRef,
                    simple_func(
                        interner.intern("snap_self_field"),
                        Vec::new(),
                        void_ty,
                        vec![extend_call(
                            &ids,
                            &mut interner,
                            void_ty,
                            field_expr(
                                &ids,
                                path_expr(&ids, deque_def, deque_ty),
                                f_tail,
                                nested_list,
                            ),
                            field_expr(
                                &ids,
                                path_expr(&ids, deque_def, deque_ty),
                                f_tail,
                                nested_list,
                            ),
                        )],
                        None,
                    ),
                ),
                // Snapshot: projected alias source (`alias <- self.tail; out.extend(alias)`).
                {
                    let alias_def = proj_alias_def;
                    let out_def = ids.def();
                    let func = simple_func(
                        interner.intern("snap_projected_alias"),
                        Vec::new(),
                        nested_list,
                        vec![
                            let_local(
                                &ids,
                                alias_def,
                                interner.intern("alias"),
                                nested_list,
                                false,
                                Some(field_expr(
                                    &ids,
                                    path_expr(&ids, deque_def, deque_ty),
                                    f_tail,
                                    nested_list,
                                )),
                            ),
                            let_local(
                                &ids,
                                out_def,
                                interner.intern("out"),
                                nested_list,
                                true,
                                Some(empty_vec_expr(&ids, nested_list)),
                            ),
                            extend_call(
                                &ids,
                                &mut interner,
                                void_ty,
                                path_expr(&ids, out_def, nested_list),
                                path_expr(&ids, alias_def, nested_list),
                            ),
                        ],
                        Some(path_expr(&ids, out_def, nested_list)),
                    );
                    simple_method(&ids, HirReceiver::Ref, func)
                },
            ],
            implements: Vec::new(),
        }),
        span: span(),
    }];

    // Direct: two distinct fresh locals.
    {
        let dst = ids.def();
        let src = ids.def();
        items.push(HirItem {
            annotations: Vec::new(),
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Function(Box::new(simple_func(
                interner.intern("direct_distinct_locals"),
                Vec::new(),
                nested_list,
                vec![
                    let_local(
                        &ids,
                        dst,
                        interner.intern("dst"),
                        nested_list,
                        true,
                        Some(empty_vec_expr(&ids, nested_list)),
                    ),
                    let_local(
                        &ids,
                        src,
                        interner.intern("src"),
                        nested_list,
                        false,
                        Some(empty_vec_expr(&ids, nested_list)),
                    ),
                    extend_call(
                        &ids,
                        &mut interner,
                        void_ty,
                        path_expr(&ids, dst, nested_list),
                        path_expr(&ids, src, nested_list),
                    ),
                ],
                Some(path_expr(&ids, dst, nested_list)),
            ))),
            span: span(),
        });
    }

    // Snapshot: self-extension (`xs.extend(xs)`).
    {
        let xs = ids.def();
        items.push(HirItem {
            annotations: Vec::new(),
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Function(Box::new(simple_func(
                interner.intern("snap_self_local"),
                vec![param(
                    xs,
                    interner.intern("xs"),
                    nested_list,
                    HirParamMode::Mut,
                )],
                void_ty,
                vec![extend_call(
                    &ids,
                    &mut interner,
                    void_ty,
                    path_expr(&ids, xs, nested_list),
                    path_expr(&ids, xs, nested_list),
                )],
                None,
            ))),
            span: span(),
        });
    }

    // Snapshot: parameter extended from parameter.
    {
        let dst = ids.def();
        let src = ids.def();
        items.push(HirItem {
            annotations: Vec::new(),
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Function(Box::new(simple_func(
                interner.intern("snap_two_params"),
                vec![
                    param(dst, interner.intern("dst"), nested_list, HirParamMode::Mut),
                    param(src, interner.intern("src"), nested_list, HirParamMode::Ref),
                ],
                void_ty,
                vec![extend_call(
                    &ids,
                    &mut interner,
                    void_ty,
                    path_expr(&ids, dst, nested_list),
                    path_expr(&ids, src, nested_list),
                )],
                None,
            ))),
            span: span(),
        });
    }

    // Snapshot: fresh local extended from bare parameter.
    {
        let src = ids.def();
        let out = ids.def();
        items.push(HirItem {
            annotations: Vec::new(),
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Function(Box::new(simple_func(
                interner.intern("snap_local_from_param"),
                vec![param(
                    src,
                    interner.intern("src"),
                    nested_list,
                    HirParamMode::Ref,
                )],
                nested_list,
                vec![
                    let_local(
                        &ids,
                        out,
                        interner.intern("out"),
                        nested_list,
                        true,
                        Some(empty_vec_expr(&ids, nested_list)),
                    ),
                    extend_call(
                        &ids,
                        &mut interner,
                        void_ty,
                        path_expr(&ids, out, nested_list),
                        path_expr(&ids, src, nested_list),
                    ),
                ],
                Some(path_expr(&ids, out, nested_list)),
            ))),
            span: span(),
        });
    }

    // Snapshot: alias carrier (`alias <- xs; xs.extend(alias)`).
    {
        let xs = ids.def();
        let alias = alias_carrier_def;
        items.push(HirItem {
            annotations: Vec::new(),
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Function(Box::new(simple_func(
                interner.intern("snap_alias_source"),
                Vec::new(),
                nested_list,
                vec![
                    let_local(
                        &ids,
                        xs,
                        interner.intern("xs"),
                        nested_list,
                        true,
                        Some(empty_vec_expr(&ids, nested_list)),
                    ),
                    let_local(
                        &ids,
                        alias,
                        interner.intern("alias"),
                        nested_list,
                        false,
                        Some(path_expr(&ids, xs, nested_list)),
                    ),
                    extend_call(
                        &ids,
                        &mut interner,
                        void_ty,
                        path_expr(&ids, xs, nested_list),
                        path_expr(&ids, alias, nested_list),
                    ),
                ],
                Some(path_expr(&ids, xs, nested_list)),
            ))),
            span: span(),
        });
    }

    // Snapshot: shared capture (`out` captured mutably by a closure).
    {
        let out = captured_out_def;
        let src = ids.def();
        let closure_ty = types.function(radix_types::FuncSig {
            type_params: Vec::new(),
            params: Vec::new(),
            ret: void_ty,
            err: None,
            is_async: false,
            is_generator: false,
            is_capturing: true,
            is_pure: false,
            is_readonly: false,
            is_static: false,
        });
        let assign_expr = mk_expr(
            &ids,
            void_ty,
            HirExpressionKind::Assign(
                Box::new(path_expr(&ids, out, nested_list)),
                Box::new(empty_vec_expr(&ids, nested_list)),
            ),
        );
        let closure = mk_expr(
            &ids,
            closure_ty,
            HirExpressionKind::Closure(Vec::new(), Some(void_ty), None, Box::new(assign_expr)),
        );
        let closure_def = ids.def();
        items.push(HirItem {
            annotations: Vec::new(),
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Function(Box::new(simple_func(
                interner.intern("snap_shared_capture"),
                Vec::new(),
                nested_list,
                vec![
                    let_local(
                        &ids,
                        out,
                        interner.intern("out"),
                        nested_list,
                        true,
                        Some(empty_vec_expr(&ids, nested_list)),
                    ),
                    let_local(
                        &ids,
                        src,
                        interner.intern("src"),
                        nested_list,
                        false,
                        Some(empty_vec_expr(&ids, nested_list)),
                    ),
                    let_local(
                        &ids,
                        closure_def,
                        interner.intern("f"),
                        closure_ty,
                        false,
                        Some(closure),
                    ),
                    extend_call(
                        &ids,
                        &mut interner,
                        void_ty,
                        path_expr(&ids, out, nested_list),
                        path_expr(&ids, src, nested_list),
                    ),
                ],
                Some(path_expr(&ids, out, nested_list)),
            ))),
            span: span(),
        });
    }

    // Snapshot: rebound alias cell (`alias <- a; alias <- b; alias.extend(other)`).
    {
        let a = ids.def();
        let b = ids.def();
        let alias = rebound_alias_def;
        let other = ids.def();
        let rebind = HirStatement {
            id: ids.hir(),
            kind: HirStatementKind::Expr(mk_expr(
                &ids,
                void_ty,
                HirExpressionKind::Assign(
                    Box::new(path_expr(&ids, alias, nested_list)),
                    Box::new(path_expr(&ids, b, nested_list)),
                ),
            )),
            span: span(),
        };
        items.push(HirItem {
            annotations: Vec::new(),
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Function(Box::new(simple_func(
                interner.intern("snap_rebound_alias_cell"),
                Vec::new(),
                nested_list,
                vec![
                    let_local(
                        &ids,
                        a,
                        interner.intern("a"),
                        nested_list,
                        true,
                        Some(empty_vec_expr(&ids, nested_list)),
                    ),
                    let_local(
                        &ids,
                        b,
                        interner.intern("b"),
                        nested_list,
                        true,
                        Some(empty_vec_expr(&ids, nested_list)),
                    ),
                    let_local(
                        &ids,
                        other,
                        interner.intern("other"),
                        nested_list,
                        false,
                        Some(empty_vec_expr(&ids, nested_list)),
                    ),
                    let_local(
                        &ids,
                        alias,
                        interner.intern("alias"),
                        nested_list,
                        true,
                        Some(path_expr(&ids, a, nested_list)),
                    ),
                    rebind,
                    extend_call(
                        &ids,
                        &mut interner,
                        void_ty,
                        path_expr(&ids, alias, nested_list),
                        path_expr(&ids, other, nested_list),
                    ),
                ],
                Some(path_expr(&ids, alias, nested_list)),
            ))),
            span: span(),
        });
    }

    // Snapshot: bounded bytes on snapshot path keeps `.as_bytes()`.
    {
        let dst = ids.def();
        let src = ids.def();
        items.push(HirItem {
            annotations: Vec::new(),
            id: ids.hir(),
            def_id: ids.def(),
            kind: HirItemKind::Function(Box::new(simple_func(
                interner.intern("snap_bounded_bytes_param"),
                vec![
                    param(dst, interner.intern("dst"), list_byte, HirParamMode::Mut),
                    param(
                        src,
                        interner.intern("src"),
                        bounded_bytes,
                        HirParamMode::Ref,
                    ),
                ],
                void_ty,
                vec![extend_call(
                    &ids,
                    &mut interner,
                    void_ty,
                    path_expr(&ids, dst, list_byte),
                    path_expr(&ids, src, bounded_bytes),
                )],
                None,
            ))),
            span: span(),
        });
    }

    let hir = HirModule {
        items,
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
    let code = codegen.generate(&hir, &types, &interner).unwrap().code;
    assert!(
        codegen.alias_bind_has_projected_source(proj_alias_def),
        "expected projected alias bind for snap_projected_alias"
    );
    assert!(
        codegen.alias_bind_root(alias_carrier_def) != alias_carrier_def,
        "expected alias carrier for snap_alias_source"
    );
    assert!(
        codegen.shared_capture(captured_out_def).is_some(),
        "expected shared capture for snap_shared_capture"
    );
    assert!(
        codegen.is_rebound_alias_cell(rebound_alias_def),
        "expected rebound alias cell for snap_rebound_alias_cell"
    );

    let direct_field = extract_fn_body_extend_line(&code, "direct_from_field");
    let direct_bytes = extract_fn_body_extend_line(&code, "direct_from_bounded_bytes_field");
    let direct_disjoint_fields = extract_fn_body_extend_line(&code, "direct_disjoint_self_fields");
    let direct_locals = extract_fn_body_extend_line(&code, "direct_distinct_locals");

    assert_direct_extend(&direct_field, "direct_from_field");
    assert_direct_extend(&direct_bytes, "direct_from_bounded_bytes_field");
    assert!(
        direct_bytes.contains(".as_bytes().iter().cloned()"),
        "direct bounded bytes must read initialized prefix: {direct_bytes}"
    );
    assert_direct_extend(&direct_disjoint_fields, "direct_disjoint_self_fields");
    assert_direct_extend(&direct_locals, "direct_distinct_locals");

    let snap_self_field = extract_fn_body_extend_line(&code, "snap_self_field");
    let snap_projected = extract_fn_body_extend_line(&code, "snap_projected_alias");
    let snap_self = extract_fn_body_extend_line(&code, "snap_self_local");
    let snap_params = extract_fn_body_extend_line(&code, "snap_two_params");
    let snap_local_param = extract_fn_body_extend_line(&code, "snap_local_from_param");
    let snap_alias = extract_fn_body_extend_line(&code, "snap_alias_source");
    let snap_capture = extract_fn_body_extend_line(&code, "snap_shared_capture");
    let snap_rebound = extract_fn_body_extend_line(&code, "snap_rebound_alias_cell");
    let snap_bytes = extract_fn_body_extend_line(&code, "snap_bounded_bytes_param");

    assert_snapshot_extend(&snap_self_field, "snap_self_field");
    assert_snapshot_extend(&snap_projected, "snap_projected_alias");
    assert_snapshot_extend(&snap_self, "snap_self_local");
    assert_snapshot_extend(&snap_params, "snap_two_params");
    assert_snapshot_extend(&snap_local_param, "snap_local_from_param");
    assert_snapshot_extend(&snap_alias, "snap_alias_source");
    assert_snapshot_extend(&snap_capture, "snap_shared_capture");
    assert_snapshot_extend(&snap_rebound, "snap_rebound_alias_cell");
    assert_snapshot_extend(&snap_bytes, "snap_bounded_bytes_param");
    assert!(
        snap_bytes.contains(".as_bytes().iter().cloned().collect()"),
        "snapshot bounded bytes must read initialized prefix: {snap_bytes}"
    );

    // Emit one expression with overridden operands to verify single evaluation
    // and source-before-destination ordering on the snapshot path.
    let eval_stmt = {
        let codegen = RustCodegen::new_with_types(&hir, &interner, &types);
        let mut writer = CodeWriter::new();
        let mut emitter = ExprEmitter::new(
            &codegen,
            &types,
            &mut writer,
            ExprEmitPolicy::new(false, false, false),
        );
        let dst_expr = mk_expr(
            &ids,
            nested_list,
            HirExpressionKind::Literal(HirLiteral::Int(1)),
        );
        let src_expr = mk_expr(
            &ids,
            nested_list,
            HirExpressionKind::Literal(HirLiteral::Int(2)),
        );
        emitter
            .expr_overrides
            .push((dst_expr.id, "take_dst()".to_owned()));
        emitter
            .expr_overrides
            .push((src_expr.id, "take_src()".to_owned()));
        let entry = intrinsics::lookup_method(
            intrinsics::IntrinsicReceiver::List,
            IntrinsicId::Extend.canonical_key(),
            1,
        )
        .expect("extend catalog row");
        let args = [HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: src_expr,
            span: span(),
        }];
        assert!(
            generate_list_method(
                &mut emitter,
                &dst_expr,
                entry,
                list_int,
                &args,
                Some(void_ty),
                false,
                false,
            )
            .unwrap()
        );
        writer.finish()
    };
    assert_snapshot_extend(&eval_stmt, "overridden_eval_order");
    assert_eq!(eval_stmt.matches("take_src()").count(), 1, "{eval_stmt}");
    assert_eq!(eval_stmt.matches("take_dst()").count(), 1, "{eval_stmt}");
    assert!(
        eval_stmt.find("take_src()") < eval_stmt.find("take_dst()"),
        "{eval_stmt}"
    );

    // Execute the actual emitted statements in a runtime-free Rust harness.
    let harness = format!(
        r#"
struct BoundedBytes {{
    data: [u8; 8],
    len: usize,
}}
impl BoundedBytes {{
    fn as_bytes(&self) -> &[u8] {{
        &self.data[..self.len]
    }}
}}
struct Deque {{
    head: Vec<Vec<i64>>,
    tail: Vec<Vec<i64>>,
    buf: BoundedBytes,
}}
impl Deque {{
    fn run_direct_field(&self) -> Vec<Vec<i64>> {{
        let mut l_out: Vec<Vec<i64>> = vec![vec![1], vec![2]];
        {direct_field};
        l_out
    }}
    fn run_direct_bytes(&self) -> Vec<u8> {{
        let mut l_out: Vec<u8> = vec![9];
        {direct_bytes};
        l_out
    }}
    fn run_direct_disjoint_fields(&mut self) {{
        {direct_disjoint_fields};
    }}
    fn run_snap_self_field(&mut self) {{
        {snap_self_field};
    }}
}}
fn run_snap_self(p_xs: &mut Vec<Vec<i64>>) {{
    {snap_self};
}}
fn run_snap_bytes(p_dst: &mut Vec<u8>, p_src: &BoundedBytes) {{
    {snap_bytes};
}}
fn run_eval_order() -> (Vec<Vec<i64>>, Vec<&'static str>) {{
    let dst = std::cell::RefCell::new(vec![vec![10]]);
    let src = vec![vec![20], vec![30]];
    let events = std::cell::RefCell::new(Vec::new());
    let take_src = || {{
        events.borrow_mut().push("src");
        src.clone()
    }};
    let take_dst = || {{
        events.borrow_mut().push("dst");
        dst.borrow_mut()
    }};
    {eval_stmt};
    (dst.into_inner(), events.into_inner())
}}
fn main() {{
    let mut dq = Deque {{
        head: vec![vec![1]],
        tail: vec![vec![3], vec![4]],
        buf: BoundedBytes {{
            data: [10, 20, 30, 0xFF, 0xEE, 0xDD, 0xCC, 0xBB],
            len: 3,
        }},
    }};

    // Direct field extend: ordering + cloned-element isolation.
    let mut out = dq.run_direct_field();
    assert_eq!(out, vec![vec![1], vec![2], vec![3], vec![4]]);
    out[2].push(77);
    dq.tail[0].push(99);
    assert_eq!(out[2], vec![3, 77]);
    assert_eq!(dq.tail[0], vec![3, 99]);

    // Direct bounded bytes extend: only initialized prefix appended.
    assert_eq!(dq.run_direct_bytes(), vec![9, 10, 20, 30]);

    // Direct disjoint fields on same root: ordering + isolation.
    dq.tail = vec![vec![5], vec![6]];
    dq.run_direct_disjoint_fields();
    assert_eq!(dq.head, vec![vec![1], vec![5], vec![6]]);
    dq.head[1].push(42);
    assert_eq!(dq.tail[0], vec![5]);

    // Snapshot self-extension on field and local: ordering + isolation.
    dq.tail = vec![vec![7], vec![8]];
    dq.run_snap_self_field();
    assert_eq!(dq.tail, vec![vec![7], vec![8], vec![7], vec![8]]);
    dq.tail[0].push(11);
    assert_eq!(dq.tail[2], vec![7]);

    let mut xs = vec![vec![1], vec![2]];
    run_snap_self(&mut xs);
    assert_eq!(xs, vec![vec![1], vec![2], vec![1], vec![2]]);
    xs[0].push(88);
    assert_eq!(xs[2], vec![1]);

    // Snapshot bounded bytes: only initialized prefix appended.
    let mut dst_bytes = vec![1];
    run_snap_bytes(&mut dst_bytes, &dq.buf);
    assert_eq!(dst_bytes, vec![1, 10, 20, 30]);

    // Snapshot single evaluation and operand order (src before dst).
    let (ordered, events) = run_eval_order();
    assert_eq!(ordered, vec![vec![10], vec![20], vec![30]]);
    assert_eq!(events, vec!["src", "dst"]);
}}
"#
    );
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("list_extend_probe.rs");
    let binary = dir.path().join("list_extend_probe");
    std::fs::write(&input, harness).unwrap();
    let compile = std::process::Command::new("rustc")
        .args(["--edition=2024", "-Awarnings"])
        .arg(&input)
        .arg("-o")
        .arg(&binary)
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "rustc failed:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = std::process::Command::new(binary).output().unwrap();
    assert!(
        run.status.success(),
        "harness failed:\n{}",
        String::from_utf8_lossy(&run.stderr)
    );
}
