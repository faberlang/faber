use super::*;
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirLocal, HirLocalSize, HirModule,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_types::{DefId, FuncSig, ParamType, Primitive, SemanticParamMode, TypeTable};

fn expr(id: u32, kind: HirExpressionKind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::new(0, 0),
    }
}

fn empty_codegen(
    types: &'static TypeTable,
    interner: &'static Interner,
    f_sym: Symbol,
    xs_sym: Symbol,
) -> SwiftCodegen<'static> {
    let module = Box::leak(Box::new(HirModule {
        items: vec![],
        entry: Some(HirBlock {
            discipline: Default::default(),
            statements: vec![
                HirStatement {
                    id: HirId(2),
                    kind: HirStatementKind::Local(HirLocal {
                        def_id: DefId(10),
                        name: f_sym,
                        ty: None,
                        init: None,
                        mutable: true,
                        is_await: false,
                        runtime_provided: false,
                        await_store: None,
                        size: HirLocalSize::None,
                    }),
                    span: Span::new(0, 0),
                },
                HirStatement {
                    id: HirId(3),
                    kind: HirStatementKind::Local(HirLocal {
                        def_id: DefId(11),
                        name: xs_sym,
                        ty: None,
                        init: None,
                        mutable: true,
                        is_await: false,
                        runtime_provided: false,
                        await_store: None,
                        size: HirLocalSize::None,
                    }),
                    span: Span::new(0, 0),
                },
            ],
            expr: None,
            breakable: None,
            end: None,
            span: Span::new(0, 0),
        }),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }));
    SwiftCodegen::new(module, types, interner)
}

fn mut_func_sig(list_ty: TypeId, int_ty: TypeId) -> FuncSig {
    FuncSig {
        type_params: vec![],
        params: vec![ParamType {
            ty: list_ty,
            mode: SemanticParamMode::MutRef,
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
    }
}

#[test]
fn optional_call_with_mut_param_emits_inout_ampersand_and_captures_receiver() {
    let mut interner = Interner::new();
    let f_sym = interner.intern("f");
    let xs_sym = interner.intern("xs");
    let interner: &'static Interner = Box::leak(Box::new(interner));

    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let list_ty = table.array(int_ty);
    let fn_ty = table.function(mut_func_sig(list_ty, int_ty));
    let opt_fn_ty = table.option(fn_ty);
    let opt_int_ty = table.option(int_ty);
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let codegen = empty_codegen(table, interner, f_sym, xs_sym);
    let call = expr(
        10,
        HirExpressionKind::OptionalChain(
            Box::new(expr(11, HirExpressionKind::Path(DefId(10)), opt_fn_ty)),
            HirOptionalChainKind::Call(vec![HirCallArg {
                name: None,
                expr: expr(12, HirExpressionKind::Path(DefId(11)), list_ty),
                spread: false,
                marker: None,
                span: Span::new(0, 0),
            }]),
        ),
        opt_int_ty,
    );

    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &call, &mut writer).expect("optional call emits");
    assert_eq!(
        writer.finish(),
        "({ let _fabrecv = l_f; return _fabrecv?(&l_xs) })()"
    );
}

#[test]
fn non_null_call_with_mut_param_emits_inout_ampersand() {
    let mut interner = Interner::new();
    let f_sym = interner.intern("f");
    let xs_sym = interner.intern("xs");
    let interner: &'static Interner = Box::leak(Box::new(interner));

    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let list_ty = table.array(int_ty);
    let fn_ty = table.function(mut_func_sig(list_ty, int_ty));
    let opt_fn_ty = table.option(fn_ty);
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let codegen = empty_codegen(table, interner, f_sym, xs_sym);
    let call = expr(
        10,
        HirExpressionKind::NonNull(
            Box::new(expr(11, HirExpressionKind::Path(DefId(10)), opt_fn_ty)),
            HirNonNullKind::Call(vec![HirCallArg {
                name: None,
                expr: expr(12, HirExpressionKind::Path(DefId(11)), list_ty),
                spread: false,
                marker: None,
                span: Span::new(0, 0),
            }]),
        ),
        int_ty,
    );

    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &call, &mut writer).expect("non-null call emits");
    assert_eq!(writer.finish(), "l_f!(&l_xs)");
}

#[test]
fn optional_index_on_optional_array_captures_receiver_before_index() {
    let mut interner = Interner::new();
    let f_sym = interner.intern("f");
    let xs_sym = interner.intern("xs");
    let interner: &'static Interner = Box::leak(Box::new(interner));

    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let list_ty = table.array(int_ty);
    let opt_list_ty = table.option(list_ty);
    let opt_int_ty = table.option(int_ty);
    let fn_ty = table.function(FuncSig {
        type_params: vec![],
        params: vec![],
        ret: int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let codegen = empty_codegen(table, interner, f_sym, xs_sym);
    let idx_call = expr(
        12,
        HirExpressionKind::Call(
            Box::new(expr(13, HirExpressionKind::Path(DefId(10)), fn_ty)),
            vec![],
            vec![],
            None,
        ),
        int_ty,
    );
    let opt_index = expr(
        10,
        HirExpressionKind::OptionalChain(
            Box::new(expr(11, HirExpressionKind::Path(DefId(11)), opt_list_ty)),
            HirOptionalChainKind::Index(Box::new(idx_call)),
        ),
        opt_int_ty,
    );

    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &opt_index, &mut writer).expect("optional index emits");
    assert_eq!(
        writer.finish(),
        "({ let _fabrecv = l_xs; return _fabrecv == nil ? nil : ({ let _fabidx = l_f(); return _fabrecv!.indices.contains(_fabidx) ? _fabrecv![_fabidx] : nil })() })()"
    );
}

#[test]
fn optional_call_propagates_try_and_await_from_receiver_and_argument() {
    let mut interner = Interner::new();
    let f_sym = interner.intern("f");
    let xs_sym = interner.intern("xs");
    let helper_sym = interner.intern("helper");
    let interner: &'static Interner = Box::leak(Box::new(interner));

    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let text_ty = table.primitive(Primitive::String);
    let callee_ty = table.function(FuncSig {
        type_params: vec![],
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
    });
    let opt_callee_ty = table.option(callee_ty);
    let opt_int_ty = table.option(int_ty);
    let get_fn_ty = table.function(FuncSig {
        type_params: vec![],
        params: vec![],
        ret: opt_callee_ty,
        err: Some(text_ty),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let get_arg_ty = table.function(FuncSig {
        type_params: vec![],
        params: vec![],
        ret: int_ty,
        err: Some(text_ty),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let call = expr(
        10,
        HirExpressionKind::OptionalChain(
            Box::new(expr(
                11,
                HirExpressionKind::Call(
                    Box::new(expr(12, HirExpressionKind::Path(DefId(10)), get_fn_ty)),
                    vec![],
                    vec![],
                    None,
                ),
                opt_callee_ty,
            )),
            HirOptionalChainKind::Call(vec![HirCallArg {
                name: None,
                expr: expr(
                    13,
                    HirExpressionKind::Call(
                        Box::new(expr(15, HirExpressionKind::Path(DefId(11)), get_arg_ty)),
                        vec![],
                        vec![],
                        None,
                    ),
                    int_ty,
                ),
                spread: false,
                marker: None,
                span: Span::new(0, 0),
            }]),
        ),
        opt_int_ty,
    );

    let module = Box::leak(Box::new(HirModule {
        items: vec![radix_hir::HirItem {
            id: HirId(1),
            def_id: DefId(20),
            kind: radix_hir::HirItemKind::Function(Box::new(radix_hir::HirFunction {
                name: helper_sym,
                type_params: vec![],
                params: vec![],
                cli_args: None,
                ret_ty: Some(opt_int_ty),
                err_ty: Some(text_ty),
                body: Some(HirBlock {
                    discipline: Default::default(),
                    statements: vec![
                        HirStatement {
                            id: HirId(2),
                            kind: HirStatementKind::Local(HirLocal {
                                def_id: DefId(10),
                                name: f_sym,
                                ty: None,
                                init: None,
                                mutable: false,
                                is_await: false,
                                runtime_provided: false,
                                await_store: None,
                                size: HirLocalSize::None,
                            }),
                            span: Span::new(0, 0),
                        },
                        HirStatement {
                            id: HirId(3),
                            kind: HirStatementKind::Local(HirLocal {
                                def_id: DefId(11),
                                name: xs_sym,
                                ty: None,
                                init: None,
                                mutable: false,
                                is_await: false,
                                runtime_provided: false,
                                await_store: None,
                                size: HirLocalSize::None,
                            }),
                            span: Span::new(0, 0),
                        },
                        HirStatement {
                            id: HirId(4),
                            kind: HirStatementKind::Return(Some(call)),
                            span: Span::new(0, 0),
                        },
                    ],
                    expr: None,
                    breakable: None,
                    end: None,
                    span: Span::new(0, 0),
                }),
                is_generator: false,
                is_kernel: false,
                posture: radix_syntax::CallablePosture::AsyncFinite,
                is_async: true,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
            })),
            annotations: vec![],
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }));
    let codegen = SwiftCodegen::new(module, table, interner);
    let radix_hir::HirItemKind::Function(func) = &module.items[0].kind else {
        unreachable!();
    };
    let mut writer = CodeWriter::new();
    crate::decl::generate_function(&codegen, DefId(20), func, &mut writer)
        .expect("async throwing function emits");
    let out = writer.finish();
    assert!(
        out.contains(
            "return try ({ () throws in let _fabrecv = try l_f(); return _fabrecv?(try l_xs()) })()"
        ),
        "expected try IIFE propagation, got:\n{out}"
    );
}

#[test]
fn optional_array_index_propagates_try_through_nested_iifes() {
    let mut interner = Interner::new();
    let f_sym = interner.intern("f");
    let xs_sym = interner.intern("xs");
    let helper_sym = interner.intern("helper");
    let interner: &'static Interner = Box::leak(Box::new(interner));

    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let text_ty = table.primitive(Primitive::String);
    let list_ty = table.array(int_ty);
    let opt_list_ty = table.option(list_ty);
    let opt_int_ty = table.option(int_ty);
    let get_idx_ty = table.function(FuncSig {
        type_params: vec![],
        params: vec![],
        ret: int_ty,
        err: Some(text_ty),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let idx_expr = expr(
        12,
        HirExpressionKind::Call(
            Box::new(expr(14, HirExpressionKind::Path(DefId(10)), get_idx_ty)),
            vec![],
            vec![],
            None,
        ),
        int_ty,
    );
    let opt_index = expr(
        10,
        HirExpressionKind::OptionalChain(
            Box::new(expr(11, HirExpressionKind::Path(DefId(11)), opt_list_ty)),
            HirOptionalChainKind::Index(Box::new(idx_expr)),
        ),
        opt_int_ty,
    );

    let module = Box::leak(Box::new(HirModule {
        items: vec![radix_hir::HirItem {
            id: HirId(1),
            def_id: DefId(20),
            kind: radix_hir::HirItemKind::Function(Box::new(radix_hir::HirFunction {
                name: helper_sym,
                type_params: vec![],
                params: vec![],
                cli_args: None,
                ret_ty: Some(opt_int_ty),
                err_ty: Some(text_ty),
                body: Some(HirBlock {
                    discipline: Default::default(),
                    statements: vec![
                        HirStatement {
                            id: HirId(2),
                            kind: HirStatementKind::Local(HirLocal {
                                def_id: DefId(10),
                                name: f_sym,
                                ty: None,
                                init: None,
                                mutable: false,
                                is_await: false,
                                runtime_provided: false,
                                await_store: None,
                                size: HirLocalSize::None,
                            }),
                            span: Span::new(0, 0),
                        },
                        HirStatement {
                            id: HirId(3),
                            kind: HirStatementKind::Local(HirLocal {
                                def_id: DefId(11),
                                name: xs_sym,
                                ty: None,
                                init: None,
                                mutable: false,
                                is_await: false,
                                runtime_provided: false,
                                await_store: None,
                                size: HirLocalSize::None,
                            }),
                            span: Span::new(0, 0),
                        },
                        HirStatement {
                            id: HirId(4),
                            kind: HirStatementKind::Return(Some(opt_index)),
                            span: Span::new(0, 0),
                        },
                    ],
                    expr: None,
                    breakable: None,
                    end: None,
                    span: Span::new(0, 0),
                }),
                is_generator: false,
                is_kernel: false,
                posture: radix_syntax::CallablePosture::AsyncFinite,
                is_async: true,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
            })),
            annotations: vec![],
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }));
    let codegen = SwiftCodegen::new(module, table, interner);
    let radix_hir::HirItemKind::Function(func) = &module.items[0].kind else {
        unreachable!();
    };
    let mut writer = CodeWriter::new();
    crate::decl::generate_function(&codegen, DefId(20), func, &mut writer)
        .expect("async throwing function emits");
    let out = writer.finish();
    assert!(
        out.contains("return try ({ () throws in let _fabrecv = l_xs; return _fabrecv == nil ? nil : try ({ () throws in let _fabidx = try l_f(); return _fabrecv!.indices.contains(_fabidx) ? _fabrecv![_fabidx] : nil })() })()"),
        "expected nested try IIFE propagation, got:\n{out}"
    );
}

#[test]
fn write_effectful_iife_propagates_try_and_await() {
    let mut plain = CodeWriter::new();
    write_effectful_iife("let _fabrecv = l_f; return _fabrecv?(1)", &mut plain);
    assert_eq!(
        plain.finish(),
        "({ let _fabrecv = l_f; return _fabrecv?(1) })()"
    );

    let mut throwing = CodeWriter::new();
    write_effectful_iife(
        "let _fabrecv = try l_f(); return _fabrecv?(1)",
        &mut throwing,
    );
    assert_eq!(
        throwing.finish(),
        "try ({ () throws in let _fabrecv = try l_f(); return _fabrecv?(1) })()"
    );

    let mut async_only = CodeWriter::new();
    write_effectful_iife(
        "let _fabrecv = await l_f(); return _fabrecv?(1)",
        &mut async_only,
    );
    assert_eq!(
        async_only.finish(),
        "await ({ () async in let _fabrecv = await l_f(); return _fabrecv?(1) })()"
    );

    let mut both = CodeWriter::new();
    write_effectful_iife(
        "let _fabrecv = try await l_f(); return _fabrecv?(1)",
        &mut both,
    );
    assert_eq!(
        both.finish(),
        "try await ({ () async throws in let _fabrecv = try await l_f(); return _fabrecv?(1) })()"
    );
}

#[test]
fn chained_non_optional_member_array_and_callable_omit_optional_unwrapping() {
    let mut interner = Interner::new();
    let box_sym = interner.intern("Box");
    let items_sym = interner.intern("items");
    let fn_sym = interner.intern("run");
    let s_sym = interner.intern("s");
    let opt_s_sym = interner.intern("optS");
    let interner: &'static Interner = Box::leak(Box::new(interner));

    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let list_ty = table.array(int_ty);
    let fn_ty = table.function(FuncSig {
        type_params: vec![],
        params: vec![],
        ret: int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let struct_ty = table.intern(Type::Struct(DefId(50)));
    let opt_struct_ty = table.option(struct_ty);
    let opt_int_ty = table.option(int_ty);
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let strukt = radix_hir::HirStruct {
        name: box_sym,
        type_params: vec![],
        implements: vec![],
        fields: vec![
            radix_hir::HirField {
                def_id: DefId(51),
                name: items_sym,
                ty: list_ty,
                modifier: None,
                sponte: false,
                init: None,
                annotations: vec![],
                span: Span::new(0, 0),
            },
            radix_hir::HirField {
                def_id: DefId(52),
                name: fn_sym,
                ty: fn_ty,
                modifier: None,
                sponte: false,
                init: None,
                annotations: vec![],
                span: Span::new(0, 0),
            },
        ],
        methods: vec![],
    };

    let module = Box::leak(Box::new(HirModule {
        items: vec![radix_hir::HirItem {
            id: HirId(1),
            def_id: DefId(50),
            kind: radix_hir::HirItemKind::Struct(strukt),
            annotations: vec![],
            span: Span::new(0, 0),
        }],
        entry: Some(HirBlock {
            discipline: Default::default(),
            statements: vec![
                HirStatement {
                    id: HirId(2),
                    kind: HirStatementKind::Local(HirLocal {
                        def_id: DefId(10),
                        name: s_sym,
                        ty: Some(struct_ty),
                        init: None,
                        mutable: false,
                        is_await: false,
                        runtime_provided: false,
                        await_store: None,
                        size: HirLocalSize::None,
                    }),
                    span: Span::new(0, 0),
                },
                HirStatement {
                    id: HirId(3),
                    kind: HirStatementKind::Local(HirLocal {
                        def_id: DefId(11),
                        name: opt_s_sym,
                        ty: Some(opt_struct_ty),
                        init: None,
                        mutable: false,
                        is_await: false,
                        runtime_provided: false,
                        await_store: None,
                        size: HirLocalSize::None,
                    }),
                    span: Span::new(0, 0),
                },
            ],
            expr: None,
            breakable: None,
            end: None,
            span: Span::new(0, 0),
        }),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }));
    let codegen = SwiftCodegen::new(module, table, interner);

    let zero = expr(
        20,
        HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
        int_ty,
    );

    // Non-optional `s?.items?[0]` must stay on the plain-array branch (no `!`).
    let non_opt_array = expr(
        21,
        HirExpressionKind::OptionalChain(
            Box::new(expr(
                22,
                HirExpressionKind::OptionalChain(
                    Box::new(expr(23, HirExpressionKind::Path(DefId(10)), struct_ty)),
                    HirOptionalChainKind::Member(items_sym),
                ),
                list_ty,
            )),
            HirOptionalChainKind::Index(Box::new(zero.clone())),
        ),
        opt_int_ty,
    );
    let mut w1 = CodeWriter::new();
    generate_expr(&codegen, &non_opt_array, &mut w1).expect("non-opt array chain emits");
    assert_eq!(
        w1.finish(),
        "({ let _fabrecv = l_s.items; let _fabidx = 0; return _fabrecv.indices.contains(_fabidx) ? _fabrecv[_fabidx] : nil })()"
    );

    // Optional `optS?.items?[0]` must take the optional-array branch.
    let opt_array = expr(
        24,
        HirExpressionKind::OptionalChain(
            Box::new(expr(
                25,
                HirExpressionKind::OptionalChain(
                    Box::new(expr(26, HirExpressionKind::Path(DefId(11)), opt_struct_ty)),
                    HirOptionalChainKind::Member(items_sym),
                ),
                list_ty,
            )),
            HirOptionalChainKind::Index(Box::new(zero)),
        ),
        opt_int_ty,
    );
    let mut w2 = CodeWriter::new();
    generate_expr(&codegen, &opt_array, &mut w2).expect("opt array chain emits");
    assert_eq!(
        w2.finish(),
        "({ let _fabrecv = l_optS?.items; return _fabrecv == nil ? nil : ({ let _fabidx = 0; return _fabrecv!.indices.contains(_fabidx) ? _fabrecv![_fabidx] : nil })() })()"
    );

    // Non-optional `s?.run?()` must omit `?` on `_fabrecv()`.
    let non_opt_call = expr(
        27,
        HirExpressionKind::OptionalChain(
            Box::new(expr(
                28,
                HirExpressionKind::OptionalChain(
                    Box::new(expr(29, HirExpressionKind::Path(DefId(10)), struct_ty)),
                    HirOptionalChainKind::Member(fn_sym),
                ),
                fn_ty,
            )),
            HirOptionalChainKind::Call(vec![]),
        ),
        int_ty,
    );
    let mut w3 = CodeWriter::new();
    generate_expr(&codegen, &non_opt_call, &mut w3).expect("non-opt call chain emits");
    assert_eq!(
        w3.finish(),
        "({ let _fabrecv = l_s.run; return _fabrecv() })()"
    );

    // Optional `optS?.run?()` must emit `?` on `_fabrecv?()`.
    let opt_call = expr(
        30,
        HirExpressionKind::OptionalChain(
            Box::new(expr(
                31,
                HirExpressionKind::OptionalChain(
                    Box::new(expr(32, HirExpressionKind::Path(DefId(11)), opt_struct_ty)),
                    HirOptionalChainKind::Member(fn_sym),
                ),
                fn_ty,
            )),
            HirOptionalChainKind::Call(vec![]),
        ),
        opt_int_ty,
    );
    let mut w4 = CodeWriter::new();
    generate_expr(&codegen, &opt_call, &mut w4).expect("opt call chain emits");
    assert_eq!(
        w4.finish(),
        "({ let _fabrecv = l_optS?.run; return _fabrecv?() })()"
    );
}

#[test]
fn direct_declared_fn_optional_call_preserves_labels_and_defaults_without_capture() {
    let mut interner = Interner::new();
    let f_sym = interner.intern("step");
    let x_sym = interner.intern("x");
    let y_sym = interner.intern("y");
    let interner: &'static Interner = Box::leak(Box::new(interner));

    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let fn_ty = table.function(FuncSig {
        type_params: vec![],
        params: vec![
            ParamType {
                ty: int_ty,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            },
            ParamType {
                ty: int_ty,
                mode: SemanticParamMode::Owned,
                optional: true,
                sponte: false,
            },
        ],
        ret: int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let opt_int_ty = table.option(int_ty);
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let func = radix_hir::HirFunction {
        name: f_sym,
        type_params: vec![],
        params: vec![
            radix_hir::HirParam {
                def_id: DefId(11),
                name: x_sym,
                ty: int_ty,
                mode: radix_hir::HirParamMode::Owned,
                optional: false,
                sponte: false,
                default: None,
                span: Span::new(0, 0),
            },
            radix_hir::HirParam {
                def_id: DefId(12),
                name: y_sym,
                ty: int_ty,
                mode: radix_hir::HirParamMode::Owned,
                optional: true,
                sponte: false,
                default: Some(expr(
                    19,
                    HirExpressionKind::Literal(radix_hir::HirLiteral::Int(10)),
                    int_ty,
                )),
                span: Span::new(0, 0),
            },
        ],
        cli_args: None,
        ret_ty: Some(int_ty),
        err_ty: None,
        body: None,
        is_generator: false,
        is_kernel: false,
        posture: radix_syntax::CallablePosture::SyncFinite,
        is_async: false,
        test: None,
        field_walk_template: false,
        field_walk_instance: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
        is_arena: false,
    };

    let module = Box::leak(Box::new(HirModule {
        items: vec![radix_hir::HirItem {
            id: HirId(1),
            def_id: DefId(10),
            kind: radix_hir::HirItemKind::Function(Box::new(func)),
            annotations: vec![],
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }));
    let codegen = SwiftCodegen::new(module, table, interner);

    let arg = HirCallArg {
        name: None,
        expr: expr(
            20,
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(1)),
            int_ty,
        ),
        spread: false,
        marker: None,
        span: Span::new(0, 0),
    };

    // A direct non-optional declared function emits directly, preserving labels and defaults.
    let opt_call = expr(
        21,
        HirExpressionKind::OptionalChain(
            Box::new(expr(22, HirExpressionKind::Path(DefId(10)), fn_ty)),
            HirOptionalChainKind::Call(vec![arg]),
        ),
        opt_int_ty,
    );
    let mut opt_writer = CodeWriter::new();
    generate_expr(&codegen, &opt_call, &mut opt_writer).expect("direct optional call emits");
    assert_eq!(opt_writer.finish(), "step(x: 1)");
}

#[test]
fn captured_optional_fn_value_suppresses_explicit_labels_and_keeps_source_order() {
    let mut interner = Interner::new();
    let f_sym = interner.intern("f");
    let xs_sym = interner.intern("xs");
    let a_sym = interner.intern("a");
    let b_sym = interner.intern("b");
    let interner: &'static Interner = Box::leak(Box::new(interner));

    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let fn_ty = table.function(FuncSig {
        type_params: vec![],
        params: vec![
            ParamType {
                ty: int_ty,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            },
            ParamType {
                ty: int_ty,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            },
        ],
        ret: int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let opt_fn_ty = table.option(fn_ty);
    let opt_int_ty = table.option(int_ty);
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let codegen = empty_codegen(table, interner, f_sym, xs_sym);
    let arg_a = HirCallArg {
        name: Some(a_sym),
        expr: expr(
            20,
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(1)),
            int_ty,
        ),
        spread: false,
        marker: None,
        span: Span::new(0, 0),
    };
    let arg_b = HirCallArg {
        name: Some(b_sym),
        expr: expr(
            21,
            HirExpressionKind::Literal(radix_hir::HirLiteral::Int(2)),
            int_ty,
        ),
        spread: false,
        marker: None,
        span: Span::new(0, 0),
    };

    let opt_call = expr(
        22,
        HirExpressionKind::OptionalChain(
            Box::new(expr(23, HirExpressionKind::Path(DefId(10)), opt_fn_ty)),
            HirOptionalChainKind::Call(vec![arg_a, arg_b]),
        ),
        opt_int_ty,
    );
    let mut writer = CodeWriter::new();
    generate_expr(&codegen, &opt_call, &mut writer).expect("captured fn value emits");
    assert_eq!(
        writer.finish(),
        "({ let _fabrecv = l_f; return _fabrecv?(1, 2) })()"
    );
}

#[test]
fn optional_call_with_handled_call_default_operand_omits_throws_wrapper() {
    let mut interner = Interner::new();
    let f_sym = interner.intern("f");
    let xs_sym = interner.intern("xs");
    let helper_sym = interner.intern("helper");
    let interner: &'static Interner = Box::leak(Box::new(interner));

    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let text_ty = table.primitive(Primitive::String);
    let callee_ty = table.function(FuncSig {
        type_params: vec![],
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
    });
    let opt_callee_ty = table.option(callee_ty);
    let opt_int_ty = table.option(int_ty);
    let risky_ty = table.function(FuncSig {
        type_params: vec![],
        params: vec![],
        ret: int_ty,
        err: Some(text_ty),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let handled_arg = expr(
        12,
        HirExpressionKind::CallDefault {
            body: Box::new(HirBlock {
                discipline: Default::default(),
                statements: vec![],
                expr: Some(Box::new(expr(
                    13,
                    HirExpressionKind::Call(
                        Box::new(expr(14, HirExpressionKind::Path(DefId(11)), risky_ty)),
                        vec![],
                        vec![],
                        None,
                    ),
                    int_ty,
                ))),
                breakable: None,
                end: None,
                span: Span::new(0, 0),
            }),
            default: Box::new(expr(
                15,
                HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
                int_ty,
            )),
            err_ty: None,
        },
        int_ty,
    );
    let opt_call = expr(
        10,
        HirExpressionKind::OptionalChain(
            Box::new(expr(11, HirExpressionKind::Path(DefId(10)), opt_callee_ty)),
            HirOptionalChainKind::Call(vec![HirCallArg {
                name: None,
                expr: handled_arg,
                spread: false,
                marker: None,
                span: Span::new(0, 0),
            }]),
        ),
        opt_int_ty,
    );

    let module = Box::leak(Box::new(HirModule {
        items: vec![radix_hir::HirItem {
            id: HirId(1),
            def_id: DefId(20),
            kind: radix_hir::HirItemKind::Function(Box::new(radix_hir::HirFunction {
                name: helper_sym,
                type_params: vec![],
                params: vec![],
                cli_args: None,
                ret_ty: Some(opt_int_ty),
                err_ty: None,
                body: Some(HirBlock {
                    discipline: Default::default(),
                    statements: vec![
                        HirStatement {
                            id: HirId(2),
                            kind: HirStatementKind::Local(HirLocal {
                                def_id: DefId(10),
                                name: f_sym,
                                ty: Some(opt_callee_ty),
                                init: None,
                                mutable: false,
                                is_await: false,
                                runtime_provided: false,
                                await_store: None,
                                size: HirLocalSize::None,
                            }),
                            span: Span::new(0, 0),
                        },
                        HirStatement {
                            id: HirId(3),
                            kind: HirStatementKind::Local(HirLocal {
                                def_id: DefId(11),
                                name: xs_sym,
                                ty: Some(risky_ty),
                                init: None,
                                mutable: false,
                                is_await: false,
                                runtime_provided: false,
                                await_store: None,
                                size: HirLocalSize::None,
                            }),
                            span: Span::new(0, 0),
                        },
                        HirStatement {
                            id: HirId(4),
                            kind: HirStatementKind::Return(Some(opt_call)),
                            span: Span::new(0, 0),
                        },
                    ],
                    expr: None,
                    breakable: None,
                    end: None,
                    span: Span::new(0, 0),
                }),
                is_generator: false,
                is_kernel: false,
                posture: radix_syntax::CallablePosture::SyncFinite,
                is_async: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
            })),
            annotations: vec![],
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }));
    let codegen = SwiftCodegen::new(module, table, interner);
    let radix_hir::HirItemKind::Function(func) = &module.items[0].kind else {
        unreachable!();
    };
    let mut writer = CodeWriter::new();
    crate::decl::generate_function(&codegen, DefId(20), func, &mut writer)
        .expect("non-throwing function with handled CallDefault emits");
    let out = writer.finish();
    assert!(
        !out.contains("() throws in") && !out.contains("return try ({"),
        "handled CallDefault must not emit outer try or throws closure, got:\n{out}"
    );
}

#[test]
fn optional_call_with_handled_and_throwing_sibling_args_emits_throws_wrapper() {
    let mut interner = Interner::new();
    let f_sym = interner.intern("f");
    let xs_sym = interner.intern("xs");
    let helper_sym = interner.intern("helper");
    let interner: &'static Interner = Box::leak(Box::new(interner));

    let mut table = TypeTable::new();
    let int_ty = table.primitive(Primitive::Int);
    let text_ty = table.primitive(Primitive::String);
    let callee_ty = table.function(FuncSig {
        type_params: vec![],
        params: vec![
            ParamType {
                ty: int_ty,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            },
            ParamType {
                ty: int_ty,
                mode: SemanticParamMode::Owned,
                optional: false,
                sponte: false,
            },
        ],
        ret: int_ty,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let opt_callee_ty = table.option(callee_ty);
    let opt_int_ty = table.option(int_ty);
    let risky_ty = table.function(FuncSig {
        type_params: vec![],
        params: vec![],
        ret: int_ty,
        err: Some(text_ty),
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    });
    let table: &'static TypeTable = Box::leak(Box::new(table));

    let handled_arg = expr(
        12,
        HirExpressionKind::CallDefault {
            body: Box::new(HirBlock {
                discipline: Default::default(),
                statements: vec![],
                expr: Some(Box::new(expr(
                    13,
                    HirExpressionKind::Call(
                        Box::new(expr(14, HirExpressionKind::Path(DefId(11)), risky_ty)),
                        vec![],
                        vec![],
                        None,
                    ),
                    int_ty,
                ))),
                breakable: None,
                end: None,
                span: Span::new(0, 0),
            }),
            default: Box::new(expr(
                15,
                HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
                int_ty,
            )),
            err_ty: None,
        },
        int_ty,
    );
    let throwing_arg = expr(
        16,
        HirExpressionKind::Call(
            Box::new(expr(17, HirExpressionKind::Path(DefId(11)), risky_ty)),
            vec![],
            vec![],
            None,
        ),
        int_ty,
    );
    let opt_call = expr(
        10,
        HirExpressionKind::OptionalChain(
            Box::new(expr(11, HirExpressionKind::Path(DefId(10)), opt_callee_ty)),
            HirOptionalChainKind::Call(vec![
                HirCallArg {
                    name: None,
                    expr: handled_arg,
                    spread: false,
                    marker: None,
                    span: Span::new(0, 0),
                },
                HirCallArg {
                    name: None,
                    expr: throwing_arg,
                    spread: false,
                    marker: None,
                    span: Span::new(0, 0),
                },
            ]),
        ),
        opt_int_ty,
    );

    let module = Box::leak(Box::new(HirModule {
        items: vec![radix_hir::HirItem {
            id: HirId(1),
            def_id: DefId(20),
            kind: radix_hir::HirItemKind::Function(Box::new(radix_hir::HirFunction {
                name: helper_sym,
                type_params: vec![],
                params: vec![],
                cli_args: None,
                ret_ty: Some(opt_int_ty),
                err_ty: Some(text_ty),
                body: Some(HirBlock {
                    discipline: Default::default(),
                    statements: vec![
                        HirStatement {
                            id: HirId(2),
                            kind: HirStatementKind::Local(HirLocal {
                                def_id: DefId(10),
                                name: f_sym,
                                ty: Some(opt_callee_ty),
                                init: None,
                                mutable: false,
                                is_await: false,
                                runtime_provided: false,
                                await_store: None,
                                size: HirLocalSize::None,
                            }),
                            span: Span::new(0, 0),
                        },
                        HirStatement {
                            id: HirId(3),
                            kind: HirStatementKind::Local(HirLocal {
                                def_id: DefId(11),
                                name: xs_sym,
                                ty: Some(risky_ty),
                                init: None,
                                mutable: false,
                                is_await: false,
                                runtime_provided: false,
                                await_store: None,
                                size: HirLocalSize::None,
                            }),
                            span: Span::new(0, 0),
                        },
                        HirStatement {
                            id: HirId(4),
                            kind: HirStatementKind::Return(Some(opt_call)),
                            span: Span::new(0, 0),
                        },
                    ],
                    expr: None,
                    breakable: None,
                    end: None,
                    span: Span::new(0, 0),
                }),
                is_generator: false,
                is_kernel: false,
                posture: radix_syntax::CallablePosture::SyncFinite,
                is_async: false,
                test: None,
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
            })),
            annotations: vec![],
            span: Span::new(0, 0),
        }],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }));
    let codegen = SwiftCodegen::new(module, table, interner);
    let radix_hir::HirItemKind::Function(func) = &module.items[0].kind else {
        unreachable!();
    };
    let mut writer = CodeWriter::new();
    crate::decl::generate_function(&codegen, DefId(20), func, &mut writer)
        .expect("throwing function with handled + throwing sibling emits");
    let out = writer.finish();
    assert!(
        out.contains("return try ({ () throws in let _fabrecv = l_f; return _fabrecv?(")
            && out.contains("try l_xs()")
            && out.contains("})()"),
        "handled + throwing sibling must emit outer try and throws closure, got:\n{out}"
    );
}
