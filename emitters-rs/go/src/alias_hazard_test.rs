//! Go shared-carrier list aliasing tests across multi-arg optional forwarding.

use crate::GoCodegen;
use radix_codegen_shared::Codegen;
use radix_hir::{
    DefId, HirArgMarker, HirArrayElement, HirBinOp, HirBlock, HirCallArg, HirExpression,
    HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind, HirLiteral, HirLocal,
    HirLocalSize, HirModule, HirNonNullKind, HirParam, HirParamMode, HirStatement,
    HirStatementKind,
};
use radix_lexer::{Interner, Span};
use radix_syntax::CallablePosture;
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

fn sp(start: u32, end: u32) -> Span {
    Span::new(start, end)
}

fn expr(id: u32, span: Span, ty: Option<TypeId>, kind: HirExpressionKind) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span,
    }
}

fn call_arg(expr: HirExpression) -> HirCallArg {
    HirCallArg {
        name: None,
        spread: false,
        marker: None,
        span: expr.span,
        expr,
    }
}

fn sink_int_stmt(
    id: u32,
    span: Span,
    interner: &mut Interner,
    console_def: DefId,
    value: HirExpression,
) -> HirStatement {
    let out_sym = interner.intern("out");
    let template = interner.intern("§\n");
    let msg = expr(
        id + 1,
        span,
        None,
        HirExpressionKind::FormatCall(template, vec![value]),
    );
    let console_out = expr(
        id + 2,
        span,
        None,
        HirExpressionKind::Field(
            Box::new(expr(
                id + 3,
                span,
                None,
                HirExpressionKind::Path(console_def),
            )),
            out_sym,
        ),
    );
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(expr(
            id + 4,
            span,
            None,
            HirExpressionKind::SinkInto {
                sink: Box::new(console_out),
                item: Box::new(msg),
            },
        )),
        span,
    }
}

fn len_call(
    id: u32,
    span: Span,
    interner: &mut Interner,
    int_ty: TypeId,
    receiver: HirExpression,
) -> HirExpression {
    let length = interner.intern("longitudo");
    expr(
        id,
        span,
        Some(int_ty),
        HirExpressionKind::MethodCall(Box::new(receiver), length, Vec::new(), Vec::new(), None),
    )
}

fn append_stmt(
    id: u32,
    span: Span,
    interner: &mut Interner,
    int_ty: TypeId,
    receiver: HirExpression,
    value: u64,
) -> HirStatement {
    let append = interner.intern("appende");
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(expr(
            id,
            span,
            None,
            HirExpressionKind::MethodCall(
                Box::new(receiver),
                append,
                Vec::new(),
                vec![call_arg(expr(
                    id + 1,
                    sp(span.start + 1, span.end),
                    Some(int_ty),
                    HirExpressionKind::Literal(HirLiteral::Int(value)),
                ))],
                None,
            ),
        )),
        span,
    }
}

fn local_stmt(
    id: u32,
    span: Span,
    def_id: DefId,
    name: radix_lexer::Symbol,
    ty: TypeId,
    init: HirExpression,
    mutable: bool,
) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty: Some(ty),
            init: Some(init),
            mutable,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span,
    }
}

fn list_lit(id: u32, span: Span, list_ty: TypeId, int_ty: TypeId, value: u64) -> HirExpression {
    expr(
        id,
        span,
        Some(list_ty),
        HirExpressionKind::Array(vec![HirArrayElement::Expr(expr(
            id + 1,
            sp(span.start + 1, span.end - 1),
            Some(int_ty),
            HirExpressionKind::Literal(HirLiteral::Int(value)),
        ))]),
    )
}

fn make_fn_item(
    id: u32,
    def_id: DefId,
    span: Span,
    name: radix_lexer::Symbol,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    body: HirBlock,
) -> HirItem {
    HirItem {
        id: HirId(id),
        def_id,
        annotations: Vec::new(),
        span,
        kind: HirItemKind::Function(Box::new(HirFunction {
            name,
            type_params: Vec::new(),
            params,
            cli_args: None,
            ret_ty: Some(ret_ty),
            err_ty: None,
            body: Some(body),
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
        })),
    }
}

fn make_param(def_id: DefId, name: radix_lexer::Symbol, ty: TypeId, span: Span) -> HirParam {
    HirParam {
        def_id,
        name,
        ty,
        mode: HirParamMode::Owned,
        optional: false,
        sponte: false,
        default: None,
        span,
    }
}

fn sink_len_stmt(
    id: u32,
    span: Span,
    interner: &mut Interner,
    console_def: DefId,
    int_ty: TypeId,
    receiver: HirExpression,
) -> HirStatement {
    let value = len_call(id + 5, span, interner, int_ty, receiver);
    sink_int_stmt(id, span, interner, console_def, value)
}

fn make_console_import(interner: &mut Interner, console_def: DefId) -> HirItem {
    let path = interner.intern("norma:console");
    let alias = interner.intern("console");
    HirItem {
        id: HirId(900),
        def_id: console_def,
        annotations: Vec::new(),
        span: sp(0, 1),
        kind: HirItemKind::Import(radix_hir::HirImport {
            path,
            visibility: radix_syntax::Visibility::Private,
            items: vec![radix_hir::HirImportItem {
                def_id: console_def,
                name: alias,
                alias: None,
            }],
            selective: false,
            target: None,
        }),
    }
}

fn run_go_stdout(code: &str) -> Option<String> {
    if std::process::Command::new("go")
        .arg("version")
        .output()
        .is_err()
    {
        return None;
    }
    let runtime_dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("runtime");
    let temp = tempfile::tempdir().expect("temp go dir");
    let replace = runtime_dir.to_string_lossy().replace('\\', "/");
    std::fs::write(
        temp.path().join("go.mod"),
        format!(
            "module testprog\n\ngo 1.24\n\nrequire faber/rt v0.0.0\n\nreplace faber/rt => \"{replace}\"\n"
        ),
    )
    .expect("write go.mod");
    std::fs::write(temp.path().join("main.go"), code).expect("write main.go");
    let output = std::process::Command::new("go")
        .arg("run")
        .arg(".")
        .current_dir(temp.path())
        .output()
        .expect("run go program");
    assert!(
        output.status.success(),
        "go run failed:\nstdout:\n{}\nstderr:\n{}\ncode:\n{code}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    Some(String::from_utf8(output.stdout).expect("utf8 stdout"))
}

fn emit_with_console(
    hir: &HirModule,
    types: &TypeTable,
    interner: &mut Interner,
    console_def: DefId,
) -> String {
    let out_sym = interner.intern("out");
    let mut codegen = GoCodegen::new(hir, types, interner);
    codegen.set_console_sinks(handroll::FxHashMap::from_iter([(
        (console_def, out_sym),
        crate::ConsoleSink::Out,
    )]));
    codegen
        .generate(hir, types, interner)
        .expect("emit Go")
        .code
}

fn make_forward_helpers(
    interner: &mut Interner,
    types: &mut TypeTable,
) -> (TypeId, TypeId, TypeId, DefId, DefId, DefId, Vec<HirItem>) {
    let int_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64));
    let list_ty = types.intern(Type::Array(int_ty));
    let opt_list_ty = types.intern(Type::Option(list_ty));

    let console_def = DefId(900);
    let fallback_def = DefId(1);
    let project_def = DefId(2);
    let forward_def = DefId(3);

    let p_proj_ignored = DefId(10);
    let p_proj_value = DefId(11);
    let p_fwd_value = DefId(12);
    let p_fwd_ignored = DefId(13);

    let fallback_name = interner.intern("fallback");
    let project_name = interner.intern("project");
    let forward_name = interner.intern("forward");
    let ignored_name = interner.intern("ignored");
    let value_name = interner.intern("value");

    let fallback_fn = make_fn_item(
        1,
        fallback_def,
        sp(0, 100),
        fallback_name,
        Vec::new(),
        list_ty,
        HirBlock::simple(
            vec![
                sink_int_stmt(
                    2,
                    sp(20, 40),
                    interner,
                    console_def,
                    expr(
                        3,
                        sp(30, 32),
                        Some(int_ty),
                        HirExpressionKind::Literal(HirLiteral::Int(90)),
                    ),
                ),
                HirStatement {
                    id: HirId(7),
                    kind: HirStatementKind::Return(Some(list_lit(
                        8,
                        sp(50, 55),
                        list_ty,
                        int_ty,
                        7,
                    ))),
                    span: sp(45, 55),
                },
            ],
            None,
            sp(10, 60),
        ),
    );

    let project_fn = make_fn_item(
        10,
        project_def,
        sp(110, 220),
        project_name,
        vec![
            make_param(p_proj_ignored, ignored_name, int_ty, sp(120, 130)),
            make_param(p_proj_value, value_name, opt_list_ty, sp(132, 150)),
        ],
        list_ty,
        HirBlock::simple(
            vec![HirStatement {
                id: HirId(11),
                kind: HirStatementKind::Return(Some(expr(
                    12,
                    sp(170, 210),
                    Some(list_ty),
                    HirExpressionKind::Binary(
                        HirBinOp::Coalesce,
                        Box::new(expr(
                            13,
                            sp(170, 175),
                            Some(opt_list_ty),
                            HirExpressionKind::Path(p_proj_value),
                        )),
                        Box::new(expr(
                            14,
                            sp(185, 210),
                            Some(list_ty),
                            HirExpressionKind::Call(
                                Box::new(expr(
                                    15,
                                    sp(185, 193),
                                    None,
                                    HirExpressionKind::Path(fallback_def),
                                )),
                                Vec::new(),
                                Vec::new(),
                                None,
                            ),
                        )),
                    ),
                ))),
                span: sp(160, 210),
            }],
            None,
            sp(155, 220),
        ),
    );

    let forward_fn = make_fn_item(
        20,
        forward_def,
        sp(230, 330),
        forward_name,
        vec![
            make_param(p_fwd_value, value_name, opt_list_ty, sp(240, 260)),
            make_param(p_fwd_ignored, ignored_name, int_ty, sp(262, 275)),
        ],
        list_ty,
        HirBlock::simple(
            vec![HirStatement {
                id: HirId(21),
                kind: HirStatementKind::Return(Some(expr(
                    22,
                    sp(290, 320),
                    Some(list_ty),
                    HirExpressionKind::Call(
                        Box::new(expr(
                            23,
                            sp(290, 297),
                            None,
                            HirExpressionKind::Path(project_def),
                        )),
                        Vec::new(),
                        vec![
                            call_arg(expr(
                                24,
                                sp(298, 305),
                                Some(int_ty),
                                HirExpressionKind::Path(p_fwd_ignored),
                            )),
                            call_arg(expr(
                                25,
                                sp(307, 312),
                                Some(opt_list_ty),
                                HirExpressionKind::Path(p_fwd_value),
                            )),
                        ],
                        None,
                    ),
                ))),
                span: sp(280, 320),
            }],
            None,
            sp(278, 330),
        ),
    );

    (
        int_ty,
        list_ty,
        opt_list_ty,
        fallback_def,
        project_def,
        forward_def,
        vec![
            make_console_import(interner, console_def),
            fallback_fn,
            project_fn,
            forward_fn,
        ],
    )
}

#[test]
fn multiarg_optional_forwarding_preserves_list_aliasing_and_executes() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let bool_ty = types.primitive(Primitive::Bool);
    let console_def = DefId(900);
    let (int_ty, list_ty, opt_list_ty, _fallback_def, _project_def, forward_def, items) =
        make_forward_helpers(&mut interner, &mut types);

    let xs = DefId(100);
    let ys = DefId(101);
    let view = DefId(102);
    let result = DefId(103);
    let peer = DefId(104);
    let absent_opt = DefId(105);
    let absent = DefId(106);
    let absent_peer = DefId(107);

    let xs_name = interner.intern("xs");
    let ys_name = interner.intern("ys");
    let view_name = interner.intern("view");
    let result_name = interner.intern("result");
    let peer_name = interner.intern("peer");
    let absent_opt_name = interner.intern("absent_option");
    let absent_name = interner.intern("absent");
    let absent_peer_name = interner.intern("absent_peer");

    let entry = HirBlock::simple(
        vec![
            local_stmt(
                100,
                sp(350, 377),
                xs,
                xs_name,
                list_ty,
                list_lit(101, sp(374, 377), list_ty, int_ty, 1),
                true,
            ),
            local_stmt(
                103,
                sp(382, 409),
                ys,
                ys_name,
                list_ty,
                list_lit(104, sp(406, 409), list_ty, int_ty, 2),
                true,
            ),
            local_stmt(
                106,
                sp(414, 475),
                view,
                view_name,
                opt_list_ty,
                expr(
                    107,
                    sp(449, 475),
                    Some(opt_list_ty),
                    HirExpressionKind::If {
                        cond: Box::new(expr(
                            108,
                            sp(454, 459),
                            Some(bool_ty),
                            HirExpressionKind::Literal(HirLiteral::Bool(false)),
                        )),
                        then_block: HirBlock::simple(
                            Vec::new(),
                            Some(Box::new(expr(
                                109,
                                sp(465, 467),
                                Some(opt_list_ty),
                                HirExpressionKind::Path(xs),
                            ))),
                            sp(465, 467),
                        ),
                        then_catch: None,
                        else_block: Some(HirBlock::simple(
                            Vec::new(),
                            Some(Box::new(expr(
                                110,
                                sp(473, 475),
                                Some(opt_list_ty),
                                HirExpressionKind::Path(ys),
                            ))),
                            sp(473, 475),
                        )),
                    },
                ),
                true,
            ),
            local_stmt(
                111,
                sp(480, 524),
                result,
                result_name,
                list_ty,
                expr(
                    112,
                    sp(508, 524),
                    Some(list_ty),
                    HirExpressionKind::Call(
                        Box::new(expr(
                            113,
                            sp(508, 515),
                            None,
                            HirExpressionKind::Path(forward_def),
                        )),
                        Vec::new(),
                        vec![
                            call_arg(expr(
                                114,
                                sp(516, 520),
                                Some(opt_list_ty),
                                HirExpressionKind::Path(view),
                            )),
                            call_arg(expr(
                                115,
                                sp(522, 523),
                                Some(int_ty),
                                HirExpressionKind::Literal(HirLiteral::Int(5)),
                            )),
                        ],
                        None,
                    ),
                ),
                true,
            ),
            local_stmt(
                116,
                sp(530, 565),
                peer,
                peer_name,
                opt_list_ty,
                expr(
                    117,
                    sp(558, 564),
                    Some(list_ty),
                    HirExpressionKind::Path(result),
                ),
                false,
            ),
            append_stmt(
                118,
                sp(570, 586),
                &mut interner,
                int_ty,
                expr(
                    119,
                    sp(570, 576),
                    Some(list_ty),
                    HirExpressionKind::Path(result),
                ),
                3,
            ),
            sink_len_stmt(
                120,
                sp(590, 620),
                &mut interner,
                console_def,
                int_ty,
                expr(
                    126,
                    sp(605, 607),
                    Some(list_ty),
                    HirExpressionKind::Path(xs),
                ),
            ),
            sink_len_stmt(
                130,
                sp(625, 655),
                &mut interner,
                console_def,
                int_ty,
                expr(
                    136,
                    sp(640, 642),
                    Some(list_ty),
                    HirExpressionKind::Path(ys),
                ),
            ),
            sink_len_stmt(
                140,
                sp(660, 690),
                &mut interner,
                console_def,
                int_ty,
                expr(
                    146,
                    sp(675, 680),
                    Some(list_ty),
                    HirExpressionKind::NonNull(
                        Box::new(expr(
                            147,
                            sp(675, 679),
                            Some(opt_list_ty),
                            HirExpressionKind::Path(view),
                        )),
                        HirNonNullKind::Value,
                    ),
                ),
            ),
            append_stmt(
                150,
                sp(695, 707),
                &mut interner,
                int_ty,
                expr(
                    151,
                    sp(695, 697),
                    Some(list_ty),
                    HirExpressionKind::Path(ys),
                ),
                4,
            ),
            sink_len_stmt(
                155,
                sp(710, 740),
                &mut interner,
                console_def,
                int_ty,
                expr(
                    161,
                    sp(725, 730),
                    Some(list_ty),
                    HirExpressionKind::NonNull(
                        Box::new(expr(
                            162,
                            sp(725, 729),
                            Some(opt_list_ty),
                            HirExpressionKind::Path(peer),
                        )),
                        HirNonNullKind::Value,
                    ),
                ),
            ),
            local_stmt(
                165,
                sp(745, 785),
                absent_opt,
                absent_opt_name,
                opt_list_ty,
                expr(
                    166,
                    sp(782, 784),
                    Some(list_ty),
                    HirExpressionKind::Path(xs),
                ),
                true,
            ),
            HirStatement {
                id: HirId(170),
                kind: HirStatementKind::Expr(expr(
                    171,
                    sp(790, 810),
                    None,
                    HirExpressionKind::Assign(
                        Box::new(expr(
                            172,
                            sp(790, 803),
                            Some(opt_list_ty),
                            HirExpressionKind::Path(absent_opt),
                        )),
                        Box::new(expr(
                            173,
                            sp(806, 810),
                            Some(opt_list_ty),
                            HirExpressionKind::Literal(HirLiteral::Nil),
                        )),
                    ),
                )),
                span: sp(790, 810),
            },
            local_stmt(
                175,
                sp(815, 865),
                absent,
                absent_name,
                list_ty,
                expr(
                    176,
                    sp(840, 865),
                    Some(list_ty),
                    HirExpressionKind::Call(
                        Box::new(expr(
                            177,
                            sp(840, 847),
                            None,
                            HirExpressionKind::Path(forward_def),
                        )),
                        Vec::new(),
                        vec![
                            call_arg(expr(
                                178,
                                sp(848, 861),
                                Some(opt_list_ty),
                                HirExpressionKind::Path(absent_opt),
                            )),
                            call_arg(expr(
                                179,
                                sp(863, 864),
                                Some(int_ty),
                                HirExpressionKind::Literal(HirLiteral::Int(6)),
                            )),
                        ],
                        None,
                    ),
                ),
                true,
            ),
            local_stmt(
                180,
                sp(870, 910),
                absent_peer,
                absent_peer_name,
                opt_list_ty,
                expr(
                    181,
                    sp(903, 909),
                    Some(list_ty),
                    HirExpressionKind::Path(absent),
                ),
                false,
            ),
            append_stmt(
                185,
                sp(915, 931),
                &mut interner,
                int_ty,
                expr(
                    186,
                    sp(915, 921),
                    Some(list_ty),
                    HirExpressionKind::Path(absent),
                ),
                5,
            ),
            sink_len_stmt(
                190,
                sp(935, 975),
                &mut interner,
                console_def,
                int_ty,
                expr(
                    196,
                    sp(950, 962),
                    Some(list_ty),
                    HirExpressionKind::NonNull(
                        Box::new(expr(
                            197,
                            sp(950, 961),
                            Some(opt_list_ty),
                            HirExpressionKind::Path(absent_peer),
                        )),
                        HirNonNullKind::Value,
                    ),
                ),
            ),
            sink_len_stmt(
                200,
                sp(980, 1010),
                &mut interner,
                console_def,
                int_ty,
                expr(
                    206,
                    sp(995, 997),
                    Some(list_ty),
                    HirExpressionKind::Path(ys),
                ),
            ),
        ],
        None,
        sp(340, 1020),
    );

    let hir = HirModule {
        items,
        entry: Some(entry),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let code = emit_with_console(&hir, &types, &mut interner, console_def);

    assert!(code.contains("func fallback() []int64"), "{code}");
    assert!(
        code.contains("func project(p_ignored int64, p_value *[]int64) *[]int64"),
        "{code}"
    );
    assert!(
        code.contains("func forward(p_value *[]int64, p_ignored int64) *[]int64"),
        "{code}"
    );
    assert!(code.contains("return faberListRef(fallback())"), "{code}");
    assert!(code.contains("l_peer := l_result"), "{code}");
    assert!(code.contains("l_absent_peer := l_absent"), "{code}");
    assert!(
        code.contains("l_absent := forward(l_absent_option, int64(6))"),
        "{code}"
    );
    assert!(!code.contains("var v []int64 = l_result"), "{code}");
    assert!(!code.contains("var v []int64 = l_ys"), "{code}");
    assert!(!code.contains("var v []int64 = l_xs"), "{code}");

    if let Some(stdout) = run_go_stdout(&code) {
        assert_eq!(
            stdout, "1\n2\n2\n3\n90\n2\n3\n",
            "unexpected stdout for:\n{code}"
        );
    }
}

#[test]
fn non_aliasing_copy_and_fresh_caller_keep_independence() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let console_def = DefId(900);
    let (int_ty, list_ty, opt_list_ty, _fallback_def, _project_def, forward_def, items) =
        make_forward_helpers(&mut interner, &mut types);

    let xs = DefId(100);
    let copied_opt = DefId(101);
    let result = DefId(102);
    let peer = DefId(103);
    let fresh = DefId(104);

    let xs_name = interner.intern("xs");
    let copied_opt_name = interner.intern("copied_opt");
    let result_name = interner.intern("result");
    let peer_name = interner.intern("peer");
    let fresh_name = interner.intern("fresh");

    let entry = HirBlock::simple(
        vec![
            local_stmt(
                100,
                sp(350, 377),
                xs,
                xs_name,
                list_ty,
                list_lit(101, sp(374, 377), list_ty, int_ty, 1),
                true,
            ),
            local_stmt(
                103,
                sp(382, 420),
                copied_opt,
                copied_opt_name,
                opt_list_ty,
                expr(
                    104,
                    sp(410, 419),
                    Some(opt_list_ty),
                    HirExpressionKind::Marked {
                        marker: HirArgMarker::Copy,
                        expr: Box::new(expr(
                            105,
                            sp(415, 417),
                            Some(list_ty),
                            HirExpressionKind::Path(xs),
                        )),
                    },
                ),
                true,
            ),
            local_stmt(
                106,
                sp(425, 470),
                result,
                result_name,
                list_ty,
                expr(
                    107,
                    sp(450, 470),
                    Some(list_ty),
                    HirExpressionKind::Call(
                        Box::new(expr(
                            108,
                            sp(450, 457),
                            None,
                            HirExpressionKind::Path(forward_def),
                        )),
                        Vec::new(),
                        vec![
                            call_arg(expr(
                                109,
                                sp(458, 468),
                                Some(opt_list_ty),
                                HirExpressionKind::Path(copied_opt),
                            )),
                            call_arg(expr(
                                110,
                                sp(469, 470),
                                Some(int_ty),
                                HirExpressionKind::Literal(HirLiteral::Int(5)),
                            )),
                        ],
                        None,
                    ),
                ),
                true,
            ),
            local_stmt(
                111,
                sp(475, 505),
                peer,
                peer_name,
                opt_list_ty,
                expr(
                    112,
                    sp(498, 504),
                    Some(list_ty),
                    HirExpressionKind::Path(result),
                ),
                false,
            ),
            append_stmt(
                113,
                sp(510, 526),
                &mut interner,
                int_ty,
                expr(
                    114,
                    sp(510, 516),
                    Some(list_ty),
                    HirExpressionKind::Path(result),
                ),
                9,
            ),
            // Non-aliased caller receiving a promoted `*[]int64` return dereferences it cleanly.
            local_stmt(
                115,
                sp(530, 575),
                fresh,
                fresh_name,
                list_ty,
                expr(
                    116,
                    sp(555, 575),
                    Some(list_ty),
                    HirExpressionKind::Call(
                        Box::new(expr(
                            117,
                            sp(555, 562),
                            None,
                            HirExpressionKind::Path(forward_def),
                        )),
                        Vec::new(),
                        vec![
                            call_arg(expr(
                                118,
                                sp(563, 567),
                                Some(opt_list_ty),
                                HirExpressionKind::Literal(HirLiteral::Nil),
                            )),
                            call_arg(expr(
                                119,
                                sp(569, 570),
                                Some(int_ty),
                                HirExpressionKind::Literal(HirLiteral::Int(6)),
                            )),
                        ],
                        None,
                    ),
                ),
                true,
            ),
            append_stmt(
                120,
                sp(580, 595),
                &mut interner,
                int_ty,
                expr(
                    121,
                    sp(580, 585),
                    Some(list_ty),
                    HirExpressionKind::Path(fresh),
                ),
                8,
            ),
            sink_len_stmt(
                122,
                sp(600, 625),
                &mut interner,
                console_def,
                int_ty,
                expr(
                    128,
                    sp(610, 612),
                    Some(list_ty),
                    HirExpressionKind::Path(xs),
                ),
            ),
            sink_len_stmt(
                130,
                sp(630, 660),
                &mut interner,
                console_def,
                int_ty,
                expr(
                    136,
                    sp(640, 646),
                    Some(list_ty),
                    HirExpressionKind::Path(result),
                ),
            ),
            sink_len_stmt(
                140,
                sp(665, 695),
                &mut interner,
                console_def,
                int_ty,
                expr(
                    146,
                    sp(675, 680),
                    Some(list_ty),
                    HirExpressionKind::NonNull(
                        Box::new(expr(
                            147,
                            sp(675, 679),
                            Some(opt_list_ty),
                            HirExpressionKind::Path(peer),
                        )),
                        HirNonNullKind::Value,
                    ),
                ),
            ),
            sink_len_stmt(
                150,
                sp(700, 725),
                &mut interner,
                console_def,
                int_ty,
                expr(
                    156,
                    sp(710, 715),
                    Some(list_ty),
                    HirExpressionKind::Path(fresh),
                ),
            ),
        ],
        None,
        sp(340, 735),
    );

    let hir = HirModule {
        items,
        entry: Some(entry),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let code = emit_with_console(&hir, &types, &mut interner, console_def);

    // `xs` is isolated by `copy` and stays a plain slice; `fresh` has no alias
    // and dereferences the promoted forwarding call.
    assert!(code.contains("l_xs := []int64{int64(1)}"), "{code}");
    assert!(
        code.contains("l_fresh := (*forward(nil, int64(6)))"),
        "{code}"
    );

    if let Some(stdout) = run_go_stdout(&code) {
        assert_eq!(stdout, "90\n1\n2\n2\n2\n", "unexpected stdout for:\n{code}");
    }
}

#[test]
fn carrier_return_fixpoint_terminates_when_forwarding_only_non_optional_param() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let (int_ty, list_ty, opt_list_ty, _fallback_def, project_def, _forward_def, mut items) =
        make_forward_helpers(&mut interner, &mut types);

    // Function has an optional-list parameter (`ignored_opt`), yet only
    // forwards its non-optional list parameter (`plain`) through `project`.
    let wrapper_def = DefId(4);
    let p_opt = DefId(14);
    let p_plain = DefId(15);
    let wrapper_name = interner.intern("forward_plain");
    let ignored_opt_name = interner.intern("ignored_opt");
    let plain_name = interner.intern("plain");
    items.push(make_fn_item(
        30,
        wrapper_def,
        sp(335, 420),
        wrapper_name,
        vec![
            make_param(p_opt, ignored_opt_name, opt_list_ty, sp(340, 360)),
            make_param(p_plain, plain_name, list_ty, sp(362, 375)),
        ],
        list_ty,
        HirBlock::simple(
            vec![HirStatement {
                id: HirId(31),
                kind: HirStatementKind::Return(Some(expr(
                    32,
                    sp(385, 415),
                    Some(list_ty),
                    HirExpressionKind::Call(
                        Box::new(expr(
                            33,
                            sp(385, 392),
                            None,
                            HirExpressionKind::Path(project_def),
                        )),
                        Vec::new(),
                        vec![
                            call_arg(expr(
                                34,
                                sp(393, 394),
                                Some(int_ty),
                                HirExpressionKind::Literal(HirLiteral::Int(0)),
                            )),
                            call_arg(expr(
                                35,
                                sp(396, 401),
                                Some(opt_list_ty),
                                HirExpressionKind::Path(p_plain),
                            )),
                        ],
                        None,
                    ),
                ))),
                span: sp(380, 415),
            }],
            None,
            sp(378, 420),
        ),
    ));

    let hir = HirModule {
        items,
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };

    let codegen = GoCodegen::new(&hir, &types, &interner);
    let plan = super::plan_shared_list_carriers(&codegen, &hir).expect("analysis terminates");
    assert!(!plan.shared_list_return_fns.contains(&wrapper_def));
    assert!(plan.shared_list_defs.is_empty());
}
