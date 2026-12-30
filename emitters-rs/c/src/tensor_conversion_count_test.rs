use crate::CCodegen;
use radix_codegen_shared::Codegen;
use radix_diagnostics::Span;
use radix_hir::{
    DefId, HirArrayElement, HirBlock, HirCallArg, HirCatch, HirConversionTarget, HirExpression,
    HirExpressionKind as E, HirFunction, HirId, HirImport, HirImportItem, HirItem, HirItemKind,
    HirLiteral, HirLocal, HirLocalSize, HirModule, HirParam, HirParamMode, HirStatement,
    HirStatementKind,
};
use radix_syntax::{CallablePosture, Visibility};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::process::Command;

const CONSOLE_DEF: DefId = DefId(1);
const CONVERT_DEF: DefId = DefId(2);
const CONVERT_STATIC_DEF: DefId = DefId(3);
const FLAT_PARAM_DEF: DefId = DefId(10);
const STATIC_FLAT_PARAM_DEF: DefId = DefId(11);
const OK_LOCAL_DEF: DefId = DefId(20);
const BAD_LOCAL_DEF: DefId = DefId(21);
const SHORT_LOCAL_DEF: DefId = DefId(22);
const STATIC_SHORT_LOCAL_DEF: DefId = DefId(23);
const ERR1_DEF: DefId = DefId(30);
const ERR2_DEF: DefId = DefId(31);
const ERR3_DEF: DefId = DefId(32);

fn sp() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: E, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: sp(),
    }
}

fn call_arg(value: HirExpression) -> HirCallArg {
    HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: value,
        span: sp(),
    }
}

fn f32_list(id_base: u32, count: usize, list_ty: TypeId, f32_ty: TypeId) -> HirExpression {
    let items = (1..=count)
        .map(|index| {
            HirArrayElement::Expr(expr(
                id_base + index as u32,
                E::Literal(HirLiteral::Float(index as f64)),
                Some(f32_ty),
            ))
        })
        .collect();
    expr(id_base, E::Array(items), Some(list_ty))
}

fn print_line(
    id: u32,
    out_sym: radix_lexer::Symbol,
    tmpl_line: radix_lexer::Symbol,
    arg: HirExpression,
    str_ty: TypeId,
) -> HirStatement {
    let sink = expr(
        id + 1,
        E::Field(Box::new(expr(id + 2, E::Path(CONSOLE_DEF), None)), out_sym),
        None,
    );
    let fmt = expr(id + 3, E::FormatCall(tmpl_line, vec![arg]), Some(str_ty));
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(expr(
            id + 4,
            E::SinkInto {
                sink: Box::new(sink),
                item: Box::new(fmt),
            },
            None,
        )),
        span: sp(),
    }
}

fn make_console_import(names: &mut radix_lexer::Interner) -> HirItem {
    let path = names.intern("norma:console");
    let console = names.intern("console");
    HirItem {
        id: HirId(CONSOLE_DEF.0),
        def_id: CONSOLE_DEF,
        annotations: vec![],
        kind: HirItemKind::Import(HirImport {
            path,
            visibility: Visibility::Private,
            items: vec![HirImportItem {
                def_id: CONSOLE_DEF,
                name: console,
                alias: None,
            }],
            selective: false,
            target: None,
        }),
        span: sp(),
    }
}

fn make_convert_fn(
    def_id: DefId,
    param_def: DefId,
    name: &str,
    is_static: bool,
    names: &mut radix_lexer::Interner,
    list_ty: TypeId,
    tensor_ty: TypeId,
    str_ty: TypeId,
) -> HirItem {
    let fn_name = names.intern(name);
    let flat_name = names.intern("flat");
    let id_base = def_id.0 * 100;
    let conv = expr(
        id_base + 1,
        E::Conversion {
            source: Box::new(expr(id_base + 2, E::Path(param_def), Some(list_ty))),
            target: HirConversionTarget::Type(tensor_ty),
            route: None,
            params: vec![],
            recovery: None,
            implicit: None,
        },
        Some(tensor_ty),
    );
    HirItem {
        id: HirId(id_base),
        def_id,
        annotations: vec![],
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: fn_name,
            type_params: vec![],
            params: vec![HirParam {
                def_id: param_def,
                name: flat_name,
                ty: list_ty,
                mode: HirParamMode::Owned,
                default: None,
                optional: false,
                sponte: false,
                span: sp(),
            }],
            cli_args: None,
            ret_ty: Some(tensor_ty),
            err_ty: Some(str_ty),
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(id_base + 3),
                    kind: HirStatementKind::Return(Some(conv)),
                    span: sp(),
                }],
                None,
                sp(),
            )),
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static,
            is_arena: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
        })),
        span: sp(),
    }
}

fn compile_and_run_sanitized(name: &str, code: &str) -> std::process::Output {
    let dir = tempfile::tempdir().expect("create tempdir");
    let src = dir.path().join(format!("{name}.c"));
    let bin = dir.path().join(name);
    std::fs::write(&src, code).expect("write C source");
    let runtime = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("runtime/c");
    let compiler = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let build = Command::new(compiler)
        .args([
            "-std=gnu11",
            "-pthread",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-I",
        ])
        .arg(&runtime)
        .arg(&src)
        .args(["-lm", "-o"])
        .arg(&bin)
        .output()
        .expect("compile C");
    assert!(
        build.status.success(),
        "C compile failed:\n{}\n--- code ---\n{code}",
        String::from_utf8_lossy(&build.stderr)
    );
    Command::new(&bin).output().expect("run C binary")
}

fn build_types() -> (TypeTable, TypeId, TypeId, TypeId, TypeId, TypeId) {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let int_ty = types.primitive(Primitive::Signed);
    let str_ty = types.primitive(Primitive::String);
    let list_ty = types.intern(Type::Array(f32_ty));
    let four = types.intern_index(IndexExpr::Literal(4));
    let shape = types.intern_index(IndexExpr::Tuple(vec![four]));
    let tensor_ty = types.intern(Type::Tensor(f32_ty, shape));
    (types, f32_ty, int_ty, str_ty, list_ty, tensor_ty)
}

fn caught_call_stmt(
    id_base: u32,
    fn_def: DefId,
    local_def: DefId,
    local_name: radix_lexer::Symbol,
    err_def: DefId,
    err_name: radix_lexer::Symbol,
    out_sym: radix_lexer::Symbol,
    tmpl_line: radix_lexer::Symbol,
    len_sym: radix_lexer::Symbol,
    count: usize,
    list_ty: TypeId,
    f32_ty: TypeId,
    tensor_ty: TypeId,
    int_ty: TypeId,
    str_ty: TypeId,
    extra_before_catch: Option<HirStatement>,
) -> HirStatement {
    let call = expr(
        id_base + 1,
        E::Call(
            Box::new(expr(id_base + 2, E::Path(fn_def), None)),
            vec![],
            vec![call_arg(f32_list(id_base + 10, count, list_ty, f32_ty))],
            None,
        ),
        Some(tensor_ty),
    );
    let mut body_stmts = vec![
        HirStatement {
            id: HirId(id_base + 3),
            kind: HirStatementKind::Local(HirLocal {
                def_id: local_def,
                name: local_name,
                ty: Some(tensor_ty),
                init: Some(call),
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: HirLocalSize::None,
            }),
            span: sp(),
        },
        print_line(
            id_base + 30,
            out_sym,
            tmpl_line,
            expr(
                id_base + 35,
                E::MethodCall(
                    Box::new(expr(id_base + 36, E::Path(local_def), Some(tensor_ty))),
                    len_sym,
                    vec![],
                    vec![],
                    None,
                ),
                Some(int_ty),
            ),
            str_ty,
        ),
    ];
    if let Some(stmt) = extra_before_catch {
        body_stmts.push(stmt);
    }
    let catch = HirCatch {
        binding_def_id: err_def,
        binding_name: err_name,
        binding_ty: Some(str_ty),
        body: HirBlock::simple(
            vec![print_line(
                id_base + 50,
                out_sym,
                tmpl_line,
                expr(id_base + 55, E::Path(err_def), Some(str_ty)),
                str_ty,
            )],
            None,
            sp(),
        ),
        span: sp(),
    };
    HirStatement {
        id: HirId(id_base),
        kind: HirStatementKind::Expr(expr(
            id_base + 60,
            E::Handled {
                body: HirBlock::simple(body_stmts, None, sp()),
                catch: Box::new(catch),
            },
            None,
        )),
        span: sp(),
    }
}

#[test]
fn list_to_tensor_count_mismatch_reports_expected_and_actual_counts() {
    let (types, f32_ty, int_ty, str_ty, list_ty, tensor_ty) = build_types();
    let mut names = radix_lexer::Interner::new();
    let out_sym = names.intern("out");
    let tmpl_line = names.intern("§\n");
    let len_sym = names.intern("longitudo");
    let ok_name = names.intern("ok");
    let bad_name = names.intern("bad");
    let short_name = names.intern("short_tensor");
    let static_short_name = names.intern("static_short");
    let err_name = names.intern("err");
    let post_sym = names.intern("post");

    // 1. Dynamic error-channel function: matching 4-element conversion followed by 5-element mismatch,
    //    3-element mismatch, and a settled-static 3-element mismatch (zero-arena `_Thread_local` path).
    let ok_call = expr(
        1001,
        E::Call(
            Box::new(expr(1002, E::Path(CONVERT_DEF), None)),
            vec![],
            vec![call_arg(f32_list(1010, 4, list_ty, f32_ty))],
            None,
        ),
        Some(tensor_ty),
    );
    let bad_call = expr(
        1021,
        E::Call(
            Box::new(expr(1022, E::Path(CONVERT_DEF), None)),
            vec![],
            vec![call_arg(f32_list(1030, 5, list_ty, f32_ty))],
            None,
        ),
        Some(tensor_ty),
    );
    let first_handled = HirStatement {
        id: HirId(1000),
        kind: HirStatementKind::Expr(expr(
            1060,
            E::Handled {
                body: HirBlock::simple(
                    vec![
                        HirStatement {
                            id: HirId(1003),
                            kind: HirStatementKind::Local(HirLocal {
                                def_id: OK_LOCAL_DEF,
                                name: ok_name,
                                ty: Some(tensor_ty),
                                init: Some(ok_call),
                                mutable: false,
                                is_await: false,
                                runtime_provided: false,
                                await_store: None,
                                size: HirLocalSize::None,
                            }),
                            span: sp(),
                        },
                        print_line(
                            1040,
                            out_sym,
                            tmpl_line,
                            expr(
                                1045,
                                E::MethodCall(
                                    Box::new(expr(1046, E::Path(OK_LOCAL_DEF), Some(tensor_ty))),
                                    len_sym,
                                    vec![],
                                    vec![],
                                    None,
                                ),
                                Some(int_ty),
                            ),
                            str_ty,
                        ),
                        HirStatement {
                            id: HirId(1023),
                            kind: HirStatementKind::Local(HirLocal {
                                def_id: BAD_LOCAL_DEF,
                                name: bad_name,
                                ty: Some(tensor_ty),
                                init: Some(bad_call),
                                mutable: false,
                                is_await: false,
                                runtime_provided: false,
                                await_store: None,
                                size: HirLocalSize::None,
                            }),
                            span: sp(),
                        },
                        print_line(
                            1050,
                            out_sym,
                            tmpl_line,
                            expr(
                                1055,
                                E::MethodCall(
                                    Box::new(expr(1056, E::Path(BAD_LOCAL_DEF), Some(tensor_ty))),
                                    len_sym,
                                    vec![],
                                    vec![],
                                    None,
                                ),
                                Some(int_ty),
                            ),
                            str_ty,
                        ),
                    ],
                    None,
                    sp(),
                ),
                catch: Box::new(HirCatch {
                    binding_def_id: ERR1_DEF,
                    binding_name: err_name,
                    binding_ty: Some(str_ty),
                    body: HirBlock::simple(
                        vec![print_line(
                            1070,
                            out_sym,
                            tmpl_line,
                            expr(1075, E::Path(ERR1_DEF), Some(str_ty)),
                            str_ty,
                        )],
                        None,
                        sp(),
                    ),
                    span: sp(),
                }),
            },
            None,
        )),
        span: sp(),
    };
    let post_stmt = print_line(
        1080,
        out_sym,
        tmpl_line,
        expr(1085, E::Literal(HirLiteral::String(post_sym)), Some(str_ty)),
        str_ty,
    );
    let short_stmt = caught_call_stmt(
        1100,
        CONVERT_DEF,
        SHORT_LOCAL_DEF,
        short_name,
        ERR2_DEF,
        err_name,
        out_sym,
        tmpl_line,
        len_sym,
        3,
        list_ty,
        f32_ty,
        tensor_ty,
        int_ty,
        str_ty,
        None,
    );
    let static_short_stmt = caught_call_stmt(
        1200,
        CONVERT_STATIC_DEF,
        STATIC_SHORT_LOCAL_DEF,
        static_short_name,
        ERR3_DEF,
        err_name,
        out_sym,
        tmpl_line,
        len_sym,
        3,
        list_ty,
        f32_ty,
        tensor_ty,
        int_ty,
        str_ty,
        None,
    );
    let hir = HirModule {
        items: vec![
            make_console_import(&mut names),
            make_convert_fn(
                CONVERT_DEF,
                FLAT_PARAM_DEF,
                "convert",
                false,
                &mut names,
                list_ty,
                tensor_ty,
                str_ty,
            ),
            make_convert_fn(
                CONVERT_STATIC_DEF,
                STATIC_FLAT_PARAM_DEF,
                "convert_static",
                true,
                &mut names,
                list_ty,
                tensor_ty,
                str_ty,
            ),
        ],
        entry: Some(HirBlock::simple(
            vec![first_handled, post_stmt, short_stmt, static_short_stmt],
            None,
            sp(),
        )),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let code = CCodegen::new(&hir, &names)
        .generate(&hir, &types, &names)
        .expect("C emission succeeds")
        .code;
    assert!(
        !code.contains("\"tensor conversion count\""),
        "emitted C must not fall back to the count-less message:\n{code}"
    );
    assert!(
        code.contains("tensor conversion expected %zu elements, got %"),
        "emitted C must format expected and actual counts:\n{code}"
    );
    let run = compile_and_run_sanitized("tensor_conversion_count_caught", &code);
    assert!(
        run.status.success(),
        "status={:?}, stderr={}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stderr), "");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "4\ntensor conversion expected 4 elements, got 5\npost\ntensor conversion expected 4 elements, got 3\ntensor conversion expected 4 elements, got 3\n"
    );

    // 2. Uncaught mismatch (no handler, no error channel): constructor trap still exits 70
    //    with the matching expected/actual wording.
    let uncaught_conv = expr(
        2001,
        E::Conversion {
            source: Box::new(f32_list(2010, 5, list_ty, f32_ty)),
            target: HirConversionTarget::Type(tensor_ty),
            route: None,
            params: vec![],
            recovery: None,
            implicit: None,
        },
        Some(tensor_ty),
    );
    let uncaught_hir = HirModule {
        items: vec![make_console_import(&mut names)],
        entry: Some(HirBlock::simple(
            vec![HirStatement {
                id: HirId(2000),
                kind: HirStatementKind::Expr(uncaught_conv),
                span: sp(),
            }],
            None,
            sp(),
        )),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let uncaught_code = CCodegen::new(&uncaught_hir, &names)
        .generate(&uncaught_hir, &types, &names)
        .expect("uncaught C emission succeeds")
        .code;
    let uncaught_run =
        compile_and_run_sanitized("tensor_conversion_count_uncaught", &uncaught_code);
    assert_eq!(uncaught_run.status.code(), Some(70), "{uncaught_run:?}");
    let stderr = String::from_utf8_lossy(&uncaught_run.stderr);
    assert!(
        stderr.contains("tensor conversion expected 4 elements, got 5"),
        "uncaught trap stderr must report expected and actual counts:\n{stderr}"
    );
}
