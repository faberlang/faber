use crate::CCodegen;
use radix_diagnostics::Span;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirCatch, HirConversionTarget, HirEnum, HirExpression,
    HirExpressionKind as E, HirFunction, HirId, HirImport, HirImportItem, HirItem, HirItemKind,
    HirLiteral, HirLocal, HirLocalSize, HirModule, HirParam, HirParamMode, HirStatement,
    HirStatementKind, HirVariant, HirVariantField,
};
use radix_syntax::{CallablePosture, Visibility};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::process::Command;

const CONSOLE_DEF: DefId = DefId(1);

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

fn convert_expr_with_params(
    id: u32,
    source: HirExpression,
    target: TypeId,
    params: Vec<radix_lexer::Symbol>,
) -> HirExpression {
    expr(
        id,
        E::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(target),
            route: None,
            params,
            recovery: None,
            implicit: None,
        },
        Some(target),
    )
}

fn convert_expr(id: u32, source: HirExpression, target: TypeId) -> HirExpression {
    convert_expr_with_params(id, source, target, vec![])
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

fn print_format(
    id: u32,
    out_sym: radix_lexer::Symbol,
    template: radix_lexer::Symbol,
    arg: HirExpression,
    str_ty: TypeId,
) -> HirStatement {
    let sink = expr(
        id + 1,
        E::Field(Box::new(expr(id + 2, E::Path(CONSOLE_DEF), None)), out_sym),
        None,
    );
    let fmt = expr(id + 3, E::FormatCall(template, vec![arg]), Some(str_ty));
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

fn make_conversio_fault_item(
    names: &mut radix_lexer::Interner,
    str_ty: TypeId,
    enum_def: DefId,
) -> HirItem {
    let enum_name = names.intern("ConversioFault");
    let failed_name = names.intern("Failed");
    let oor_name = names.intern("OutOfRange");
    let from_name = names.intern("from");
    let to_name = names.intern("to");
    let failed_fields = vec![
        HirVariantField {
            name: from_name,
            ty: str_ty,
            span: sp(),
        },
        HirVariantField {
            name: to_name,
            ty: str_ty,
            span: sp(),
        },
    ];
    let oor_fields = failed_fields.clone();
    HirItem {
        id: HirId(enum_def.0),
        def_id: enum_def,
        annotations: vec![],
        kind: HirItemKind::Enum(HirEnum {
            name: enum_name,
            type_params: vec![],
            commune_fields: vec![],
            variants: vec![
                HirVariant {
                    def_id: DefId(enum_def.0 + 1),
                    name: failed_name,
                    fields: failed_fields,
                    span: sp(),
                },
                HirVariant {
                    def_id: DefId(enum_def.0 + 2),
                    name: oor_name,
                    fields: oor_fields,
                    span: sp(),
                },
            ],
        }),
        span: sp(),
    }
}

#[allow(clippy::too_many_arguments)]
fn handled_convert_stmt_with_params(
    id: u32,
    names: &mut radix_lexer::Interner,
    source: HirExpression,
    target_ty: TypeId,
    catch_ty: TypeId,
    str_ty: TypeId,
    out_sym: radix_lexer::Symbol,
    tmpl_line: radix_lexer::Symbol,
    params: Vec<radix_lexer::Symbol>,
) -> HirStatement {
    let v_def = DefId(id + 10);
    let err_def = DefId(id + 20);
    let v_name = names.intern(&format!("v_{id}"));
    let err_name = names.intern(&format!("err_{id}"));
    let decl = HirStatement {
        id: HirId(id + 1),
        kind: HirStatementKind::Local(HirLocal {
            def_id: v_def,
            name: v_name,
            ty: Some(target_ty),
            mutable: false,
            init: Some(convert_expr_with_params(id + 2, source, target_ty, params)),
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: sp(),
    };
    let ok_print = print_format(
        id + 3,
        out_sym,
        tmpl_line,
        expr(id + 8, E::Path(v_def), Some(target_ty)),
        str_ty,
    );
    let err_print = print_format(
        id + 9,
        out_sym,
        tmpl_line,
        expr(id + 14, E::Path(err_def), Some(catch_ty)),
        str_ty,
    );
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(expr(
            id + 15,
            E::Handled {
                body: HirBlock::simple(vec![decl, ok_print], None, sp()),
                catch: Box::new(HirCatch {
                    binding_def_id: err_def,
                    binding_name: err_name,
                    binding_ty: Some(catch_ty),
                    body: HirBlock::simple(vec![err_print], None, sp()),
                    span: sp(),
                }),
            },
            None,
        )),
        span: sp(),
    }
}

#[allow(clippy::too_many_arguments)]
fn handled_convert_stmt(
    id: u32,
    names: &mut radix_lexer::Interner,
    source: HirExpression,
    target_ty: TypeId,
    catch_ty: TypeId,
    str_ty: TypeId,
    out_sym: radix_lexer::Symbol,
    tmpl_line: radix_lexer::Symbol,
) -> HirStatement {
    handled_convert_stmt_with_params(
        id,
        names,
        source,
        target_ty,
        catch_ty,
        str_ty,
        out_sym,
        tmpl_line,
        vec![],
    )
}

fn emit_c(hir: &HirModule, names: &radix_lexer::Interner, types: &TypeTable) -> String {
    use radix_codegen_shared::Codegen;
    let codegen = CCodegen::new(hir, names);
    codegen
        .generate(hir, types, names)
        .expect("C emission succeeds")
        .code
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
        "C compilation failed for {name}:\n{}\n--- source ---\n{code}",
        String::from_utf8_lossy(&build.stderr)
    );
    Command::new(&bin).output().expect("run compiled C")
}

#[test]
fn textus_u8_width_overflow_and_adjacent_in_range_under_conversio_fault() {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let u8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let cf_def = DefId(10);
    let cf_ty = types.intern(Type::Enum(cf_def));
    let out_sym = names.intern("out");
    let tmpl_line = names.intern("§\n");
    let s300 = names.intern("300");
    let s42 = names.intern("42");
    let s255 = names.intern("255");
    let sabc = names.intern("abc");

    let console_item = make_console_import(&mut names);
    let stmts = vec![
        handled_convert_stmt(
            100,
            &mut names,
            expr(101, E::Literal(HirLiteral::String(s300)), Some(str_ty)),
            u8_ty,
            cf_ty,
            str_ty,
            out_sym,
            tmpl_line,
        ),
        handled_convert_stmt(
            200,
            &mut names,
            expr(201, E::Literal(HirLiteral::String(s42)), Some(str_ty)),
            u8_ty,
            cf_ty,
            str_ty,
            out_sym,
            tmpl_line,
        ),
        handled_convert_stmt(
            300,
            &mut names,
            expr(301, E::Literal(HirLiteral::String(s255)), Some(str_ty)),
            u8_ty,
            cf_ty,
            str_ty,
            out_sym,
            tmpl_line,
        ),
        handled_convert_stmt(
            400,
            &mut names,
            expr(401, E::Literal(HirLiteral::String(sabc)), Some(str_ty)),
            u8_ty,
            cf_ty,
            str_ty,
            out_sym,
            tmpl_line,
        ),
    ];

    let hir = HirModule {
        items: vec![
            console_item,
            make_conversio_fault_item(&mut names, str_ty, cf_def),
        ],
        entry: Some(HirBlock::simple(stmts, None, sp())),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let code = emit_c(&hir, &names, &types);
    assert!(
        code.contains("faber_cf0") && code.contains("faber_cf1"),
        "expected static ConversioFault payloads:\n{code}"
    );
    assert!(
        !code.contains("faber_conv_reason("),
        "must not route bare const char* into error channel:\n{code}"
    );
    assert!(
        code.contains("faber_conv_fault_show("),
        "expected coded ConversioFault display:\n{code}"
    );

    let run = compile_and_run_sanitized("text_u8_overflow", &code);
    assert!(
        run.status.success(),
        "status={:?}, stderr={}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stderr),
        "",
        "unexpected stderr/sanitizer output"
    );
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "[ERR017] text to integer conversion out of range\n42\n255\n[ERR016] text to integer conversion failed\n"
    );
}

#[test]
fn sibling_conversion_failures_recover_under_conversio_fault_and_text_channels() {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let float_ty = types.primitive(Primitive::Float);
    let one = types.intern_index(radix_types::IndexExpr::Literal(1));
    let char_ty = types.intern(Type::BoundedString { capacity: one });
    let sx = names.intern("x");
    let u8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let cf_def = DefId(10);
    let cf_ty = types.intern(Type::Enum(cf_def));
    let out_sym = names.intern("out");
    let tmpl_line = names.intern("§\n");
    let floor_sym = names.intern("floor");
    let s300 = names.intern("300");
    let sabc = names.intern("abc");

    let console_item = make_console_import(&mut names);
    let mut stmts = Vec::new();
    for (base, catch_ty) in [(1000, cf_ty), (2000, str_ty)] {
        stmts.push(handled_convert_stmt(
            base,
            &mut names,
            expr(base + 1, E::Literal(HirLiteral::String(s300)), Some(str_ty)),
            u8_ty,
            catch_ty,
            str_ty,
            out_sym,
            tmpl_line,
        ));
        stmts.push(handled_convert_stmt(
            base + 100,
            &mut names,
            expr(
                base + 101,
                E::Literal(HirLiteral::String(sabc)),
                Some(str_ty),
            ),
            u8_ty,
            catch_ty,
            str_ty,
            out_sym,
            tmpl_line,
        ));
        stmts.push(handled_convert_stmt(
            base + 200,
            &mut names,
            expr(base + 201, E::Literal(HirLiteral::Int(300)), Some(int_ty)),
            u8_ty,
            catch_ty,
            str_ty,
            out_sym,
            tmpl_line,
        ));
        stmts.push(handled_convert_stmt_with_params(
            base + 300,
            &mut names,
            expr(
                base + 301,
                E::Literal(HirLiteral::Float(300.5)),
                Some(float_ty),
            ),
            u8_ty,
            catch_ty,
            str_ty,
            out_sym,
            tmpl_line,
            vec![floor_sym],
        ));
        stmts.push(handled_convert_stmt(
            base + 400,
            &mut names,
            expr(base + 401, E::Literal(HirLiteral::Ascii(sx)), Some(char_ty)),
            u8_ty,
            catch_ty,
            str_ty,
            out_sym,
            tmpl_line,
        ));
    }

    let hir = HirModule {
        items: vec![
            console_item,
            make_conversio_fault_item(&mut names, str_ty, cf_def),
        ],
        entry: Some(HirBlock::simple(stmts, None, sp())),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let code = emit_c(&hir, &names, &types);
    assert!(
        code.contains("faber_conv_reason_text("),
        "text channels must use header-backed faber_conv_reason_text:\n{code}"
    );
    assert!(
        !code.contains("faber_conv_reason("),
        "must not emit bare const char* channel payload:\n{code}"
    );

    let run = compile_and_run_sanitized("sibling_conversion_failures", &code);
    assert!(
        run.status.success(),
        "status={:?}, stderr={}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stderr), "");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        concat!(
            "[ERR017] text to integer conversion out of range\n",
            "[ERR016] text to integer conversion failed\n",
            "[ERR017] integer conversion out of range\n",
            "[ERR017] float to integer conversion out of range\n",
            "[ERR016] character to integer conversion failed\n",
            "text to integer conversion out of range\n",
            "text to integer conversion failed\n",
            "integer conversion out of range\n",
            "float to integer conversion out of range\n",
            "character to integer conversion failed\n",
        )
    );
}

#[test]
fn conversio_fault_propagates_from_static_function_and_checks_reason_headers() {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let u8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U8));
    let cf_def = DefId(10);
    let cf_ty = types.intern(Type::Enum(cf_def));
    let fn_def = DefId(50);
    let param_def = DefId(51);
    let fn_name = names.intern("parse_u8");
    let param_name = names.intern("raw");
    let err_def = DefId(60);
    let err_name = names.intern("err");
    let out_sym = names.intern("out");
    let tmpl_line = names.intern("§\n");
    let s300 = names.intern("300");

    let console_item = make_console_import(&mut names);
    let parse_fn = HirItem {
        id: HirId(fn_def.0),
        def_id: fn_def,
        annotations: vec![],
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: fn_name,
            type_params: vec![],
            params: vec![HirParam {
                def_id: param_def,
                name: param_name,
                ty: str_ty,
                mode: HirParamMode::Owned,
                default: None,
                optional: false,
                sponte: false,
                span: sp(),
            }],
            cli_args: None,
            ret_ty: Some(u8_ty),
            err_ty: Some(cf_ty),
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(52),
                    kind: HirStatementKind::Return(Some(convert_expr(
                        53,
                        expr(54, E::Path(param_def), Some(str_ty)),
                        u8_ty,
                    ))),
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
            is_static: true,
            is_arena: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
        })),
        span: sp(),
    };

    let call = expr(
        70,
        E::Call(
            Box::new(expr(71, E::Path(fn_def), None)),
            vec![],
            vec![HirCallArg {
                name: None,
                expr: expr(72, E::Literal(HirLiteral::String(s300)), Some(str_ty)),
                spread: false,
                marker: None,
                span: sp(),
            }],
            None,
        ),
        Some(u8_ty),
    );
    let call_stmt = HirStatement {
        id: HirId(73),
        kind: HirStatementKind::Expr(expr(
            74,
            E::Handled {
                body: HirBlock::simple(
                    vec![print_format(75, out_sym, tmpl_line, call, str_ty)],
                    None,
                    sp(),
                ),
                catch: Box::new(HirCatch {
                    binding_def_id: err_def,
                    binding_name: err_name,
                    binding_ty: Some(cf_ty),
                    body: HirBlock::simple(
                        vec![print_format(
                            80,
                            out_sym,
                            tmpl_line,
                            expr(85, E::Path(err_def), Some(cf_ty)),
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

    let hir = HirModule {
        items: vec![
            console_item,
            make_conversio_fault_item(&mut names, str_ty, cf_def),
            parse_fn,
        ],
        entry: Some(HirBlock::simple(vec![call_stmt], None, sp())),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let code = emit_c(&hir, &names, &types);
    assert!(
        code.contains("*faber_e = (faber_chan){true, (const void *)("),
        "throwing function must propagate static ConversioFault via faber_e:\n{code}"
    );
    let run = compile_and_run_sanitized("static_fn_propagate_cf", &code);
    assert!(
        run.status.success(),
        "status={:?}, stderr={}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stderr), "");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "[ERR017] text to integer conversion out of range\n"
    );

    // Also verify every faber_conv_reason_text header and faber_conv_fault_fprint path.
    let probe = r#"#include "faber.h"
static void check_msg(int kind, int why) {
    faber_text t = faber_conv_reason_text(kind, why);
    size_t n = strlen(t);
    if (faber_text_hdr(t)->bytes != (int64_t)n || faber_text_hdr(t)->cps != (int64_t)n) {
        fprintf(stderr, "bad header for kind=%d why=%d: %s\n", kind, why, t);
        exit(1);
    }
}
int main(void) {
    check_msg(FABER_CONV_TEXT_INT, FABER_CONV_SYNTAX);
    check_msg(FABER_CONV_TEXT_INT, FABER_CONV_RANGE);
    check_msg(FABER_CONV_TEXT_FLOAT, FABER_CONV_SYNTAX);
    check_msg(FABER_CONV_TEXT_BOOL, FABER_CONV_SYNTAX);
    check_msg(FABER_CONV_ASCII_PACK, FABER_CONV_NEGATIVE);
    check_msg(FABER_CONV_ASCII_PACK, FABER_CONV_RANGE);
    check_msg(FABER_CONV_BYTES_TEXT, FABER_CONV_RANGE);
    check_msg(FABER_CONV_BYTES_ASCII, FABER_CONV_RANGE);
    check_msg(FABER_CONV_CHAR_INT, FABER_CONV_SYNTAX);
    check_msg(FABER_CONV_INT_INT, FABER_CONV_RANGE);
    check_msg(FABER_CONV_FLOAT_INT, FABER_CONV_RANGE);
    faber_conv_fault_fprint(stdout, false, "textus", "numerus"); fputc('\n', stdout);
    faber_conv_fault_fprint(stdout, true, "textus", "numerus"); fputc('\n', stdout);
    faber_conv_fault_fprint(stdout, true, "numerus", "numerus"); fputc('\n', stdout);
    faber_conv_fault_fprint(stdout, true, "fractus", "numerus"); fputc('\n', stdout);
    faber_conv_fault_fprint(stdout, true, "ascii", "ascii"); fputc('\n', stdout);
    return 0;
}
"#;
    let probe_run = compile_and_run_sanitized("conv_reason_headers_and_fprint", probe);
    assert!(
        probe_run.status.success(),
        "status={:?}, stderr={}",
        probe_run.status,
        String::from_utf8_lossy(&probe_run.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&probe_run.stdout),
        concat!(
            "[ERR016] text to integer conversion failed\n",
            "[ERR017] text to integer conversion out of range\n",
            "[ERR017] integer conversion out of range\n",
            "[ERR017] float to integer conversion out of range\n",
            "[ERR017] ascii conversion out of range\n",
        )
    );
}

#[test]
fn decimal_store_failures_carry_actual_source_and_decimal_labels() {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let float_ty = types.primitive(Primitive::Float);
    let inf_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::Inf));
    let dec_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::D64));
    let cf_def = DefId(10);
    let cf_ty = types.intern(Type::Enum(cf_def));
    let fn_def = DefId(50);
    let param_def = DefId(51);
    let fn_name = names.intern("inf_to_dec");
    let param_name = names.intern("n");
    let err_def = DefId(60);
    let err_name = names.intern("err");
    let out_sym = names.intern("out");
    let tmpl_line = names.intern("§\n");

    let console_item = make_console_import(&mut names);
    let inf_fn = HirItem {
        id: HirId(fn_def.0),
        def_id: fn_def,
        annotations: vec![],
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: fn_name,
            type_params: vec![],
            params: vec![HirParam {
                def_id: param_def,
                name: param_name,
                ty: inf_ty,
                mode: HirParamMode::Owned,
                default: None,
                optional: false,
                sponte: false,
                span: sp(),
            }],
            cli_args: None,
            ret_ty: Some(dec_ty),
            err_ty: Some(cf_ty),
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(52),
                    kind: HirStatementKind::Return(Some(convert_expr(
                        53,
                        expr(54, E::Path(param_def), Some(inf_ty)),
                        dec_ty,
                    ))),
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
            is_static: false,
            is_arena: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
        })),
        span: sp(),
    };

    let inf_call = expr(
        70,
        E::Call(
            Box::new(expr(71, E::Path(fn_def), None)),
            vec![],
            vec![HirCallArg {
                name: None,
                expr: expr(
                    72,
                    E::Literal(HirLiteral::BigInt("100000000000".into())),
                    Some(inf_ty),
                ),
                spread: false,
                marker: None,
                span: sp(),
            }],
            None,
        ),
        Some(dec_ty),
    );
    let from_sym = names.intern("from");
    let to_sym = names.intern("to");
    let oor_def = DefId(cf_def.0 + 2);
    let print_fault_fields = |id: u32, err_id: DefId| -> Vec<HirStatement> {
        let f_def = DefId(id + 40);
        let t_def = DefId(id + 41);
        let oor_arm = radix_hir::HirMatchArm {
            patterns: vec![radix_hir::HirPattern::Variant(
                oor_def,
                vec![
                    radix_hir::HirPattern::Binding(f_def, from_sym),
                    radix_hir::HirPattern::Binding(t_def, to_sym),
                ],
            )],
            body: expr(
                id + 12,
                E::Block(HirBlock::simple(
                    vec![
                        print_format(
                            id + 13,
                            out_sym,
                            tmpl_line,
                            expr(id + 18, E::Path(f_def), Some(str_ty)),
                            str_ty,
                        ),
                        print_format(
                            id + 23,
                            out_sym,
                            tmpl_line,
                            expr(id + 28, E::Path(t_def), Some(str_ty)),
                            str_ty,
                        ),
                    ],
                    None,
                    sp(),
                )),
                None,
            ),
            span: sp(),
        };
        vec![
            print_format(
                id,
                out_sym,
                tmpl_line,
                expr(id + 5, E::Path(err_id), Some(cf_ty)),
                str_ty,
            ),
            HirStatement {
                id: HirId(id + 10),
                kind: HirStatementKind::Expr(expr(
                    id + 11,
                    E::Match {
                        scrutinees: vec![expr(id + 19, E::Path(err_id), Some(cf_ty))],
                        arms: vec![oor_arm],
                        exhaustive: false,
                    },
                    None,
                )),
                span: sp(),
            },
        ]
    };

    let mut stmts = vec![
        // Local catch for int -> decimal overflow.
        {
            let id = 1000;
            let v_def = DefId(id + 10);
            let e_def = DefId(id + 20);
            let v_name = names.intern("d_int");
            let e_name = names.intern("e_int");
            HirStatement {
                id: HirId(id),
                kind: HirStatementKind::Expr(expr(
                    id + 1,
                    E::Handled {
                        body: HirBlock::simple(
                            vec![
                                HirStatement {
                                    id: HirId(id + 2),
                                    kind: HirStatementKind::Local(HirLocal {
                                        def_id: v_def,
                                        name: v_name,
                                        ty: Some(dec_ty),
                                        mutable: false,
                                        init: Some(convert_expr(
                                            id + 3,
                                            expr(
                                                id + 4,
                                                E::Literal(HirLiteral::Int(100_000_000_000)),
                                                Some(int_ty),
                                            ),
                                            dec_ty,
                                        )),
                                        is_await: false,
                                        runtime_provided: false,
                                        await_store: None,
                                        size: HirLocalSize::None,
                                    }),
                                    span: sp(),
                                },
                                print_format(
                                    id + 5,
                                    out_sym,
                                    tmpl_line,
                                    expr(id + 9, E::Path(v_def), Some(dec_ty)),
                                    str_ty,
                                ),
                            ],
                            None,
                            sp(),
                        ),
                        catch: Box::new(HirCatch {
                            binding_def_id: e_def,
                            binding_name: e_name,
                            binding_ty: Some(cf_ty),
                            body: HirBlock::simple(print_fault_fields(id + 30, e_def), None, sp()),
                            span: sp(),
                        }),
                    },
                    None,
                )),
                span: sp(),
            }
        },
        // Local catch for float -> decimal overflow.
        {
            let id = 2000;
            let v_def = DefId(id + 10);
            let e_def = DefId(id + 20);
            let v_name = names.intern("d_float");
            let e_name = names.intern("e_float");
            HirStatement {
                id: HirId(id),
                kind: HirStatementKind::Expr(expr(
                    id + 1,
                    E::Handled {
                        body: HirBlock::simple(
                            vec![
                                HirStatement {
                                    id: HirId(id + 2),
                                    kind: HirStatementKind::Local(HirLocal {
                                        def_id: v_def,
                                        name: v_name,
                                        ty: Some(dec_ty),
                                        mutable: false,
                                        init: Some(convert_expr(
                                            id + 3,
                                            expr(
                                                id + 4,
                                                E::Literal(HirLiteral::Float(1e12)),
                                                Some(float_ty),
                                            ),
                                            dec_ty,
                                        )),
                                        is_await: false,
                                        runtime_provided: false,
                                        await_store: None,
                                        size: HirLocalSize::None,
                                    }),
                                    span: sp(),
                                },
                                print_format(
                                    id + 5,
                                    out_sym,
                                    tmpl_line,
                                    expr(id + 9, E::Path(v_def), Some(dec_ty)),
                                    str_ty,
                                ),
                            ],
                            None,
                            sp(),
                        ),
                        catch: Box::new(HirCatch {
                            binding_def_id: e_def,
                            binding_name: e_name,
                            binding_ty: Some(cf_ty),
                            body: HirBlock::simple(print_fault_fields(id + 30, e_def), None, sp()),
                            span: sp(),
                        }),
                    },
                    None,
                )),
                span: sp(),
            }
        },
        // Caller-channel propagation for magnus (inf) -> decimal overflow.
        HirStatement {
            id: HirId(3000),
            kind: HirStatementKind::Expr(expr(
                3001,
                E::Handled {
                    body: HirBlock::simple(
                        vec![print_format(3002, out_sym, tmpl_line, inf_call, str_ty)],
                        None,
                        sp(),
                    ),
                    catch: Box::new(HirCatch {
                        binding_def_id: err_def,
                        binding_name: err_name,
                        binding_ty: Some(cf_ty),
                        body: HirBlock::simple(print_fault_fields(3030, err_def), None, sp()),
                        span: sp(),
                    }),
                },
                None,
            )),
            span: sp(),
        },
    ];
    // Also exercise local decimal-to-decimal overflow through `decimal_store`.
    let d_def = DefId(4010);
    let d_err_def = DefId(4020);
    let d_name = names.intern("d_src");
    let d_out_name = names.intern("d_dst");
    let d_err_name = names.intern("e_dec");
    stmts.push(HirStatement {
        id: HirId(4000),
        kind: HirStatementKind::Expr(expr(
            4001,
            E::Handled {
                body: HirBlock::simple(
                    vec![
                        HirStatement {
                            id: HirId(4002),
                            kind: HirStatementKind::Local(HirLocal {
                                def_id: d_def,
                                name: d_name,
                                ty: Some(dec_ty),
                                mutable: false,
                                init: Some(expr(
                                    4003,
                                    E::Literal(HirLiteral::Int(100_000_000_000)),
                                    Some(dec_ty),
                                )),
                                is_await: false,
                                runtime_provided: false,
                                await_store: None,
                                size: HirLocalSize::None,
                            }),
                            span: sp(),
                        },
                        HirStatement {
                            id: HirId(4004),
                            kind: HirStatementKind::Local(HirLocal {
                                def_id: DefId(4011),
                                name: d_out_name,
                                ty: Some(dec_ty),
                                mutable: false,
                                init: Some(convert_expr(
                                    4005,
                                    expr(4006, E::Path(d_def), Some(dec_ty)),
                                    dec_ty,
                                )),
                                is_await: false,
                                runtime_provided: false,
                                await_store: None,
                                size: HirLocalSize::None,
                            }),
                            span: sp(),
                        },
                        print_format(
                            4007,
                            out_sym,
                            tmpl_line,
                            expr(4012, E::Path(DefId(4011)), Some(dec_ty)),
                            str_ty,
                        ),
                    ],
                    None,
                    sp(),
                ),
                catch: Box::new(HirCatch {
                    binding_def_id: d_err_def,
                    binding_name: d_err_name,
                    binding_ty: Some(cf_ty),
                    body: HirBlock::simple(print_fault_fields(4030, d_err_def), None, sp()),
                    span: sp(),
                }),
            },
            None,
        )),
        span: sp(),
    });

    let hir = HirModule {
        items: vec![
            console_item,
            make_conversio_fault_item(&mut names, str_ty, cf_def),
            inf_fn,
        ],
        entry: Some(HirBlock::simple(stmts, None, sp())),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let code = emit_c(&hir, &names, &types);
    assert!(
        !code.contains("\"textus\""),
        "decimal store failures must not report textus source:\n{code}"
    );
    let run = compile_and_run_sanitized("decimal_store_failures", &code);
    assert!(
        run.status.success(),
        "status={:?}, stderr={}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stderr), "");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        concat!(
            "[ERR017] integer to decimal conversion out of range\n",
            "numerus\n",
            "decimal\n",
            "[ERR017] float to decimal conversion out of range\n",
            "fractus\n",
            "decimal\n",
            "[ERR017] integer to decimal conversion out of range\n",
            "numerus\n",
            "decimal\n",
            "[ERR017] decimal conversion out of range\n",
            "decimal\n",
            "decimal\n",
        )
    );
}
