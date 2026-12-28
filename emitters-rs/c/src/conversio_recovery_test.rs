use crate::CCodegen;
use radix_diagnostics::Span;
use radix_hir::{
    DefId, HirBlock, HirCallArg, HirConversionTarget, HirExpression, HirExpressionKind as E,
    HirFunction, HirId, HirImport, HirImportItem, HirItem, HirItemKind, HirLiteral, HirModule,
    HirParam, HirParamMode, HirStatement, HirStatementKind,
};
use radix_syntax::{CallablePosture, Visibility};
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::process::Command;

const CONSOLE_DEF: DefId = DefId(1);
const RECOVER_DEF: DefId = DefId(2);
const SIBLING_DEF: DefId = DefId(3);
const COMBINE_DEF: DefId = DefId(4);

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

fn make_effect_fn(
    def_id: DefId,
    name: &str,
    label: &str,
    ret: u64,
    id_base: u32,
    names: &mut radix_lexer::Interner,
    out_sym: radix_lexer::Symbol,
    tmpl_line: radix_lexer::Symbol,
    str_ty: TypeId,
    signed_ty: TypeId,
) -> HirItem {
    let fn_name = names.intern(name);
    let label_sym = names.intern(label);
    let print_stmt = print_line(
        id_base,
        out_sym,
        tmpl_line,
        expr(
            id_base + 5,
            E::Literal(HirLiteral::String(label_sym)),
            Some(str_ty),
        ),
        str_ty,
    );
    let ret_stmt = HirStatement {
        id: HirId(id_base + 6),
        kind: HirStatementKind::Return(Some(expr(
            id_base + 7,
            E::Literal(HirLiteral::Int(ret)),
            Some(signed_ty),
        ))),
        span: sp(),
    };
    HirItem {
        id: HirId(id_base + 8),
        def_id,
        annotations: vec![],
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: fn_name,
            type_params: vec![],
            params: vec![],
            cli_args: None,
            ret_ty: Some(signed_ty),
            err_ty: None,
            body: Some(HirBlock::simple(vec![print_stmt, ret_stmt], None, sp())),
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
    }
}

fn make_combine_fn(id_base: u32, names: &mut radix_lexer::Interner, signed_ty: TypeId) -> HirItem {
    let fn_name = names.intern("combine");
    let left_name = names.intern("left");
    let right_name = names.intern("right");
    let left_def = DefId(10);
    let right_def = DefId(11);
    let mul = expr(
        id_base + 1,
        E::Binary(
            radix_hir::HirBinOp::Mul,
            Box::new(expr(id_base + 2, E::Path(left_def), Some(signed_ty))),
            Box::new(expr(
                id_base + 3,
                E::Literal(HirLiteral::Int(10)),
                Some(signed_ty),
            )),
        ),
        Some(signed_ty),
    );
    let add = expr(
        id_base + 4,
        E::Binary(
            radix_hir::HirBinOp::Add,
            Box::new(mul),
            Box::new(expr(id_base + 5, E::Path(right_def), Some(signed_ty))),
        ),
        Some(signed_ty),
    );
    HirItem {
        id: HirId(id_base + 6),
        def_id: COMBINE_DEF,
        annotations: vec![],
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: fn_name,
            type_params: vec![],
            params: vec![
                HirParam {
                    def_id: left_def,
                    name: left_name,
                    ty: signed_ty,
                    mode: HirParamMode::Owned,
                    default: None,
                    optional: false,
                    sponte: false,
                    span: sp(),
                },
                HirParam {
                    def_id: right_def,
                    name: right_name,
                    ty: signed_ty,
                    mode: HirParamMode::Owned,
                    default: None,
                    optional: false,
                    sponte: false,
                    span: sp(),
                },
            ],
            cli_args: None,
            ret_ty: Some(signed_ty),
            err_ty: None,
            body: Some(HirBlock::simple(
                vec![HirStatement {
                    id: HirId(id_base + 7),
                    kind: HirStatementKind::Return(Some(add)),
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
    }
}

fn call_arg(value: HirExpression) -> HirCallArg {
    HirCallArg {
        name: None,
        expr: value,
        spread: false,
        marker: None,
        span: sp(),
    }
}

#[allow(clippy::too_many_arguments)]
fn combine_stmt(
    id_base: u32,
    lit: radix_lexer::Symbol,
    source_ty: TypeId,
    target_ty: TypeId,
    signed_ty: TypeId,
    str_ty: TypeId,
    out_sym: radix_lexer::Symbol,
    tmpl_line: radix_lexer::Symbol,
    params: Vec<radix_lexer::Symbol>,
) -> HirStatement {
    let recover_call = expr(
        id_base + 1,
        E::Call(
            Box::new(expr(id_base + 2, E::Path(RECOVER_DEF), None)),
            vec![],
            vec![],
            None,
        ),
        Some(signed_ty),
    );
    let converted = expr(
        id_base + 3,
        E::Conversion {
            source: Box::new(expr(
                id_base + 4,
                E::Literal(HirLiteral::String(lit)),
                Some(source_ty),
            )),
            target: HirConversionTarget::Type(target_ty),
            route: None,
            params,
            recovery: Some(Box::new(recover_call)),
            implicit: None,
        },
        Some(target_ty),
    );
    let sibling_call = expr(
        id_base + 5,
        E::Call(
            Box::new(expr(id_base + 6, E::Path(SIBLING_DEF), None)),
            vec![],
            vec![],
            None,
        ),
        Some(signed_ty),
    );
    let combine_call = expr(
        id_base + 7,
        E::Call(
            Box::new(expr(id_base + 8, E::Path(COMBINE_DEF), None)),
            vec![],
            vec![call_arg(converted), call_arg(sibling_call)],
            None,
        ),
        Some(signed_ty),
    );
    print_line(id_base + 10, out_sym, tmpl_line, combine_call, str_ty)
}

fn emit_module(cases: &[(&str, bool, Option<&str>)]) -> (String, std::process::Output) {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let signed_ty = types.primitive(Primitive::Signed);
    let one = types.intern_index(IndexExpr::Literal(1));
    let char_ty = types.intern(Type::BoundedString { capacity: one });
    let out_sym = names.intern("out");
    let tmpl_line = names.intern("§\n");

    let mut stmts = Vec::new();
    for (idx, (text, is_char_lit, hint)) in cases.iter().enumerate() {
        let sym = names.intern(text);
        let source_ty = if *is_char_lit { char_ty } else { str_ty };
        let params = hint.map(|h| vec![names.intern(h)]).unwrap_or_default();
        stmts.push(combine_stmt(
            1000 + (idx as u32) * 100,
            sym,
            source_ty,
            signed_ty,
            signed_ty,
            str_ty,
            out_sym,
            tmpl_line,
            params,
        ));
    }

    let hir = HirModule {
        items: vec![
            make_console_import(&mut names),
            make_effect_fn(
                RECOVER_DEF,
                "recover",
                "recovery",
                7,
                100,
                &mut names,
                out_sym,
                tmpl_line,
                str_ty,
                signed_ty,
            ),
            make_effect_fn(
                SIBLING_DEF,
                "sibling",
                "sibling",
                8,
                200,
                &mut names,
                out_sym,
                tmpl_line,
                str_ty,
                signed_ty,
            ),
            make_combine_fn(300, &mut names, signed_ty),
        ],
        entry: Some(HirBlock::simple(stmts, None, sp())),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    use radix_codegen_shared::Codegen;
    let code = CCodegen::new(&hir, &names)
        .generate(&hir, &types, &names)
        .expect("C emission succeeds")
        .code;

    let run = compile_and_run_sanitized("conversio_recovery_sibling", &code);
    (code, run)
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
fn issue_3016_recovery_runs_only_on_failing_sibling_call() {
    let (code, run) = emit_module(&[("x", true, None), ("4", true, None)]);
    assert!(
        code.matches("faber_text_char(").count() == 2,
        "both single-char string literal sites must decode via faber_text_char:\n{code}"
    );
    assert!(
        !code.contains("(uint32_t)(faber_L"),
        "must never cast a string literal pointer to uint32_t:\n{code}"
    );
    assert!(
        code.matches("== FABER_CONV_OK ?").count() == 2
            && code.matches("f_recover(faber_a)").count() == 2,
        "each site must guard f_recover behind its own FABER_CONV_OK check:\n{code}"
    );
    // Verify each call site in main binds the conversion before its sibling and the combine call.
    let mut rest = code
        .find("int main(void)")
        .map(|at| &code[at..])
        .unwrap_or_else(|| panic!("missing main:\n{code}"));
    for _ in 0..2 {
        let conv = rest
            .find("faber_text_char(")
            .unwrap_or_else(|| panic!("missing conversion site:\n{code}"));
        let sibling = rest
            .find("f_sibling(faber_a);")
            .unwrap_or_else(|| panic!("missing sibling binding:\n{code}"));
        let combine = rest
            .find("f_combine(")
            .unwrap_or_else(|| panic!("missing combine call:\n{code}"));
        assert!(
            conv < sibling && sibling < combine,
            "expected conversion < sibling < combine:\n{code}"
        );
        rest = &rest[combine + "f_combine(".len()..];
    }
    assert!(
        run.status.success(),
        "status={:?}, stderr={}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stderr), "");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "recovery\nsibling\n78\nsibling\n48\n"
    );
}

#[test]
fn issue_3016_both_succeed_skips_recovery_and_both_fail_runs_each_once() {
    let (ok_code, ok_run) = emit_module(&[("4", true, None), ("9", true, None)]);
    assert!(
        ok_run.status.success(),
        "status={:?}, stderr={}",
        ok_run.status,
        String::from_utf8_lossy(&ok_run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&ok_run.stderr), "");
    assert_eq!(
        String::from_utf8_lossy(&ok_run.stdout),
        "sibling\n48\nsibling\n98\n",
        "no recovery may run when both conversions succeed:\n{ok_code}"
    );

    let (fail_code, fail_run) = emit_module(&[("x", true, None), ("y", true, None)]);
    assert!(
        fail_run.status.success(),
        "status={:?}, stderr={}",
        fail_run.status,
        String::from_utf8_lossy(&fail_run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&fail_run.stderr), "");
    assert_eq!(
        String::from_utf8_lossy(&fail_run.stdout),
        "recovery\nsibling\n78\nrecovery\nsibling\n78\n",
        "recovery must run once per failing call before its sibling:\n{fail_code}"
    );
}

#[test]
fn issue_3016_single_char_text_radix_code_point_and_text_identity() {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let signed_ty = types.primitive(Primitive::Signed);
    let u32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));
    let one = types.intern_index(IndexExpr::Literal(1));
    let char_ty = types.intern(Type::BoundedString { capacity: one });
    let out_sym = names.intern("out");
    let tmpl_line = names.intern("§\n");
    let sa = names.intern("a");
    let se = names.intern("é");
    let sx = names.intern("x");
    let s4 = names.intern("4");
    let hex = names.intern("hex");
    let code_hint = names.intern("code");

    let stmts = vec![
        // "a" ↦ signed via hex ⊥ recover() => 10 (no recovery)
        combine_stmt(
            1000,
            sa,
            char_ty,
            signed_ty,
            signed_ty,
            str_ty,
            out_sym,
            tmpl_line,
            vec![hex],
        ),
        // "x" (string) ↦ signed ⊥ recover() => 78 (recovery runs)
        combine_stmt(
            1100,
            sx,
            str_ty,
            signed_ty,
            signed_ty,
            str_ty,
            out_sym,
            tmpl_line,
            vec![],
        ),
        // "4" (string) ↦ signed ⊥ recover() => 48 (no recovery)
        combine_stmt(
            1200,
            s4,
            str_ty,
            signed_ty,
            signed_ty,
            str_ty,
            out_sym,
            tmpl_line,
            vec![],
        ),
        // "a" (BoundedString(1)) ↦ u32 via code => 97
        print_line(
            1300,
            out_sym,
            tmpl_line,
            expr(
                1310,
                E::Conversion {
                    source: Box::new(expr(
                        1311,
                        E::Literal(HirLiteral::String(sa)),
                        Some(char_ty),
                    )),
                    target: HirConversionTarget::Type(u32_ty),
                    route: None,
                    params: vec![code_hint],
                    recovery: None,
                    implicit: None,
                },
                Some(u32_ty),
            ),
            str_ty,
        ),
        // "é" (BoundedString(1)) ↦ string => "é"
        print_line(
            1400,
            out_sym,
            tmpl_line,
            expr(
                1410,
                E::Conversion {
                    source: Box::new(expr(
                        1411,
                        E::Literal(HirLiteral::String(se)),
                        Some(char_ty),
                    )),
                    target: HirConversionTarget::Type(str_ty),
                    route: None,
                    params: vec![],
                    recovery: None,
                    implicit: None,
                },
                Some(str_ty),
            ),
            str_ty,
        ),
    ];

    let hir = HirModule {
        items: vec![
            make_console_import(&mut names),
            make_effect_fn(
                RECOVER_DEF,
                "recover",
                "recovery",
                7,
                100,
                &mut names,
                out_sym,
                tmpl_line,
                str_ty,
                signed_ty,
            ),
            make_effect_fn(
                SIBLING_DEF,
                "sibling",
                "sibling",
                8,
                200,
                &mut names,
                out_sym,
                tmpl_line,
                str_ty,
                signed_ty,
            ),
            make_combine_fn(300, &mut names, signed_ty),
        ],
        entry: Some(HirBlock::simple(stmts, None, sp())),
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    use radix_codegen_shared::Codegen;
    let code = CCodegen::new(&hir, &names)
        .generate(&hir, &types, &names)
        .expect("C emission succeeds")
        .code;
    assert!(
        !code.contains("(uint32_t)(faber_L"),
        "must never cast a string literal pointer to uint32_t:\n{code}"
    );
    assert!(
        code.contains("faber_try_text_int("),
        "radix-hinted and plain text conversions must call faber_try_text_int:\n{code}"
    );
    let run = compile_and_run_sanitized("conversio_recovery_controls", &code);
    assert!(
        run.status.success(),
        "status={:?}, stderr={}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&run.stderr), "");
    assert_eq!(
        String::from_utf8_lossy(&run.stdout),
        "sibling\n108\nrecovery\nsibling\n78\nsibling\n48\n97\né\n"
    );
}
