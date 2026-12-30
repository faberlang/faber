use crate::CCodegen;
use radix_diagnostics::Span;
use radix_hir::{
    DefId, HirBlock, HirCatch, HirConversionTarget, HirExpression, HirExpressionKind as E,
    HirField, HirFunction, HirId, HirItem, HirItemKind, HirLiteral, HirLocal, HirLocalSize,
    HirModule, HirParam, HirParamMode, HirStatement, HirStatementKind, HirStruct,
};
use radix_syntax::CallablePosture;
use radix_types::{BitsWidth, Primitive, Type, TypeId, TypeTable};
use std::process::Command;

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

fn make_fn(
    def_id: u32,
    name: radix_lexer::Symbol,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    body: HirBlock,
) -> HirItem {
    HirItem {
        id: HirId(def_id),
        def_id: DefId(def_id),
        annotations: vec![],
        kind: HirItemKind::Function(Box::new(HirFunction {
            name,
            type_params: vec![],
            params,
            cli_args: None,
            ret_ty: Some(ret_ty),
            err_ty: None,
            body: Some(body),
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

fn field(def_id: u32, name: radix_lexer::Symbol, ty: TypeId) -> HirField {
    HirField {
        def_id: DefId(def_id),
        name,
        ty,
        modifier: None,
        sponte: false,
        annotations: vec![],
        init: None,
        span: sp(),
    }
}

fn param(def_id: u32, name: radix_lexer::Symbol, ty: TypeId) -> HirParam {
    HirParam {
        def_id: DefId(def_id),
        name,
        ty,
        mode: HirParamMode::Owned,
        default: None,
        optional: false,
        sponte: false,
        span: sp(),
    }
}

fn regex_conv(id: u32, source: HirExpression, regex_ty: TypeId) -> HirExpression {
    expr(
        id,
        E::Conversion {
            route: None,
            source: Box::new(source),
            target: HirConversionTarget::Type(regex_ty),
            params: vec![],
            recovery: None,
            implicit: None,
        },
        Some(regex_ty),
    )
}

#[test]
fn display_and_regex_fixes_match_oracles() {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let regex_ty = types.primitive(Primitive::Regex);
    let b8_ty = types.intern(Type::Bits(BitsWidth::B8));
    let b16_ty = types.intern(Type::Bits(BitsWidth::B16));
    let b32_ty = types.intern(Type::Bits(BitsWidth::B32));
    let b64_ty = types.intern(Type::Bits(BitsWidth::B64));
    let reg_def = DefId(10);
    let reg_ty = types.intern(Type::Struct(reg_def));
    let all_bits_def = DefId(11);
    let all_bits_ty = types.intern(Type::Struct(all_bits_def));

    let reg_name = names.intern("Reg");
    let value_sym = names.intern("value");
    let all_bits_name = names.intern("AllBits");
    let a_sym = names.intern("a");
    let b_sym = names.intern("b");
    let c_sym = names.intern("c");
    let d_sym = names.intern("d");

    let pat_sym = names.intern("pat");
    let v_sym = names.intern("v");
    let err_sym = names.intern("err");
    let accepted_sym = names.intern("accepted");
    let r_sym = names.intern("r");
    let tmpl_hole = names.intern("§");
    let tmpl_empty = names.intern("");
    let fn_show_regex = names.intern("show_regex");
    let fn_catch_regex = names.intern("catch_regex");
    let fn_empty_tmpl = names.intern("empty_tmpl");
    let fn_show_reg = names.intern("show_reg");
    let fn_show_all_bits = names.intern("show_all_bits");

    let reg_item = HirItem {
        id: HirId(10),
        def_id: reg_def,
        annotations: vec![],
        kind: HirItemKind::Struct(HirStruct {
            name: reg_name,
            type_params: vec![],
            fields: vec![field(101, value_sym, b16_ty)],
            methods: vec![],
            implements: vec![],
        }),
        span: sp(),
    };

    let all_bits_item = HirItem {
        id: HirId(11),
        def_id: all_bits_def,
        annotations: vec![],
        kind: HirItemKind::Struct(HirStruct {
            name: all_bits_name,
            type_params: vec![],
            fields: vec![
                field(111, a_sym, b8_ty),
                field(112, b_sym, b16_ty),
                field(113, c_sym, b32_ty),
                field(114, d_sym, b64_ty),
            ],
            methods: vec![],
            implements: vec![],
        }),
        span: sp(),
    };

    let show_regex_fn = make_fn(
        20,
        fn_show_regex,
        vec![param(201, pat_sym, str_ty)],
        str_ty,
        HirBlock::simple(
            vec![
                HirStatement {
                    id: HirId(202),
                    kind: HirStatementKind::Local(HirLocal {
                        def_id: DefId(203),
                        name: v_sym,
                        ty: Some(regex_ty),
                        init: Some(regex_conv(
                            204,
                            expr(205, E::Path(DefId(201)), Some(str_ty)),
                            regex_ty,
                        )),
                        mutable: false,
                        is_await: false,
                        runtime_provided: false,
                        await_store: None,
                        size: HirLocalSize::None,
                    }),
                    span: sp(),
                },
                HirStatement {
                    id: HirId(206),
                    kind: HirStatementKind::Return(Some(expr(
                        207,
                        E::FormatCall(
                            tmpl_hole,
                            vec![expr(208, E::Path(DefId(203)), Some(regex_ty))],
                        ),
                        Some(str_ty),
                    ))),
                    span: sp(),
                },
            ],
            None,
            sp(),
        ),
    );

    let catch_regex_fn = make_fn(
        30,
        fn_catch_regex,
        vec![param(301, pat_sym, str_ty)],
        str_ty,
        HirBlock::simple(
            vec![HirStatement {
                id: HirId(302),
                kind: HirStatementKind::Expr(expr(
                    303,
                    E::Handled {
                        body: HirBlock::simple(
                            vec![
                                HirStatement {
                                    id: HirId(304),
                                    kind: HirStatementKind::Expr(regex_conv(
                                        305,
                                        expr(306, E::Path(DefId(301)), Some(str_ty)),
                                        regex_ty,
                                    )),
                                    span: sp(),
                                },
                                HirStatement {
                                    id: HirId(307),
                                    kind: HirStatementKind::Return(Some(expr(
                                        308,
                                        E::Literal(HirLiteral::String(accepted_sym)),
                                        Some(str_ty),
                                    ))),
                                    span: sp(),
                                },
                            ],
                            None,
                            sp(),
                        ),
                        catch: Box::new(HirCatch {
                            binding_def_id: DefId(309),
                            binding_name: err_sym,
                            binding_ty: Some(str_ty),
                            body: HirBlock::simple(
                                vec![HirStatement {
                                    id: HirId(310),
                                    kind: HirStatementKind::Return(Some(expr(
                                        311,
                                        E::Path(DefId(309)),
                                        Some(str_ty),
                                    ))),
                                    span: sp(),
                                }],
                                None,
                                sp(),
                            ),
                            span: sp(),
                        }),
                    },
                    None,
                )),
                span: sp(),
            }],
            None,
            sp(),
        ),
    );

    let empty_tmpl_fn = make_fn(
        40,
        fn_empty_tmpl,
        vec![],
        str_ty,
        HirBlock::simple(
            vec![HirStatement {
                id: HirId(401),
                kind: HirStatementKind::Return(Some(expr(
                    402,
                    E::FormatCall(tmpl_empty, vec![]),
                    Some(str_ty),
                ))),
                span: sp(),
            }],
            None,
            sp(),
        ),
    );

    let show_reg_fn = make_fn(
        50,
        fn_show_reg,
        vec![param(501, r_sym, reg_ty)],
        str_ty,
        HirBlock::simple(
            vec![HirStatement {
                id: HirId(502),
                kind: HirStatementKind::Return(Some(expr(
                    503,
                    E::FormatCall(
                        tmpl_hole,
                        vec![expr(504, E::Path(DefId(501)), Some(reg_ty))],
                    ),
                    Some(str_ty),
                ))),
                span: sp(),
            }],
            None,
            sp(),
        ),
    );

    let show_all_bits_fn = make_fn(
        60,
        fn_show_all_bits,
        vec![param(601, r_sym, all_bits_ty)],
        str_ty,
        HirBlock::simple(
            vec![HirStatement {
                id: HirId(602),
                kind: HirStatementKind::Return(Some(expr(
                    603,
                    E::FormatCall(
                        tmpl_hole,
                        vec![expr(604, E::Path(DefId(601)), Some(all_bits_ty))],
                    ),
                    Some(str_ty),
                ))),
                span: sp(),
            }],
            None,
            sp(),
        ),
    );

    let program = HirModule {
        items: vec![
            reg_item,
            all_bits_item,
            show_regex_fn,
            catch_regex_fn,
            empty_tmpl_fn,
            show_reg_fn,
            show_all_bits_fn,
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let code = CCodegen::new(&program, &names)
        .generate_package_unit(&program, &types, true)
        .expect("emit C for display and regex regression test")
        .code;
    assert!(
        code.contains("faber_regex_display(faber_a,"),
        "expected arena-backed faber_regex_display call in emitted C:\n{code}"
    );
    assert!(
        code.contains("FABER_TEXT_LITERAL(faber_L") && !code.contains("return \"\";"),
        "expected pooled empty template literal in emitted C:\n{code}"
    );
    assert!(
        code.contains("faber_bits_text(faber_a, (uint64_t)("),
        "expected faber_bits_text for genus bN fields in emitted C:\n{code}"
    );

    let (code_no_main, _) = code
        .split_once("int main(void) {")
        .expect("strip generated empty main");

    let dir = std::env::temp_dir().join(format!("faber-c-display-regex-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let src_path = dir.join("driver.c");
    let bin_path = dir.join("driver");
    let driver = format!(
        "{code_no_main}\n\
         static void print_text(faber_text s) {{\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout);\n\
             fputc('\\n', stdout);\n\
         }}\n\
         int main(void) {{\n\
             faber_arena arena = {{0}};\n\
             FABER_TEXT_LITERAL(pat_ok, \"\\\\d+\", 3, 3);\n\
             FABER_TEXT_LITERAL(pat_atomic, \"(?>a)\", 5, 5);\n\
             FABER_TEXT_LITERAL(ante, \"ante\", 4, 4);\n\
             FABER_TEXT_LITERAL(post, \"post\", 4, 4);\n\
             faber_text shown_re = f_show_regex(&arena, pat_ok.s);\n\
             if (faber_text_hdr(shown_re)->bytes != 3 || faber_text_hdr(shown_re)->cps != 3) return 1;\n\
             print_text(shown_re);\n\
             const char *err = f_catch_regex(&arena, pat_atomic.s);\n\
             const char *colon = strchr(err, ':');\n\
             if (colon == NULL) return 2;\n\
             fwrite(err, 1, (size_t)(colon - err), stdout);\n\
             fputc('\\n', stdout);\n\
             faber_text empty = f_empty_tmpl(&arena);\n\
             if (faber_text_hdr(empty)->bytes != 0 || faber_text_hdr(empty)->cps != 0) return 3;\n\
             print_text(ante.s);\n\
             print_text(empty);\n\
             print_text(post.s);\n\
             g_Reg reg = {{ .m_value = 127 }};\n\
             print_text(f_show_reg(&arena, &reg));\n\
             g_AllBits all = {{ .m_a = 127, .m_b = 127, .m_c = 127, .m_d = 127 }};\n\
             print_text(f_show_all_bits(&arena, &all));\n\
             return 0;\n\
         }}\n"
    );
    std::fs::write(&src_path, &driver).expect("write driver.c");
    let runtime_dir = format!("{}/runtime/c", env!("CARGO_MANIFEST_DIR"));
    let compiler = std::env::var_os("CC").unwrap_or_else(|| "cc".into());
    let cc = Command::new(compiler)
        .args([
            "-std=gnu11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-fsanitize=address,undefined",
            "-I",
            &runtime_dir,
            src_path.to_str().expect("utf-8 src path"),
            "-lm",
            "-o",
            bin_path.to_str().expect("utf-8 bin path"),
        ])
        .output()
        .expect("compile driver.c");
    assert!(
        cc.status.success(),
        "cc failed:\n{}\n--- emitted C ---\n{code}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&bin_path).output().expect("run driver");
    assert!(
        run.status.success(),
        "driver exited {:?}: {}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    let expected = "\
\\d+
atomic_group
ante

post
Reg { value = 0x007f }
AllBits { a = 0x7f, b = 0x007f, c = 0x0000007f, d = 0x000000000000007f }
";
    assert_eq!(
        String::from_utf8(run.stdout).expect("utf-8 stdout"),
        expected
    );
    let _ = std::fs::remove_dir_all(&dir);
}
