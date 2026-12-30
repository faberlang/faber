use crate::CCodegen;
use radix_diagnostics::Span;
use radix_hir::{
    DefId, HirArrayElement, HirBlock, HirExpression, HirExpressionKind as E, HirFunction, HirId,
    HirItem, HirItemKind, HirLiteral, HirLocal, HirLocalSize, HirModule, HirParam, HirParamMode,
    HirStatement, HirStatementKind,
};
use radix_syntax::CallablePosture;
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::process::Command;

fn expr(kind: E, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind,
        ty,
        span: Span::new(0, 1),
    }
}

fn f32_lit(value: f64, ty: TypeId) -> HirArrayElement {
    HirArrayElement::Expr(expr(E::Literal(HirLiteral::Float(value)), Some(ty)))
}

fn bool_lit(value: bool, ty: TypeId) -> HirArrayElement {
    HirArrayElement::Expr(expr(E::Literal(HirLiteral::Bool(value)), Some(ty)))
}

fn make_fn(
    def_id: u32,
    name: radix_lexer::Symbol,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    body: HirBlock,
) -> HirItem {
    let span = Span::new(0, 1);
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
        span,
    }
}

fn make_format_fn(
    def_id: u32,
    fn_name: radix_lexer::Symbol,
    param_name: radix_lexer::Symbol,
    param_ty: TypeId,
    template: radix_lexer::Symbol,
    str_ty: TypeId,
) -> HirItem {
    let span = Span::new(0, 1);
    let param_def = DefId(def_id + 100);
    let param = HirParam {
        def_id: param_def,
        name: param_name,
        ty: param_ty,
        mode: HirParamMode::Owned,
        default: None,
        optional: false,
        sponte: false,
        span,
    };
    let ret = HirStatement {
        id: HirId(def_id + 200),
        kind: HirStatementKind::Return(Some(expr(
            E::FormatCall(template, vec![expr(E::Path(param_def), Some(param_ty))]),
            Some(str_ty),
        ))),
        span,
    };
    make_fn(
        def_id,
        fn_name,
        vec![param],
        str_ty,
        HirBlock::simple(vec![ret], None, span),
    )
}

#[test]
fn vector_and_matrix_show_seal_text_headers_for_join_and_single_hole() {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let bool_ty = types.primitive(Primitive::Bool);
    let str_ty = types.primitive(Primitive::String);
    let d4 = types.intern_index(IndexExpr::Literal(4));
    let d2 = types.intern_index(IndexExpr::Literal(2));
    let s4 = types.intern_index(IndexExpr::Tuple(vec![d4]));
    let s2 = types.intern_index(IndexExpr::Tuple(vec![d2]));
    let s2x2 = types.intern_index(IndexExpr::Tuple(vec![d2, d2]));
    let vec_f32_ty = types.intern(Type::Vector(f32_ty, s4));
    let vec_bool_ty = types.intern(Type::Vector(bool_ty, s2));
    let mat_f32_ty = types.intern(Type::Matrix(f32_ty, s2x2));

    let tmpl_line = names.intern("§\n");
    let tmpl_only = names.intern("§");
    let p_name = names.intern("x");
    let f_vec_line = names.intern("vec_line");
    let f_vec_only = names.intern("vec_only");
    let f_bool_line = names.intern("bool_line");
    let f_mat_line = names.intern("mat_line");
    let f_mat_only = names.intern("mat_only");
    let f_build = names.intern("build_and_show");

    let span = Span::new(0, 1);
    let vec_zero = expr(
        E::Array(vec![
            f32_lit(0.0, f32_ty),
            f32_lit(0.0, f32_ty),
            f32_lit(0.0, f32_ty),
            f32_lit(0.0, f32_ty),
        ]),
        Some(vec_f32_ty),
    );
    let mat_zero = expr(
        E::Array(vec![
            HirArrayElement::Expr(expr(
                E::Array(vec![f32_lit(0.0, f32_ty), f32_lit(0.0, f32_ty)]),
                None,
            )),
            HirArrayElement::Expr(expr(
                E::Array(vec![f32_lit(0.0, f32_ty), f32_lit(0.0, f32_ty)]),
                None,
            )),
        ]),
        Some(mat_f32_ty),
    );
    let mat_nonempty = expr(
        E::Array(vec![
            HirArrayElement::Expr(expr(
                E::Array(vec![f32_lit(1.5, f32_ty), f32_lit(-2.0, f32_ty)]),
                None,
            )),
            HirArrayElement::Expr(expr(
                E::Array(vec![f32_lit(3.25, f32_ty), f32_lit(0.0, f32_ty)]),
                None,
            )),
        ]),
        Some(mat_f32_ty),
    );
    let vec_bool = expr(
        E::Array(vec![bool_lit(true, bool_ty), bool_lit(false, bool_ty)]),
        Some(vec_bool_ty),
    );
    let build_fn = {
        let l_ve = DefId(501);
        let l_me = DefId(502);
        let l_mn = DefId(503);
        let l_vb = DefId(504);
        let stmts = vec![
            HirStatement {
                id: HirId(510),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: l_ve,
                    name: names.intern("ve"),
                    ty: Some(vec_f32_ty),
                    init: Some(vec_zero),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: HirLocalSize::None,
                }),
                span,
            },
            HirStatement {
                id: HirId(511),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: l_me,
                    name: names.intern("me"),
                    ty: Some(mat_f32_ty),
                    init: Some(mat_zero),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: HirLocalSize::None,
                }),
                span,
            },
            HirStatement {
                id: HirId(512),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: l_mn,
                    name: names.intern("mn"),
                    ty: Some(mat_f32_ty),
                    init: Some(mat_nonempty),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: HirLocalSize::None,
                }),
                span,
            },
            HirStatement {
                id: HirId(513),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: l_vb,
                    name: names.intern("vb"),
                    ty: Some(vec_bool_ty),
                    init: Some(vec_bool),
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: HirLocalSize::None,
                }),
                span,
            },
            HirStatement {
                id: HirId(514),
                kind: HirStatementKind::Return(Some(expr(
                    E::FormatCall(
                        names.intern("§\n§\n§\n§\n"),
                        vec![
                            expr(E::Path(l_ve), Some(vec_f32_ty)),
                            expr(E::Path(l_me), Some(mat_f32_ty)),
                            expr(E::Path(l_mn), Some(mat_f32_ty)),
                            expr(E::Path(l_vb), Some(vec_bool_ty)),
                        ],
                    ),
                    Some(str_ty),
                ))),
                span,
            },
        ];
        make_fn(
            6,
            f_build,
            vec![],
            str_ty,
            HirBlock::simple(stmts, None, span),
        )
    };

    let module = HirModule {
        items: vec![
            make_format_fn(1, f_vec_line, p_name, vec_f32_ty, tmpl_line, str_ty),
            make_format_fn(2, f_vec_only, p_name, vec_f32_ty, tmpl_only, str_ty),
            make_format_fn(3, f_bool_line, p_name, vec_bool_ty, tmpl_line, str_ty),
            make_format_fn(4, f_mat_line, p_name, mat_f32_ty, tmpl_line, str_ty),
            make_format_fn(5, f_mat_only, p_name, mat_f32_ty, tmpl_only, str_ty),
            build_fn,
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let codegen = CCodegen::new(&module, &names);
    let unit = codegen
        .generate_package_unit(&module, &types, true)
        .expect("emit C unit");
    let code = unit.code;
    assert!(
        code.contains("faber_text_from_cstr(faber_a, faber_vector_f32x4_text("),
        "vector show must seal text header:\n{code}"
    );
    assert!(
        code.contains("faber_text_from_cstr(faber_a, faber_vector_bool_show("),
        "bool vector show must seal text header:\n{code}"
    );
    assert!(
        code.contains("faber_text_from_cstr(faber_a, faber_matrix_f32x2x2_text("),
        "matrix show must seal text header:\n{code}"
    );

    let (code_no_main, _) = code
        .split_once("int main(void) {")
        .expect("strip generated empty main");
    let dir = tempfile::tempdir().expect("tempdir");
    let src_path = dir.path().join("driver.c");
    let bin_path = dir.path().join("driver");
    let driver = format!(
        "{code_no_main}\n\
         int main(void) {{\n\
             faber_arena arena = {{0}};\n\
             faber_vector_f32x4 ve = {{ .lanes = {{0.0f, 0.0f, 0.0f, 0.0f}} }};\n\
             faber_vector_boolx2 vb = {{ .lanes = {{true, false}} }};\n\
             faber_matrix_f32x2x2 me = {{ .cells = {{0.0f, 0.0f, 0.0f, 0.0f}} }};\n\
             faber_matrix_f32x2x2 mn = {{ .cells = {{1.5f, -2.0f, 3.25f, 0.0f}} }};\n\
             faber_text s = f_vec_only(&arena, ve);\n\
             if (faber_text_hdr(s)->bytes != 20 || faber_text_hdr(s)->cps != 20) return 1;\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout); fputc('\\n', stdout);\n\
             s = f_mat_only(&arena, mn);\n\
             if (faber_text_hdr(s)->bytes != 26 || faber_text_hdr(s)->cps != 26) return 2;\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout); fputc('\\n', stdout);\n\
             for (int i = 0; i < 3; i++) {{\n\
                 faber_text row = f_vec_line(&arena, ve);\n\
                 fwrite(row, 1, (size_t)faber_text_hdr(row)->bytes, stdout);\n\
                 row = f_mat_line(&arena, me);\n\
                 fwrite(row, 1, (size_t)faber_text_hdr(row)->bytes, stdout);\n\
                 row = f_mat_line(&arena, mn);\n\
                 fwrite(row, 1, (size_t)faber_text_hdr(row)->bytes, stdout);\n\
                 row = f_bool_line(&arena, vb);\n\
                 fwrite(row, 1, (size_t)faber_text_hdr(row)->bytes, stdout);\n\
             }}\n\
             s = f_build_and_show(&arena);\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout);\n\
             return 0;\n\
         }}\n"
    );
    std::fs::write(&src_path, driver).expect("write driver.c");
    let runtime_dir = format!("{}/runtime/c", env!("CARGO_MANIFEST_DIR"));
    let cc = Command::new("clang")
        .args([
            "-O0",
            "-g",
            "-pthread",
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
        "clang failed: {}",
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
[0.0, 0.0, 0.0, 0.0]
[[1.5, -2.0], [3.25, 0.0]]
[0.0, 0.0, 0.0, 0.0]
[[0.0, 0.0], [0.0, 0.0]]
[[1.5, -2.0], [3.25, 0.0]]
[verum, falsum]
[0.0, 0.0, 0.0, 0.0]
[[0.0, 0.0], [0.0, 0.0]]
[[1.5, -2.0], [3.25, 0.0]]
[verum, falsum]
[0.0, 0.0, 0.0, 0.0]
[[0.0, 0.0], [0.0, 0.0]]
[[1.5, -2.0], [3.25, 0.0]]
[verum, falsum]
[0.0, 0.0, 0.0, 0.0]
[[0.0, 0.0], [0.0, 0.0]]
[[1.5, -2.0], [3.25, 0.0]]
[verum, falsum]
";
    assert_eq!(
        String::from_utf8(run.stdout).expect("utf-8 stdout"),
        expected
    );
}

#[test]
fn single_scalar_text_literal_in_template_avoids_char_cast() {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let d1 = types.intern_index(IndexExpr::Literal(1));
    let d3 = types.intern_index(IndexExpr::Literal(3));
    let char_ty = types.intern(Type::BoundedString { capacity: d1 });
    let text3_ty = types.intern(Type::BoundedString { capacity: d3 });
    let span = Span::new(0, 1);

    let tmpl_line = names.intern("§\n");
    let tmpl_only = names.intern("§");
    let tmpl_ok = names.intern("ok");
    let escaped_a = names.intern(r"\u{41}");
    let escaped_aeb = names.intern(r"a\u{e9}b");

    let ret_format =
        |id: u32, name: &str, tmpl, arg: HirExpression, names: &mut radix_lexer::Interner| {
            let fn_name = names.intern(name);
            let ret = HirStatement {
                id: HirId(id + 200),
                kind: HirStatementKind::Return(Some(expr(
                    E::FormatCall(tmpl, vec![arg]),
                    Some(str_ty),
                ))),
                span,
            };
            make_fn(
                id,
                fn_name,
                vec![],
                str_ty,
                HirBlock::simple(vec![ret], None, span),
            )
        };

    // Single-hole template holding a 1-scalar string literal must not request arena allocation.
    let single_module = HirModule {
        items: vec![ret_format(
            1,
            "single_scalar_only",
            tmpl_only,
            expr(E::Literal(HirLiteral::String(escaped_a)), Some(char_ty)),
            &mut names,
        )],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let single_unit = CCodegen::new(&single_module, &names)
        .generate_package_unit(&single_module, &types, false)
        .expect("emit single-hole C unit");
    assert!(
        !single_unit.allocates,
        "single-hole Value::Text literal must not force arena allocation:\n{}",
        single_unit.code
    );
    assert!(
        !single_unit.code.contains("faber_char_text("),
        "single-hole Value::Text literal must not call faber_char_text:\n{}",
        single_unit.code
    );
    assert!(
        !single_unit.code.contains("(uint32_t)(faber_"),
        "single-hole Value::Text literal must not cast pointer to uint32_t:\n{}",
        single_unit.code
    );

    let module = HirModule {
        items: vec![
            ret_format(
                1,
                "single_scalar_line",
                tmpl_line,
                expr(E::Literal(HirLiteral::String(escaped_a)), Some(char_ty)),
                &mut names,
            ),
            ret_format(
                2,
                "single_scalar_only",
                tmpl_only,
                expr(E::Literal(HirLiteral::String(escaped_a)), Some(char_ty)),
                &mut names,
            ),
            ret_format(
                3,
                "multi_scalar_line",
                tmpl_line,
                expr(E::Literal(HirLiteral::String(escaped_aeb)), Some(text3_ty)),
                &mut names,
            ),
            ret_format(
                4,
                "unused_single_scalar",
                tmpl_ok,
                expr(E::Literal(HirLiteral::String(escaped_a)), Some(char_ty)),
                &mut names,
            ),
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let unit = CCodegen::new(&module, &names)
        .generate_package_unit(&module, &types, true)
        .expect("emit C unit");
    let code = unit.code;
    assert!(
        !code.contains("faber_char_text("),
        "Value::Text literals typed as Ty::Char must not call faber_char_text:\n{code}"
    );
    assert!(
        !code.contains("(uint32_t)(faber_"),
        "Value::Text literals typed as Ty::Char must not cast pointer to uint32_t:\n{code}"
    );

    let (code_no_main, _) = code
        .split_once("int main(void) {")
        .expect("strip generated empty main");
    let dir = tempfile::tempdir().expect("tempdir");
    let src_path = dir.path().join("driver.c");
    let bin_path = dir.path().join("driver");
    let driver = format!(
        "{code_no_main}\n\
         int main(void) {{\n\
             faber_arena arena = {{0}};\n\
             faber_text s = f_single_scalar_line(&arena);\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout);\n\
             s = f_single_scalar_only(&arena);\n\
             if (faber_text_hdr(s)->bytes != 1 || faber_text_hdr(s)->cps != 1) return 1;\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout); fputc('\\n', stdout);\n\
             s = f_multi_scalar_line(&arena);\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout);\n\
             s = f_unused_single_scalar(&arena);\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout); fputc('\\n', stdout);\n\
             return 0;\n\
         }}\n"
    );
    std::fs::write(&src_path, driver).expect("write driver.c");
    let runtime_dir = format!("{}/runtime/c", env!("CARGO_MANIFEST_DIR"));
    let cc = Command::new("clang")
        .args([
            "-O0",
            "-g",
            "-pthread",
            "-Werror=pointer-to-int-cast",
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
        "clang failed: {}\n--- code ---\n{code}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&bin_path).output().expect("run driver");
    assert!(
        run.status.success(),
        "driver exited {:?}: {}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8(run.stdout).expect("utf-8 stdout"),
        "A\nA\naéb\nok\n"
    );
}

#[test]
fn char_scalar_in_template_still_uses_faber_char_text() {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let d1 = types.intern_index(IndexExpr::Literal(1));
    let char_ty = types.intern(Type::BoundedString { capacity: d1 });
    let span = Span::new(0, 1);

    let tmpl_line = names.intern("§\n");
    let tmpl_only = names.intern("§");
    let p_name = names.intern("ch");
    let f_line = names.intern("char_line");
    let f_only = names.intern("char_only");
    let f_ascii = names.intern("ascii_line");
    let ascii_a = names.intern("A");

    let ascii_fn = make_fn(
        3,
        f_ascii,
        vec![],
        str_ty,
        HirBlock::simple(
            vec![HirStatement {
                id: HirId(203),
                kind: HirStatementKind::Return(Some(expr(
                    E::FormatCall(
                        tmpl_line,
                        vec![expr(E::Literal(HirLiteral::Ascii(ascii_a)), Some(char_ty))],
                    ),
                    Some(str_ty),
                ))),
                span,
            }],
            None,
            span,
        ),
    );

    let module = HirModule {
        items: vec![
            make_format_fn(1, f_line, p_name, char_ty, tmpl_line, str_ty),
            make_format_fn(2, f_only, p_name, char_ty, tmpl_only, str_ty),
            ascii_fn,
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let unit = CCodegen::new(&module, &names)
        .generate_package_unit(&module, &types, true)
        .expect("emit C unit");
    let code = unit.code;
    assert_eq!(
        code.matches("faber_char_text(faber_a, (uint32_t)(").count(),
        3,
        "scalar Ty::Char operands must continue emitting faber_char_text:\n{code}"
    );

    let (code_no_main, _) = code
        .split_once("int main(void) {")
        .expect("strip generated empty main");
    let dir = tempfile::tempdir().expect("tempdir");
    let src_path = dir.path().join("driver.c");
    let bin_path = dir.path().join("driver");
    let driver = format!(
        "{code_no_main}\n\
         int main(void) {{\n\
             faber_arena arena = {{0}};\n\
             faber_text s = f_char_only(&arena, 0x41u);\n\
             if (faber_text_hdr(s)->bytes != 1 || faber_text_hdr(s)->cps != 1) return 1;\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout); fputc('\\n', stdout);\n\
             s = f_char_line(&arena, 0xE9u);\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout);\n\
             s = f_char_line(&arena, 0x20ACu);\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout);\n\
             s = f_char_line(&arena, 0x1F600u);\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout);\n\
             s = f_ascii_line(&arena);\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout);\n\
             return 0;\n\
         }}\n"
    );
    std::fs::write(&src_path, driver).expect("write driver.c");
    let runtime_dir = format!("{}/runtime/c", env!("CARGO_MANIFEST_DIR"));
    let cc = Command::new("clang")
        .args([
            "-O0",
            "-g",
            "-pthread",
            "-Werror=pointer-to-int-cast",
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
        "clang failed: {}\n--- code ---\n{code}",
        String::from_utf8_lossy(&cc.stderr)
    );
    let run = Command::new(&bin_path).output().expect("run driver");
    assert!(
        run.status.success(),
        "driver exited {:?}: {}",
        run.status,
        String::from_utf8_lossy(&run.stderr)
    );
    assert_eq!(
        String::from_utf8(run.stdout).expect("utf-8 stdout"),
        "A\né\n€\n😀\nA\n"
    );
}
