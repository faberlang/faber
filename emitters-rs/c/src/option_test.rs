use crate::CCodegen;
use radix_codegen_shared::Codegen;
use radix_diagnostics::Span;
use radix_hir::{
    DefId, HirBlock, HirExpression, HirExpressionKind as E, HirFunction, HirId, HirItem,
    HirItemKind, HirModule, HirParam, HirParamMode, HirStatement, HirStatementKind,
};
use radix_syntax::CallablePosture;
use radix_types::{IndexExpr, Primitive, Type, TypeId, TypeTable};
use std::process::Command;

fn expr(kind: E, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind,
        ty,
        span: Span::new(0, 1),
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
    HirItem {
        id: HirId(def_id),
        def_id: DefId(def_id),
        annotations: vec![],
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: fn_name,
            type_params: vec![],
            params: vec![param],
            cli_args: None,
            ret_ty: Some(str_ty),
            err_ty: None,
            body: Some(HirBlock::simple(vec![ret], None, span)),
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

#[test]
fn optional_char_show_allocates_text_header_for_join_and_single_hole() {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let d1 = types.intern_index(IndexExpr::Literal(1));
    let char_ty = types.intern(Type::BoundedString { capacity: d1 });
    let opt_char_ty = types.intern(Type::Option(char_ty));

    let tmpl_line = names.intern("§\n");
    let tmpl_only = names.intern("§");
    let p_name = names.intern("ch");
    let f_line = names.intern("f_opt_char_line");
    let f_only = names.intern("f_opt_char_only");

    // Emit single-hole only first with `arena = false` to verify Helper::TextAlloc
    // reports allocation need so callers/generate() re-emit with the arena ABI.
    let single_module = HirModule {
        items: vec![make_format_fn(
            1,
            f_only,
            p_name,
            opt_char_ty,
            tmpl_only,
            str_ty,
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
        single_unit.allocates,
        "Helper::TextAlloc must mark single-hole optional char unit as allocating"
    );
    assert!(
        single_unit
            .code
            .contains("faber_char_text(faber_a, (uint32_t)("),
        "single-hole optional char show must allocate arena text:\n{}",
        single_unit.code
    );
    assert!(
        !single_unit.code.contains("faber_char_text_into("),
        "single-hole optional char show must not return scratch stack buffer:\n{}",
        single_unit.code
    );
    let single_twopass = CCodegen::new(&single_module, &names)
        .generate(&single_module, &types, &names)
        .expect("two-pass emit single-hole C unit");
    assert!(
        single_twopass
            .code
            .contains("f_f_opt_char_only(faber_arena *faber_a,"),
        "two-pass generate() must enable arena ABI for single-hole optional char:\n{}",
        single_twopass.code
    );

    let module = HirModule {
        items: vec![
            make_format_fn(1, f_line, p_name, opt_char_ty, tmpl_line, str_ty),
            make_format_fn(2, f_only, p_name, opt_char_ty, tmpl_only, str_ty),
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
        code.contains("faber_char_text(faber_a, (uint32_t)("),
        "optional char show must allocate arena text:\n{code}"
    );
    assert!(
        !code.contains("faber_char_text_into("),
        "optional char show must not return scratch stack buffer:\n{code}"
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
             faber_opt_i64 present_e = {{1, 0x00E9}};\n\
             faber_opt_i64 present_a = {{1, 'A'}};\n\
             faber_opt_i64 present_euro = {{1, 0x20AC}};\n\
             faber_opt_i64 present_emoji = {{1, 0x1F600}};\n\
             faber_opt_i64 absent = {{0, 0}};\n\
             faber_text s = f_f_opt_char_only(&arena, present_e);\n\
             if (faber_text_hdr(s)->bytes != 2 || faber_text_hdr(s)->cps != 1) return 1;\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout); fputc('\\n', stdout);\n\
             s = f_f_opt_char_only(&arena, present_a);\n\
             if (faber_text_hdr(s)->bytes != 1 || faber_text_hdr(s)->cps != 1) return 2;\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout); fputc('\\n', stdout);\n\
             s = f_f_opt_char_only(&arena, present_euro);\n\
             if (faber_text_hdr(s)->bytes != 3 || faber_text_hdr(s)->cps != 1) return 3;\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout); fputc('\\n', stdout);\n\
             s = f_f_opt_char_only(&arena, present_emoji);\n\
             if (faber_text_hdr(s)->bytes != 4 || faber_text_hdr(s)->cps != 1) return 4;\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout); fputc('\\n', stdout);\n\
             s = f_f_opt_char_only(&arena, absent);\n\
             if (faber_text_hdr(s)->bytes != 5 || faber_text_hdr(s)->cps != 5) return 5;\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout); fputc('\\n', stdout);\n\
             for (int i = 0; i < 4; i++) {{\n\
                 faber_text row = f_f_opt_char_line(&arena, present_e);\n\
                 if (faber_text_hdr(row)->bytes != 3 || faber_text_hdr(row)->cps != 2) return 6;\n\
                 fwrite(row, 1, (size_t)faber_text_hdr(row)->bytes, stdout);\n\
                 row = f_f_opt_char_line(&arena, absent);\n\
                 if (faber_text_hdr(row)->bytes != 6 || faber_text_hdr(row)->cps != 6) return 7;\n\
                 fwrite(row, 1, (size_t)faber_text_hdr(row)->bytes, stdout);\n\
             }}\n\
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
é
A
€
😀
nihil
é
nihil
é
nihil
é
nihil
é
nihil
";
    assert_eq!(
        String::from_utf8(run.stdout).expect("utf-8 stdout"),
        expected
    );
}
