use crate::CCodegen;
use radix_diagnostics::Span;
use radix_hir::{
    DefId, HirArrayElement, HirBinOp, HirBlock, HirExpression, HirExpressionKind as E, HirFunction,
    HirId, HirItem, HirItemKind, HirLiteral, HirModule, HirParam, HirParamMode, HirStatement,
    HirStatementKind, HirUnOp,
};
use radix_syntax::CallablePosture;
use radix_types::{IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

fn expr(kind: E, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(0),
        kind,
        ty,
        span: Span::new(0, 1),
    }
}

fn int_lit(value: i64, ty: TypeId) -> HirExpression {
    if value < 0 {
        let magnitude = value.unsigned_abs();
        expr(
            E::Unary(
                HirUnOp::Neg,
                Box::new(expr(E::Literal(HirLiteral::Int(magnitude)), Some(ty))),
            ),
            Some(ty),
        )
    } else {
        expr(E::Literal(HirLiteral::Int(value as u64)), Some(ty))
    }
}

fn vec2_lit(a: i64, b: i64, elem_ty: TypeId, vec_ty: TypeId) -> HirExpression {
    expr(
        E::Array(vec![
            HirArrayElement::Expr(int_lit(a, elem_ty)),
            HirArrayElement::Expr(int_lit(b, elem_ty)),
        ]),
        Some(vec_ty),
    )
}

fn make_format_fn(
    def_id: u32,
    fn_name: radix_lexer::Symbol,
    params: Vec<HirParam>,
    template: radix_lexer::Symbol,
    args: Vec<HirExpression>,
    str_ty: TypeId,
) -> HirItem {
    let span = Span::new(0, 1);
    let ret = HirStatement {
        id: HirId(def_id + 200),
        kind: HirStatementKind::Return(Some(expr(E::FormatCall(template, args), Some(str_ty)))),
        span,
    };
    HirItem {
        id: HirId(def_id),
        def_id: DefId(def_id),
        annotations: vec![],
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: fn_name,
            type_params: vec![],
            params,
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

fn param(def_id: u32, name: radix_lexer::Symbol, ty: TypeId) -> HirParam {
    HirParam {
        def_id: DefId(def_id),
        name,
        ty,
        mode: HirParamMode::Owned,
        default: None,
        optional: false,
        sponte: false,
        span: Span::new(0, 1),
    }
}

fn run_bounded(
    bin: &std::path::Path,
    arg: &str,
    timeout: Duration,
) -> (Option<i32>, String, String) {
    let mut child = Command::new(bin)
        .arg(arg)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn driver");
    let deadline = Instant::now() + timeout;
    loop {
        if let Some(_status) = child.try_wait().expect("try_wait driver") {
            let output = child.wait_with_output().expect("collect driver output");
            return (
                output.status.code(),
                String::from_utf8(output.stdout).expect("utf-8 stdout"),
                String::from_utf8(output.stderr).expect("utf-8 stderr"),
            );
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("driver timed out for case {arg}");
        }
        std::thread::sleep(Duration::from_millis(5));
    }
}

/// Regression for #2983: integer vector-scalar add/sub/mul/mul-reversed and
/// in-range exact lanes execute cleanly under ASan/UBSan without `faber_join`
/// reading past a bare stack buffer, while real lane overflow and division-by-zero
/// faults still take the runtime store/trap fault routes (exit 70).
#[test]
fn integer_vector_lane_ops_safe_and_faults_trap() {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let i8_ty = types.sized_numeric(Primitive::Int, NumericWidth::I8);
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let i16_ty = types.sized_numeric(Primitive::Int, NumericWidth::I16);
    let int_ty = types.primitive(Primitive::Int);
    let str_ty = types.primitive(Primitive::String);
    let d2 = types.intern_index(IndexExpr::Literal(2));
    let s2 = types.intern_index(IndexExpr::Tuple(vec![d2]));
    let vec_i8 = types.intern(Type::Vector(i8_ty, s2));
    let vec_u8 = types.intern(Type::Vector(u8_ty, s2));
    let vec_i16 = types.intern(Type::Vector(i16_ty, s2));

    let tmpl_line = names.intern("§\n");
    let p_v = names.intern("v");
    let p_w = names.intern("w");

    let scalar_add = make_format_fn(
        1,
        names.intern("scalar_add"),
        vec![param(101, p_v, vec_i8)],
        tmpl_line,
        vec![expr(
            E::Binary(
                HirBinOp::Add,
                Box::new(expr(E::Path(DefId(101)), Some(vec_i8))),
                Box::new(int_lit(100, int_ty)),
            ),
            Some(vec_i16),
        )],
        str_ty,
    );
    let scalar_sub = make_format_fn(
        2,
        names.intern("scalar_sub"),
        vec![param(102, p_v, vec_u8)],
        tmpl_line,
        vec![expr(
            E::Binary(
                HirBinOp::Sub,
                Box::new(expr(E::Path(DefId(102)), Some(vec_u8))),
                Box::new(int_lit(1, int_ty)),
            ),
            Some(vec_i16),
        )],
        str_ty,
    );
    let scalar_mul = make_format_fn(
        3,
        names.intern("scalar_mul"),
        vec![param(103, p_v, vec_i8)],
        tmpl_line,
        vec![expr(
            E::Binary(
                HirBinOp::Mul,
                Box::new(expr(E::Path(DefId(103)), Some(vec_i8))),
                Box::new(int_lit(2, int_ty)),
            ),
            Some(vec_i16),
        )],
        str_ty,
    );
    let scalar_mul_rev = make_format_fn(
        4,
        names.intern("scalar_mul_rev"),
        vec![param(104, p_v, vec_i8)],
        tmpl_line,
        vec![expr(
            E::Binary(
                HirBinOp::Mul,
                Box::new(int_lit(2, int_ty)),
                Box::new(expr(E::Path(DefId(104)), Some(vec_i8))),
            ),
            Some(vec_i16),
        )],
        str_ty,
    );
    let in_range = make_format_fn(
        5,
        names.intern("in_range"),
        vec![param(105, p_v, vec_i8), param(106, p_w, vec_i8)],
        names.intern("§\n§\n"),
        vec![
            expr(
                E::Binary(
                    HirBinOp::Mul,
                    Box::new(expr(E::Path(DefId(105)), Some(vec_i8))),
                    Box::new(int_lit(2, int_ty)),
                ),
                Some(vec_i16),
            ),
            expr(
                E::Binary(
                    HirBinOp::Sub,
                    Box::new(expr(E::Path(DefId(106)), Some(vec_i8))),
                    Box::new(int_lit(127, int_ty)),
                ),
                Some(vec_i16),
            ),
        ],
        str_ty,
    );
    let fault_hadamard_u8 = make_format_fn(
        6,
        names.intern("fault_hadamard_u8"),
        vec![],
        tmpl_line,
        vec![expr(
            E::Binary(
                HirBinOp::Hadamard,
                Box::new(vec2_lit(200, 1, u8_ty, vec_u8)),
                Box::new(vec2_lit(200, 1, u8_ty, vec_u8)),
            ),
            Some(vec_u8),
        )],
        str_ty,
    );
    let fault_neg_i8 = make_format_fn(
        7,
        names.intern("fault_neg_i8"),
        vec![],
        tmpl_line,
        vec![expr(
            E::Unary(HirUnOp::Neg, Box::new(vec2_lit(-128, 1, i8_ty, vec_i8))),
            Some(vec_i8),
        )],
        str_ty,
    );
    let fault_div_zero = make_format_fn(
        8,
        names.intern("fault_div_zero"),
        vec![param(108, p_v, vec_i8)],
        tmpl_line,
        vec![expr(
            E::Binary(
                HirBinOp::Div,
                Box::new(expr(E::Path(DefId(108)), Some(vec_i8))),
                Box::new(int_lit(0, int_ty)),
            ),
            Some(vec_i16),
        )],
        str_ty,
    );

    let module = HirModule {
        items: vec![
            scalar_add,
            scalar_sub,
            scalar_mul,
            scalar_mul_rev,
            in_range,
            fault_hadamard_u8,
            fault_neg_i8,
            fault_div_zero,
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
        code.contains("faber_text_from_cstr(faber_a, faber_vector_i16x2_text("),
        "vector<i16, [2]> display must seal header:\n{code}"
    );
    assert!(
        code.contains("faber_store_i16("),
        "widened integer vector lanes must route through faber_store_i16:\n{code}"
    );
    assert!(
        code.contains("faber_store_u8("),
        "u8 vector lanes must route through faber_store_u8:\n{code}"
    );
    assert!(
        code.contains("faber_store_i8("),
        "i8 vector lanes must route through faber_store_i8:\n{code}"
    );
    assert!(
        code.contains("faber_div("),
        "integer vector division must route through faber_div:\n{code}"
    );

    let (code_no_main, _) = code
        .split_once("int main(void) {")
        .expect("strip generated empty main");
    let dir = tempfile::tempdir().expect("tempdir");
    let src_path = dir.path().join("driver.c");
    let bin_path = dir.path().join("driver");
    let driver = format!(
        "{code_no_main}\n\
         int main(int argc, char **argv) {{\n\
             faber_arena arena = {{0}};\n\
             const char *mode = argc > 1 ? argv[1] : \"ok\";\n\
             faber_vector_i8x2 small = {{ .lanes = {{100, 1}} }};\n\
             faber_vector_u8x2 low = {{ .lanes = {{0, 1}} }};\n\
             faber_vector_i8x2 edge = {{ .lanes = {{63, -64}} }};\n\
             faber_vector_i8x2 top = {{ .lanes = {{127, 0}} }};\n\
             faber_text s = NULL;\n\
             if (strcmp(mode, \"scalar_add\") == 0) s = f_scalar_add(&arena, small);\n\
             else if (strcmp(mode, \"scalar_sub\") == 0) s = f_scalar_sub(&arena, low);\n\
             else if (strcmp(mode, \"scalar_mul\") == 0) s = f_scalar_mul(&arena, small);\n\
             else if (strcmp(mode, \"scalar_mul_rev\") == 0) s = f_scalar_mul_rev(&arena, small);\n\
             else if (strcmp(mode, \"in_range\") == 0) s = f_in_range(&arena, edge, top);\n\
             else if (strcmp(mode, \"fault_hadamard_u8\") == 0) s = f_fault_hadamard_u8(&arena);\n\
             else if (strcmp(mode, \"fault_neg_i8\") == 0) s = f_fault_neg_i8(&arena);\n\
             else if (strcmp(mode, \"fault_div_zero\") == 0) s = f_fault_div_zero(&arena, small);\n\
             else return 2;\n\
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
            "-fsanitize=address,undefined",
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

    let timeout = Duration::from_secs(3);
    for (mode, expected) in [
        ("scalar_add", "[200, 101]\n"),
        ("scalar_sub", "[-1, 0]\n"),
        ("scalar_mul", "[200, 2]\n"),
        ("scalar_mul_rev", "[200, 2]\n"),
        ("in_range", "[126, -128]\n[0, -127]\n"),
    ] {
        let (status, stdout, stderr) = run_bounded(&bin_path, mode, timeout);
        assert_eq!(status, Some(0), "{mode} failed: stderr={stderr}");
        assert_eq!(stdout, expected, "{mode} stdout mismatch");
    }

    for (mode, needle) in [
        (
            "fault_hadamard_u8",
            "40000 does not fit in `u8` (collection element)",
        ),
        (
            "fault_neg_i8",
            "128 does not fit in `i8` (collection element)",
        ),
        ("fault_div_zero", "integer division failed"),
    ] {
        let (status, _stdout, stderr) = run_bounded(&bin_path, mode, timeout);
        assert_eq!(
            status,
            Some(70),
            "{mode} must trap with EX_SOFTWARE: stderr={stderr}"
        );
        assert!(
            stderr.contains(needle),
            "{mode} stderr missing {needle:?}: {stderr:?}"
        );
    }
}
