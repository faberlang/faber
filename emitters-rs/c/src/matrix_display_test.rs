use crate::CCodegen;
use radix_codegen_shared::Codegen;
use radix_diagnostics::Span;
use radix_hir::{
    DefId, HirArrayElement, HirBlock, HirExpression, HirExpressionKind as E, HirFunction, HirId,
    HirItem, HirItemKind, HirLiteral, HirLocal, HirLocalSize, HirModule, HirParam, HirParamMode,
    HirStatement, HirStatementKind,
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

fn f32_lit(value: f64, ty: TypeId) -> HirArrayElement {
    HirArrayElement::Expr(expr(E::Literal(HirLiteral::Float(value)), Some(ty)))
}

fn local_stmt(
    id: u32,
    def_id: u32,
    name: radix_lexer::Symbol,
    ty: TypeId,
    init: HirExpression,
) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(def_id),
            name,
            ty: Some(ty),
            init: Some(init),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: HirLocalSize::None,
        }),
        span: Span::new(0, 1),
    }
}

fn make_fn(
    def_id: u32,
    name: radix_lexer::Symbol,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    stmts: Vec<HirStatement>,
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
            body: Some(HirBlock::simple(stmts, None, span)),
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

fn matrix_expr(rows: &[&[f64]], f32_ty: TypeId, mat_ty: TypeId) -> HirExpression {
    let row_elems = rows
        .iter()
        .map(|row| {
            let cells = row.iter().map(|&v| f32_lit(v, f32_ty)).collect();
            HirArrayElement::Expr(expr(E::Array(cells), None))
        })
        .collect();
    expr(E::Array(row_elems), Some(mat_ty))
}

fn vec_expr(values: &[f64], f32_ty: TypeId, vec_ty: TypeId) -> HirExpression {
    let lanes = values.iter().map(|&v| f32_lit(v, f32_ty)).collect();
    expr(E::Array(lanes), Some(vec_ty))
}

fn run_bounded(
    bin: &std::path::Path,
    arg: &str,
    fill: u8,
    timeout: Duration,
) -> (Option<i32>, String, String) {
    let mut child = Command::new(bin)
        .arg(arg)
        .arg(fill.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn driver");
    let deadline = Instant::now() + timeout;
    loop {
        if child.try_wait().expect("try_wait driver").is_some() {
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

/// Regression for #2984:
/// - `corpus/behavior/vector-coordinates/reads/main.fab`
/// - `corpus/behavior/matrix-display/a-non-square-float-matrix-prints-nested-rows/main.fab`
/// Verifies coordinate projections, row strides for non-square (`3x2` and `2x3`) and square (`2x2`)
/// control matrices, zero-filled dense formatting alongside #2981, arena-header sealing under
/// repeated execution with stack scrubbing, and two-pass `CCodegen::generate` arena ABI promotion
/// under ASan/UBSan.
#[test]
fn vector_coordinate_reads_and_nonsquare_matrix_display_under_asan() {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let str_ty = types.primitive(Primitive::String);

    let d1 = types.intern_index(IndexExpr::Literal(1));
    let d2 = types.intern_index(IndexExpr::Literal(2));
    let d3 = types.intern_index(IndexExpr::Literal(3));
    let d4 = types.intern_index(IndexExpr::Literal(4));
    let s1 = types.intern_index(IndexExpr::Tuple(vec![d1]));
    let s2 = types.intern_index(IndexExpr::Tuple(vec![d2]));
    let s3 = types.intern_index(IndexExpr::Tuple(vec![d3]));
    let s4 = types.intern_index(IndexExpr::Tuple(vec![d4]));
    let s3x2 = types.intern_index(IndexExpr::Tuple(vec![d3, d2]));
    let s2x3 = types.intern_index(IndexExpr::Tuple(vec![d2, d3]));
    let s2x2 = types.intern_index(IndexExpr::Tuple(vec![d2, d2]));
    let vf1 = types.intern(Type::Vector(f32_ty, s1));
    let vf2 = types.intern(Type::Vector(f32_ty, s2));
    let vf3 = types.intern(Type::Vector(f32_ty, s3));
    let vf4 = types.intern(Type::Vector(f32_ty, s4));
    let m3x2 = types.intern(Type::Matrix(f32_ty, s3x2));
    let m2x3 = types.intern(Type::Matrix(f32_ty, s2x3));
    let m2x2 = types.intern(Type::Matrix(f32_ty, s2x2));

    let span = Span::new(0, 1);
    let field_x = names.intern("x");
    let field_xyz = names.intern("xyz");
    let field_xx = names.intern("xx");
    let field_wzyx = names.intern("wzyx");
    let field_xxxx = names.intern("xxxx");
    let tmpl_line = names.intern("§\n");
    let tmpl_only = names.intern("§");

    // Mirrors `corpus/behavior/vector-coordinates/reads/main.fab`.
    let vec_coords_fn = {
        let stmts = vec![
            local_stmt(
                10,
                101,
                names.intern("v"),
                vf4,
                vec_expr(&[1.0, 2.0, 3.0, 4.0], f32_ty, vf4),
            ),
            local_stmt(
                11,
                102,
                names.intern("first"),
                f32_ty,
                expr(
                    E::Field(Box::new(expr(E::Path(DefId(101)), Some(vf4))), field_x),
                    Some(f32_ty),
                ),
            ),
            local_stmt(
                12,
                103,
                names.intern("triple"),
                vf3,
                expr(
                    E::Field(Box::new(expr(E::Path(DefId(101)), Some(vf4))), field_xyz),
                    Some(vf3),
                ),
            ),
            local_stmt(
                13,
                104,
                names.intern("repeated"),
                vf2,
                expr(
                    E::Field(Box::new(expr(E::Path(DefId(101)), Some(vf4))), field_xx),
                    Some(vf2),
                ),
            ),
            local_stmt(
                14,
                105,
                names.intern("reversed"),
                vf4,
                expr(
                    E::Field(Box::new(expr(E::Path(DefId(101)), Some(vf4))), field_wzyx),
                    Some(vf4),
                ),
            ),
            local_stmt(
                15,
                106,
                names.intern("one"),
                vf1,
                vec_expr(&[9.0], f32_ty, vf1),
            ),
            local_stmt(
                16,
                107,
                names.intern("broadcast"),
                vf4,
                expr(
                    E::Field(Box::new(expr(E::Path(DefId(106)), Some(vf1))), field_xxxx),
                    Some(vf4),
                ),
            ),
            HirStatement {
                id: HirId(17),
                kind: HirStatementKind::Return(Some(expr(
                    E::FormatCall(
                        names.intern("§\n§\n§\n§\n§\n"),
                        vec![
                            expr(E::Path(DefId(102)), Some(f32_ty)),
                            expr(E::Path(DefId(103)), Some(vf3)),
                            expr(E::Path(DefId(104)), Some(vf2)),
                            expr(E::Path(DefId(105)), Some(vf4)),
                            expr(E::Path(DefId(107)), Some(vf4)),
                        ],
                    ),
                    Some(str_ty),
                ))),
                span,
            },
        ];
        make_fn(1, names.intern("vec_coords"), vec![], str_ty, stmts)
    };

    // Mirrors `vector-coordinates/reads` with inline coordinate projections inside `FormatCall`.
    let vec_inline_fn = {
        let stmts = vec![
            local_stmt(
                20,
                201,
                names.intern("v"),
                vf4,
                vec_expr(&[1.0, 2.0, 3.0, 4.0], f32_ty, vf4),
            ),
            local_stmt(
                21,
                202,
                names.intern("one"),
                vf1,
                vec_expr(&[9.0], f32_ty, vf1),
            ),
            HirStatement {
                id: HirId(22),
                kind: HirStatementKind::Return(Some(expr(
                    E::FormatCall(
                        names.intern("§\n§\n§\n§\n§\n§\n"),
                        vec![
                            expr(
                                E::Field(Box::new(expr(E::Path(DefId(201)), Some(vf4))), field_x),
                                Some(f32_ty),
                            ),
                            expr(
                                E::Field(Box::new(expr(E::Path(DefId(201)), Some(vf4))), field_xyz),
                                Some(vf3),
                            ),
                            expr(
                                E::Field(Box::new(expr(E::Path(DefId(201)), Some(vf4))), field_xx),
                                Some(vf2),
                            ),
                            expr(
                                E::Field(
                                    Box::new(expr(E::Path(DefId(201)), Some(vf4))),
                                    field_wzyx,
                                ),
                                Some(vf4),
                            ),
                            expr(
                                E::Field(
                                    Box::new(expr(E::Path(DefId(202)), Some(vf1))),
                                    field_xxxx,
                                ),
                                Some(vf4),
                            ),
                            expr(E::Path(DefId(202)), Some(vf1)),
                        ],
                    ),
                    Some(str_ty),
                ))),
                span,
            },
        ];
        make_fn(2, names.intern("vec_inline"), vec![], str_ty, stmts)
    };

    // Mirrors `corpus/behavior/matrix-display/a-non-square-float-matrix-prints-nested-rows/main.fab`.
    let mat_3x2_fn = {
        let stmts = vec![
            local_stmt(
                30,
                301,
                names.intern("m"),
                m3x2,
                matrix_expr(
                    &[&[16.0, 25.0], &[64.0, 100.0], &[144.0, 225.0]],
                    f32_ty,
                    m3x2,
                ),
            ),
            HirStatement {
                id: HirId(31),
                kind: HirStatementKind::Return(Some(expr(
                    E::FormatCall(tmpl_line, vec![expr(E::Path(DefId(301)), Some(m3x2))]),
                    Some(str_ty),
                ))),
                span,
            },
        ];
        make_fn(3, names.intern("mat_3x2"), vec![], str_ty, stmts)
    };

    // Rectangular (2x3) and square (2x2) controls.
    let mat_controls_fn = {
        let stmts = vec![
            local_stmt(
                40,
                401,
                names.intern("r"),
                m2x3,
                matrix_expr(&[&[16.0, 64.0, 144.0], &[25.0, 100.0, 225.0]], f32_ty, m2x3),
            ),
            local_stmt(
                41,
                402,
                names.intern("s"),
                m2x2,
                matrix_expr(&[&[1.0, 2.0], &[3.0, 4.0]], f32_ty, m2x2),
            ),
            HirStatement {
                id: HirId(42),
                kind: HirStatementKind::Return(Some(expr(
                    E::FormatCall(
                        names.intern("§\n§\n"),
                        vec![
                            expr(E::Path(DefId(401)), Some(m2x3)),
                            expr(E::Path(DefId(402)), Some(m2x2)),
                        ],
                    ),
                    Some(str_ty),
                ))),
                span,
            },
        ];
        make_fn(4, names.intern("mat_controls"), vec![], str_ty, stmts)
    };

    // Recheck zero-filled dense display path alongside #2981.
    let zero_dense_fn = {
        let stmts = vec![
            local_stmt(
                50,
                501,
                names.intern("vz"),
                vf4,
                vec_expr(&[0.0, 0.0, 0.0, 0.0], f32_ty, vf4),
            ),
            local_stmt(
                51,
                502,
                names.intern("mz"),
                m3x2,
                matrix_expr(&[&[0.0, 0.0], &[0.0, 0.0], &[0.0, 0.0]], f32_ty, m3x2),
            ),
            HirStatement {
                id: HirId(52),
                kind: HirStatementKind::Return(Some(expr(
                    E::FormatCall(
                        names.intern("§\n§\n"),
                        vec![
                            expr(E::Path(DefId(501)), Some(vf4)),
                            expr(E::Path(DefId(502)), Some(m3x2)),
                        ],
                    ),
                    Some(str_ty),
                ))),
                span,
            },
        ];
        make_fn(5, names.intern("zero_dense"), vec![], str_ty, stmts)
    };

    // Verify single-hole `FormatCall("§", [m])` triggers arena ABI via two-pass `generate`.
    let single_param_module = HirModule {
        items: vec![make_fn(
            6,
            names.intern("mat_only"),
            vec![HirParam {
                def_id: DefId(601),
                name: names.intern("m"),
                ty: m3x2,
                mode: HirParamMode::Owned,
                default: None,
                optional: false,
                sponte: false,
                span,
            }],
            str_ty,
            vec![HirStatement {
                id: HirId(602),
                kind: HirStatementKind::Return(Some(expr(
                    E::FormatCall(tmpl_only, vec![expr(E::Path(DefId(601)), Some(m3x2))]),
                    Some(str_ty),
                ))),
                span,
            }],
        )],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };
    let single_twopass = CCodegen::new(&single_param_module, &names)
        .generate(&single_param_module, &types, &names)
        .expect("two-pass generate for single-hole matrix show");
    assert!(
        single_twopass
            .code
            .contains("f_mat_only(faber_arena *faber_a, faber_matrix_f32x3x2"),
        "single-hole matrix show must promote arena ABI:\n{}",
        single_twopass.code
    );
    assert!(
        single_twopass
            .code
            .contains("faber_text_from_cstr(faber_a, faber_matrix_f32x3x2_text("),
        "single-hole matrix show must seal text header:\n{}",
        single_twopass.code
    );

    let module = HirModule {
        items: vec![
            vec_coords_fn,
            vec_inline_fn,
            mat_3x2_fn,
            mat_controls_fn,
            zero_dense_fn,
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let code = CCodegen::new(&module, &names)
        .generate_package_unit(&module, &types, true)
        .expect("emit C unit")
        .code;

    // Inspect emitted reads and sealed display calls directly.
    for needle in [
        "faber_float_text_f32(faber_a,",
        "faber_text_from_cstr(faber_a, faber_vector_f32x1_text(",
        "faber_text_from_cstr(faber_a, faber_vector_f32x2_text(",
        "faber_text_from_cstr(faber_a, faber_vector_f32x3_text(",
        "faber_text_from_cstr(faber_a, faber_vector_f32x4_text(",
        "faber_text_from_cstr(faber_a, faber_matrix_f32x3x2_text(",
        "faber_text_from_cstr(faber_a, faber_matrix_f32x2x3_text(",
        "faber_text_from_cstr(faber_a, faber_matrix_f32x2x2_text(",
        "value.cells[row * 2 + column]",
        "value.cells[row * 3 + column]",
        ".lanes[3], ",
        ".lanes[2], ",
        ".lanes[1], ",
        ".lanes[0]",
    ] {
        assert!(code.contains(needle), "missing {needle:?} in:\n{code}");
    }

    let (code_no_main, _) = code
        .split_once("int main(void) {")
        .expect("strip generated empty main");
    let dir = tempfile::tempdir().expect("tempdir");
    let src_path = dir.path().join("driver.c");
    let bin_path = dir.path().join("driver");
    let driver = format!(
        "{code_no_main}\n\
         static __attribute__((noinline)) void scrub_stack(unsigned char fill) {{\n\
             volatile unsigned char junk[256];\n\
             for (size_t i = 0; i < sizeof(junk); i++) junk[i] = fill;\n\
         }}\n\
         int main(int argc, char **argv) {{\n\
             faber_arena arena = {{0}};\n\
             const char *mode = argc > 1 ? argv[1] : \"\";\n\
             scrub_stack(argc > 2 ? (unsigned char)atoi(argv[2]) : 0xA5);\n\
             faber_text s = NULL;\n\
             if (strcmp(mode, \"vec_coords\") == 0) s = f_vec_coords(&arena);\n\
             else if (strcmp(mode, \"vec_inline\") == 0) s = f_vec_inline(&arena);\n\
             else if (strcmp(mode, \"mat_3x2\") == 0) s = f_mat_3x2(&arena);\n\
             else if (strcmp(mode, \"mat_controls\") == 0) s = f_mat_controls(&arena);\n\
             else if (strcmp(mode, \"zero_dense\") == 0) s = f_zero_dense(&arena);\n\
             else return 2;\n\
             scrub_stack(0x5A);\n\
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
    let cases = [
        (
            "vec_coords",
            "1.0\n[1.0, 2.0, 3.0]\n[1.0, 1.0]\n[4.0, 3.0, 2.0, 1.0]\n[9.0, 9.0, 9.0, 9.0]\n",
        ),
        (
            "vec_inline",
            "1.0\n[1.0, 2.0, 3.0]\n[1.0, 1.0]\n[4.0, 3.0, 2.0, 1.0]\n[9.0, 9.0, 9.0, 9.0]\n[9.0]\n",
        ),
        ("mat_3x2", "[[16.0, 25.0], [64.0, 100.0], [144.0, 225.0]]\n"),
        (
            "mat_controls",
            "[[16.0, 64.0, 144.0], [25.0, 100.0, 225.0]]\n[[1.0, 2.0], [3.0, 4.0]]\n",
        ),
        (
            "zero_dense",
            "[0.0, 0.0, 0.0, 0.0]\n[[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]]\n",
        ),
    ];
    for (run, fill) in [0xA5u8, 0xFF, 0x00, 0x5A, 0xCC].into_iter().enumerate() {
        for (mode, expected) in cases {
            let (status, stdout, stderr) = run_bounded(&bin_path, mode, fill, timeout);
            assert_eq!(status, Some(0), "{mode} run {run} failed: stderr={stderr}");
            assert_eq!(stdout, expected, "{mode} run {run} stdout mismatch");
            assert!(
                stderr.is_empty(),
                "{mode} run {run} unexpected stderr: {stderr}"
            );
        }
    }
}
