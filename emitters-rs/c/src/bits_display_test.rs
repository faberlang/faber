use crate::CCodegen;
use radix_diagnostics::Span;
use radix_hir::{
    DefId, HirArgMarker, HirBlock, HirConversionTarget, HirExpression, HirExpressionKind as E,
    HirFunction, HirId, HirItem, HirItemKind, HirLiteral, HirLocal, HirLocalSize, HirModule,
    HirParam, HirParamMode, HirStatement, HirStatementKind,
};
use radix_syntax::CallablePosture;
use radix_types::{BitsWidth, IndexExpr, NumericWidth, Primitive, Type, TypeId, TypeTable};
use std::process::Command;

fn expr(id: u32, kind: E, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: Span::new(0, 1),
    }
}

fn let_stmt(
    id: u32,
    def_id: u32,
    name: radix_lexer::Symbol,
    ty: TypeId,
    init: HirExpression,
) -> HirStatement {
    let span = Span::new(0, 1);
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Local(HirLocal {
            def_id: DefId(def_id),
            name,
            ty: Some(ty),
            size: HirLocalSize::None,
            init: Some(init),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
        }),
        span,
    }
}

fn make_fn(
    def_id: u32,
    name: radix_lexer::Symbol,
    params: Vec<HirParam>,
    ret_ty: TypeId,
    mut stmts: Vec<HirStatement>,
    tail: Option<HirExpression>,
) -> HirItem {
    let span = Span::new(0, 1);
    if let Some(expr) = tail {
        stmts.push(HirStatement {
            id: HirId(def_id + 99),
            kind: HirStatementKind::Return(Some(expr)),
            span,
        });
    }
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

fn make_roundtrip_fn(
    types: &mut TypeTable,
    names: &mut radix_lexer::Interner,
    def_id: u32,
    fn_name: &str,
    hex_payload: &str,
    encode_endian: &str,
) -> (HirItem, HirItem) {
    let str_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let b8_ty = types.intern(Type::Bits(BitsWidth::B8));
    let list_b8_ty = types.array(b8_ty);
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let four = types.intern_index(IndexExpr::Literal(4));
    let bbytes4_ty = types.intern(Type::BoundedBytes { capacity: four });
    let alias_bbytes4_ty = types.intern(Type::Alias(DefId(def_id + 90), bbytes4_ty));

    let fn_sym = names.intern(fn_name);
    let raw_sym = names.intern(&format!("{fn_name}_raw"));
    let payload_sym = names.intern(hex_payload);
    let le_sym = names.intern("le");
    let enc_sym = names.intern(encode_endian);
    let w_sym = names.intern("w");
    let one_sym = names.intern("one");
    let back_sym = names.intern("back");
    let tmpl_sym = names.intern("§ § § §");

    let w_def = def_id + 10;
    let one_def = def_id + 11;
    let back_def = def_id + 12;

    let conv = |id: u32, src: HirExpression, target: TypeId, param: radix_lexer::Symbol| {
        expr(
            id,
            E::Conversion {
                route: None,
                source: Box::new(src),
                target: HirConversionTarget::Type(target),
                params: vec![param],
                recovery: None,
                implicit: None,
            },
            Some(target),
        )
    };

    let idx = |id: u32, base_def: u32, base_ty: TypeId, i: u64, elem_ty: TypeId| {
        expr(
            id,
            E::Index(
                Box::new(expr(id + 100, E::Path(DefId(base_def)), Some(base_ty))),
                Box::new(expr(id + 200, E::Literal(HirLiteral::Int(i)), Some(int_ty))),
            ),
            Some(elem_ty),
        )
    };

    let stmts = vec![
        let_stmt(
            def_id + 1,
            w_def,
            w_sym,
            list_b8_ty,
            expr(
                def_id + 2,
                E::Literal(HirLiteral::Bytes(payload_sym)),
                Some(list_b8_ty),
            ),
        ),
        let_stmt(
            def_id + 3,
            one_def,
            one_sym,
            f32_ty,
            conv(
                def_id + 4,
                expr(def_id + 5, E::Path(DefId(w_def)), Some(list_b8_ty)),
                f32_ty,
                le_sym,
            ),
        ),
        let_stmt(
            def_id + 6,
            back_def,
            back_sym,
            alias_bbytes4_ty,
            conv(
                def_id + 7,
                expr(def_id + 8, E::Path(DefId(one_def)), Some(f32_ty)),
                bbytes4_ty,
                enc_sym,
            ),
        ),
    ];

    // Wrap the first element in `Marked` to ensure marker peeling preserves hex formatting.
    let first = expr(
        def_id + 40,
        E::Marked {
            marker: HirArgMarker::Copy,
            expr: Box::new(idx(def_id + 41, back_def, alias_bbytes4_ty, 0, u8_ty)),
        },
        Some(u8_ty),
    );
    let formatted = expr(
        def_id + 50,
        E::FormatCall(
            tmpl_sym,
            vec![
                first,
                idx(def_id + 42, back_def, alias_bbytes4_ty, 1, u8_ty),
                idx(def_id + 43, back_def, alias_bbytes4_ty, 2, u8_ty),
                idx(def_id + 44, back_def, alias_bbytes4_ty, 3, u8_ty),
            ],
        ),
        Some(str_ty),
    );
    let display_fn = make_fn(def_id, fn_sym, vec![], str_ty, stmts, Some(formatted));

    // Separate helper returning the raw `list<b8, [4]>` so tests inspect bits directly.
    let raw_w_def = def_id + 70;
    let raw_one_def = def_id + 71;
    let raw_stmts = vec![
        let_stmt(
            def_id + 61,
            raw_w_def,
            w_sym,
            list_b8_ty,
            expr(
                def_id + 62,
                E::Literal(HirLiteral::Bytes(payload_sym)),
                Some(list_b8_ty),
            ),
        ),
        let_stmt(
            def_id + 63,
            raw_one_def,
            one_sym,
            f32_ty,
            conv(
                def_id + 64,
                expr(def_id + 65, E::Path(DefId(raw_w_def)), Some(list_b8_ty)),
                f32_ty,
                le_sym,
            ),
        ),
    ];
    let raw_tail = conv(
        def_id + 66,
        expr(def_id + 67, E::Path(DefId(raw_one_def)), Some(f32_ty)),
        bbytes4_ty,
        enc_sym,
    );
    let raw_fn = make_fn(
        def_id + 55,
        raw_sym,
        vec![],
        bbytes4_ty,
        raw_stmts,
        Some(raw_tail),
    );
    (display_fn, raw_fn)
}

#[test]
fn float_bit_pattern_bytes_display_hex_and_ints_stay_decimal() {
    let mut names = radix_lexer::Interner::new();
    let mut types = TypeTable::new();
    let str_ty = types.primitive(Primitive::String);
    let int_ty = types.primitive(Primitive::Int);
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let b8_ty = types.intern(Type::Bits(BitsWidth::B8));
    let b16_ty = types.intern(Type::Bits(BitsWidth::B16));
    let b32_ty = types.intern(Type::Bits(BitsWidth::B32));
    let b64_ty = types.intern(Type::Bits(BitsWidth::B64));
    let list_b8_ty = types.array(b8_ty);
    let four = types.intern_index(IndexExpr::Literal(4));
    let bounded_u8_ty = types.intern(Type::BoundedArray {
        element: u8_ty,
        capacity: four,
    });
    let bbytes4_ty = types.intern(Type::BoundedBytes { capacity: four });
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let bool_ty = types.primitive(Primitive::Bool);

    let (noncanon_le, noncanon_le_raw) = make_roundtrip_fn(
        &mut types,
        &mut names,
        100,
        "noncanon_le",
        "de ad be ef",
        "le",
    );
    let (noncanon_be, noncanon_be_raw) = make_roundtrip_fn(
        &mut types,
        &mut names,
        200,
        "noncanon_be",
        "de ad be ef",
        "be",
    );
    let (qnan_le, qnan_le_raw) =
        make_roundtrip_fn(&mut types, &mut names, 300, "qnan_le", "01 00 c0 7f", "le");
    let (neg_zero_le, neg_zero_le_raw) = make_roundtrip_fn(
        &mut types,
        &mut names,
        400,
        "neg_zero_le",
        "00 00 00 80",
        "le",
    );
    let (snan_le, snan_le_raw) =
        make_roundtrip_fn(&mut types, &mut names, 500, "snan_le", "01 00 80 7f", "le");

    let span = Span::new(0, 1);
    let param = |names: &mut radix_lexer::Interner, def_id: u32, name: &str, ty: TypeId| HirParam {
        def_id: DefId(def_id),
        name: names.intern(name),
        ty,
        mode: HirParamMode::Owned,
        default: None,
        optional: false,
        sponte: false,
        span,
    };

    // Controls: ordinary integers stay decimal; raw bits format as width-padded hex.
    let fmt_ints_sym = names.intern("fmt_ints");
    let tmpl_ints = names.intern("u8=§ int=§ bu8=§ u8copy=§");
    let p_u8 = 610;
    let p_int = 611;
    let p_bu8 = 612;
    let p_bb = 613;
    let copy_def = 614;
    let fmt_ints = make_fn(
        600,
        fmt_ints_sym,
        vec![
            param(&mut names, p_u8, "pu8", u8_ty),
            param(&mut names, p_int, "pint", int_ty),
            param(&mut names, p_bu8, "pbu8", bounded_u8_ty),
            param(&mut names, p_bb, "pbb", bbytes4_ty),
        ],
        str_ty,
        vec![let_stmt(
            620,
            copy_def,
            names.intern("copied"),
            u8_ty,
            expr(
                621,
                E::Index(
                    Box::new(expr(622, E::Path(DefId(p_bb)), Some(bbytes4_ty))),
                    Box::new(expr(623, E::Literal(HirLiteral::Int(0)), Some(int_ty))),
                ),
                Some(u8_ty),
            ),
        )],
        Some(expr(
            624,
            E::FormatCall(
                tmpl_ints,
                vec![
                    expr(625, E::Path(DefId(p_u8)), Some(u8_ty)),
                    expr(626, E::Path(DefId(p_int)), Some(int_ty)),
                    expr(
                        627,
                        E::Index(
                            Box::new(expr(628, E::Path(DefId(p_bu8)), Some(bounded_u8_ty))),
                            Box::new(expr(629, E::Literal(HirLiteral::Int(0)), Some(int_ty))),
                        ),
                        Some(u8_ty),
                    ),
                    expr(630, E::Path(DefId(copy_def)), Some(u8_ty)),
                ],
            ),
            Some(str_ty),
        )),
    );

    let fmt_bits_sym = names.intern("fmt_bits");
    let tmpl_bits = names.intern("b8=§ lb8=§ b16=§ b32=§ b64=§");
    let p_b8 = 710;
    let p_lb8 = 711;
    let p_b16 = 712;
    let p_b32 = 713;
    let p_b64 = 714;
    let fmt_bits = make_fn(
        700,
        fmt_bits_sym,
        vec![
            param(&mut names, p_b8, "pb8", b8_ty),
            param(&mut names, p_lb8, "plb8", list_b8_ty),
            param(&mut names, p_b16, "pb16", b16_ty),
            param(&mut names, p_b32, "pb32", b32_ty),
            param(&mut names, p_b64, "pb64", b64_ty),
        ],
        str_ty,
        vec![],
        Some(expr(
            720,
            E::FormatCall(
                tmpl_bits,
                vec![
                    expr(721, E::Path(DefId(p_b8)), Some(b8_ty)),
                    expr(
                        722,
                        E::Index(
                            Box::new(expr(723, E::Path(DefId(p_lb8)), Some(list_b8_ty))),
                            Box::new(expr(724, E::Literal(HirLiteral::Int(0)), Some(int_ty))),
                        ),
                        Some(b8_ty),
                    ),
                    expr(725, E::Path(DefId(p_b16)), Some(b16_ty)),
                    expr(726, E::Path(DefId(p_b32)), Some(b32_ty)),
                    expr(727, E::Path(DefId(p_b64)), Some(b64_ty)),
                ],
            ),
            Some(str_ty),
        )),
    );

    // Check NaN self-inequality and -0.0 self-equality through the same byte round-trip.
    let self_eq_sym = names.intern("f32_self_eq");
    let p_f32_bytes = 810;
    let f32_local = 811;
    let le_sym = names.intern("le");
    let self_eq = make_fn(
        800,
        self_eq_sym,
        vec![param(&mut names, p_f32_bytes, "raw", list_b8_ty)],
        bool_ty,
        vec![let_stmt(
            820,
            f32_local,
            names.intern("v"),
            f32_ty,
            expr(
                821,
                E::Conversion {
                    route: None,
                    source: Box::new(expr(822, E::Path(DefId(p_f32_bytes)), Some(list_b8_ty))),
                    target: HirConversionTarget::Type(f32_ty),
                    params: vec![le_sym],
                    recovery: None,
                    implicit: None,
                },
                Some(f32_ty),
            ),
        )],
        Some(expr(
            823,
            E::Binary(
                radix_hir::HirBinOp::Eq,
                Box::new(expr(824, E::Path(DefId(f32_local)), Some(f32_ty))),
                Box::new(expr(825, E::Path(DefId(f32_local)), Some(f32_ty))),
            ),
            Some(bool_ty),
        )),
    );

    let program = HirModule {
        items: vec![
            noncanon_le,
            noncanon_le_raw,
            noncanon_be,
            noncanon_be_raw,
            qnan_le,
            qnan_le_raw,
            neg_zero_le,
            neg_zero_le_raw,
            snan_le,
            snan_le_raw,
            fmt_ints,
            fmt_bits,
            self_eq,
        ],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    };

    let code = CCodegen::new(&program, &names)
        .generate_package_unit(&program, &types, true)
        .expect("emit C for float bit-pattern display test")
        .code;
    assert!(
        code.contains("faber_bits_text(faber_a, (uint64_t)("),
        "expected faber_bits_text in emitted C:\n{code}"
    );
    assert!(
        code.contains("faber_int_text(faber_a,"),
        "expected faber_int_text for integer controls in emitted C:\n{code}"
    );
    let (code_no_main, _) = code
        .split_once("int main(void) {")
        .expect("strip generated empty main");

    let dir = std::env::temp_dir().join(format!("faber-c-bits-display-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    let src_path = dir.join("driver.c");
    let bin_path = dir.join("driver");
    let driver = format!(
        "{code_no_main}\n\
         static void print_text(faber_text s) {{\n\
             fwrite(s, 1, (size_t)faber_text_hdr(s)->bytes, stdout);\n\
             fputc('\\n', stdout);\n\
         }}\n\
         static void assert_bytes4(const faber_list_b8 *got, uint8_t b0, uint8_t b1, uint8_t b2, uint8_t b3) {{\n\
             if (got->len != 4 || got->items[0] != b0 || got->items[1] != b1 || got->items[2] != b2 || got->items[3] != b3) {{\n\
                 fprintf(stderr, \"raw byte mismatch: len=%\" PRId64 \" [%02x %02x %02x %02x]\\n\", got->len, got->items[0], got->items[1], got->items[2], got->items[3]);\n\
                 exit(2);\n\
             }}\n\
         }}\n\
         int main(void) {{\n\
             faber_arena arena = {{0}};\n\
             assert_bytes4(f_noncanon_le_raw(&arena), 0xde, 0xad, 0xbe, 0xef);\n\
             assert_bytes4(f_noncanon_be_raw(&arena), 0xef, 0xbe, 0xad, 0xde);\n\
             assert_bytes4(f_qnan_le_raw(&arena), 0x01, 0x00, 0xc0, 0x7f);\n\
             assert_bytes4(f_neg_zero_le_raw(&arena), 0x00, 0x00, 0x00, 0x80);\n\
             assert_bytes4(f_snan_le_raw(&arena), 0x01, 0x00, 0x80, 0x7f);\n\
             print_text(f_noncanon_le(&arena));\n\
             print_text(f_noncanon_be(&arena));\n\
             print_text(f_qnan_le(&arena));\n\
             printf(\"%s\\n\", f_f32_self_eq(&arena, faber_list_b8_of(&arena, 4, (uint8_t[]){{0x01, 0x00, 0xc0, 0x7f}})) ? \"true\" : \"false\");\n\
             print_text(f_neg_zero_le(&arena));\n\
             printf(\"%s\\n\", f_f32_self_eq(&arena, faber_list_b8_of(&arena, 4, (uint8_t[]){{0x00, 0x00, 0x00, 0x80}})) ? \"true\" : \"false\");\n\
             print_text(f_snan_le(&arena));\n\
             faber_list_u8 *bu8 = faber_list_u8_of(&arena, 4, (uint8_t[]){{222, 173, 190, 239}});\n\
             faber_list_b8 *bb = faber_list_b8_of(&arena, 4, (uint8_t[]){{0xde, 0xad, 0xbe, 0xef}});\n\
             print_text(f_fmt_ints(&arena, 222, 222, bu8, bb));\n\
             print_text(f_fmt_bits(&arena, 0xde, bb, 0x00ff, 0x000000ff, UINT64_C(0xffffffffffffffff)));\n\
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
0xde 0xad 0xbe 0xef
0xef 0xbe 0xad 0xde
0x01 0x00 0xc0 0x7f
false
0x00 0x00 0x00 0x80
true
0x01 0x00 0x80 0x7f
u8=222 int=222 bu8=222 u8copy=222
b8=0xde lb8=0xde b16=0x00ff b32=0x000000ff b64=0xffffffffffffffff
";
    assert_eq!(
        String::from_utf8(run.stdout).expect("utf-8 stdout"),
        expected
    );
    let _ = std::fs::remove_dir_all(&dir);
}
