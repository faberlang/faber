use super::{TsCodegen, write_bracket_index};
use radix_codegen_shared::CodeWriter;
use radix_hir::{
    HirBinOp, HirBlock, HirCallArg, HirExpression, HirExpressionKind as Kind, HirId, HirLiteral,
    HirModule,
};
use radix_lexer::{Interner, Span};
use radix_types::{NumericWidth, Primitive, Type, TypeId, TypeTable};

fn expr(id: u32, kind: Kind, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty: Some(ty),
        span: Span::new(0, 1),
    }
}

fn module() -> HirModule {
    HirModule {
        items: vec![],
        entry: None,
        entry_annotations: vec![],
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn emit_power(base_width: NumericWidth, exponent: u64, result_width: NumericWidth) -> String {
    let mut types = TypeTable::new();
    let base_ty = types.intern(Type::SizedNumeric(Primitive::Int, base_width));
    let result_ty = types.intern(Type::SizedNumeric(Primitive::Int, result_width));
    let base = expr(1, Kind::Literal(HirLiteral::Int(3)), base_ty);
    let arg = HirCallArg {
        name: None,
        spread: false,
        marker: None,
        span: base.span,
        expr: expr(2, Kind::Literal(HirLiteral::Int(exponent)), base_ty),
    };
    let mut interner = Interner::new();
    let power = interner.intern("power");
    let call = expr(
        3,
        Kind::MethodCall(Box::new(base), power, vec![], vec![arg], None),
        result_ty,
    );
    let mut writer = CodeWriter::new();
    super::generate_expr(
        &TsCodegen::new(&module(), &types, &interner),
        &call,
        &mut writer,
    )
    .unwrap();
    writer.finish()
}

#[test]
fn failable_power_keeps_the_exact_result_of_a_narrow_base() {
    let ts = emit_power(NumericWidth::I32, 41, NumericWidth::SignedBits(2048));
    assert!(ts.contains("value: exact.pow(b, c)"), "{ts}");
    assert!(
        ts.contains("result.Result<number | bigint, string>"),
        "{ts}"
    );
}

#[test]
fn conditional_index_checks_the_selected_value() {
    let mut types = TypeTable::new();
    let int = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64));
    let wide = types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(65),
    ));
    let literal = |id, value| Box::new(expr(id, Kind::Literal(HirLiteral::Int(value)), int));
    let sum = expr(
        3,
        Kind::Binary(HirBinOp::Add, literal(4, u64::MAX), literal(5, 1)),
        wide,
    );
    let arm = |value| HirBlock::simple(vec![], Some(value), Span::new(0, 1));
    let index = expr(
        1,
        Kind::If {
            cond: Box::new(expr(
                2,
                Kind::Literal(HirLiteral::Bool(true)),
                types.primitive(Primitive::Bool),
            )),
            then_block: arm(Box::new(sum)),
            then_catch: None,
            else_block: Some(arm(literal(6, 0))),
        },
        wide,
    );
    let mut writer = CodeWriter::new();
    write_bracket_index(
        &TsCodegen::new(&module(), &types, &Interner::new()),
        &index,
        &mut writer,
    )
    .unwrap();
    let ts = writer.finish();
    assert!(ts.starts_with("inf.toNumber("), "{ts}");
    assert_eq!(ts.matches("18446744073709551615n").count(), 1, "{ts}");
}

#[test]
fn narrow_power_can_initialize_a_number_slot() {
    let ts = emit_power(NumericWidth::I8, 3, NumericWidth::I32);
    let dir = tempfile::tempdir_in(env!("CARGO_MANIFEST_DIR")).unwrap();
    let source = format!(
        r#"
        import {{ exact, result }} from "../runtime/index.ts";
        declare function __faberRaise(text: string, cls: number, abort: boolean): Error;
        declare function __faberAbortClass(text: string): number;
        const value: number = {ts};
    "#
    );
    std::fs::write(dir.path().join("power.ts"), source).unwrap();
    let out = std::process::Command::new("tsc")
        .current_dir(dir.path())
        .args([
            "--strict",
            "--noEmit",
            "--allowImportingTsExtensions",
            "--target",
            "ES2022",
            "--module",
            "esnext",
            "--moduleResolution",
            "bundler",
            "power.ts",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn wide_arithmetic_converts_to_float_without_an_index_check() {
    let mut types = TypeTable::new();
    let u64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64));
    let wide = types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::UnsignedBits(65),
    ));
    let literal = |id, n| Box::new(expr(id, Kind::Literal(HirLiteral::Int(n)), u64_ty));
    let sum = expr(
        3,
        Kind::Binary(HirBinOp::Add, literal(1, u64::MAX), literal(2, 1)),
        wide,
    );
    let mut writer = CodeWriter::new();
    super::write_float_conversion(
        &TsCodegen::new(&module(), &types, &Interner::new()),
        &sum,
        None,
        &mut writer,
    )
    .unwrap();
    let ts = writer.finish();
    assert!(ts.starts_with("Number("), "{ts}");
}

#[test]
fn division_by_a_wrapping_word_preserves_the_quotient_and_floors_the_remainder() {
    use radix_hir::HirUnOp;
    use std::{fs, process::Command};
    let mut types = TypeTable::new();
    let wide = types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    ));
    let i64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64));
    let signed = types.intern(Type::ModularWord(NumericWidth::I64));
    let unsigned = types.intern(Type::ModularWord(NumericWidth::U64));
    let literal = |id, value, ty| Box::new(expr(id, Kind::Literal(HirLiteral::Int(value)), ty));
    let product = expr(
        3,
        Kind::Binary(
            HirBinOp::Mul,
            literal(1, i64::MAX as u64, i64_ty),
            literal(2, 3, i64_ty),
        ),
        wide,
    );
    let negative = expr(4, Kind::Unary(HirUnOp::Neg, literal(5, 7, i64_ty)), i64_ty);
    let emit = |op, lhs: &HirExpression, rhs| {
        let mut writer = CodeWriter::new();
        let binary = expr(7, Kind::Binary(op, Box::new(lhs.clone()), rhs), wide);
        super::generate_expr(
            &TsCodegen::new(&module(), &types, &Interner::new()),
            &binary,
            &mut writer,
        )
        .unwrap();
        writer.finish()
    };
    let quotient = emit(HirBinOp::Div, &product, literal(6, 1, signed));
    let floor = emit(HirBinOp::Div, &negative, literal(6, 3, unsigned));
    let remainder = emit(HirBinOp::Mod, &negative, literal(6, 3, unsigned));
    let zero = emit(HirBinOp::Div, &product, literal(6, 0, signed));
    let script = format!(
        r#"
        import {{ exact, inf, modulus }} from "@faber/runtime";
        import assert from "node:assert/strict";
        assert.equal({quotient}, 27670116110564327421n);
        assert.equal({floor}, -3);
        assert.equal({remainder}, 2);
        assert.throws(() => {zero}, {{ message: "modular division failed" }});
    "#
    );
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("division.mjs");
    fs::write(&file, crate::node_artifact::build(&script).unwrap()).unwrap();
    let output = Command::new("node").arg(file).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn signed_and_unsigned_arithmetic_emits_exact_helpers_and_matches_i64_u64() {
    use std::{fs, process::Command};

    let mut types = TypeTable::new();
    let signed_ty = types.primitive(Primitive::Signed);
    let unsigned_ty = types.primitive(Primitive::Unsigned);
    let i64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64));
    let u64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64));
    let interner = Interner::new();
    let mod_hir = module();
    let codegen = TsCodegen::new(&mod_hir, &types, &interner);

    let emit_bin = |op, lhs_val: u64, rhs_val: u64, ty: TypeId| {
        let mut writer = CodeWriter::new();
        let binary = expr(
            3,
            Kind::Binary(
                op,
                Box::new(expr(1, Kind::Literal(HirLiteral::Int(lhs_val)), ty)),
                Box::new(expr(2, Kind::Literal(HirLiteral::Int(rhs_val)), ty)),
            ),
            ty,
        );
        super::generate_expr(&codegen, &binary, &mut writer).unwrap();
        writer.finish()
    };

    for (op, expected_substr) in [
        (HirBinOp::Add, "exact.add("),
        (HirBinOp::Sub, "exact.sub("),
        (HirBinOp::Mul, "(24n * 7n)"),
        (HirBinOp::Div, "exact.div("),
        (HirBinOp::Mod, "exact.mod("),
    ] {
        let signed_ts = emit_bin(op, 24, 7, signed_ty);
        let i64_ts = emit_bin(op, 24, 7, i64_ty);
        assert!(signed_ts.contains(expected_substr), "{signed_ts}");
        assert_eq!(signed_ts, i64_ts, "op {op:?} mismatch for signed vs i64");

        let unsigned_ts = emit_bin(op, 24, 7, unsigned_ty);
        let u64_ts = emit_bin(op, 24, 7, u64_ty);
        assert!(unsigned_ts.contains(expected_substr), "{unsigned_ts}");
        assert_eq!(
            unsigned_ts, u64_ts,
            "op {op:?} mismatch for unsigned vs u64"
        );
    }

    // Minimal reproducer from #10: `((24 / 4294967296) / 16777216) % 256` must
    // emit exact integer helpers and evaluate to 0 instead of a float / trap.
    let emit_div_mod = |ty: TypeId| {
        let total_bits = Box::new(expr(1, Kind::Literal(HirLiteral::Int(24)), ty));
        let pow32 = Box::new(expr(2, Kind::Literal(HirLiteral::Int(4_294_967_296)), ty));
        let hi = Box::new(expr(3, Kind::Binary(HirBinOp::Div, total_bits, pow32), ty));
        let pow24 = Box::new(expr(4, Kind::Literal(HirLiteral::Int(16_777_216)), ty));
        let shifted = Box::new(expr(5, Kind::Binary(HirBinOp::Div, hi, pow24), ty));
        let byte_mod = Box::new(expr(6, Kind::Literal(HirLiteral::Int(256)), ty));
        let rem = expr(7, Kind::Binary(HirBinOp::Mod, shifted, byte_mod), ty);
        let mut writer = CodeWriter::new();
        super::generate_expr(&codegen, &rem, &mut writer).unwrap();
        writer.finish()
    };

    let signed_div_mod = emit_div_mod(signed_ty);
    let unsigned_div_mod = emit_div_mod(unsigned_ty);
    assert!(
        signed_div_mod.starts_with("exact.mod(exact.div(exact.div("),
        "{signed_div_mod}"
    );
    assert_eq!(signed_div_mod, emit_div_mod(i64_ty));
    assert_eq!(unsigned_div_mod, emit_div_mod(u64_ty));

    let script = format!(
        r#"
        import {{ exact }} from "@faber/runtime";
        import assert from "node:assert/strict";
        assert.equal({signed_div_mod}, 0);
        assert.equal({unsigned_div_mod}, 0);
    "#
    );
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("signed_unsigned_div_mod.mjs");
    fs::write(&file, crate::node_artifact::build(&script).unwrap()).unwrap();
    let output = Command::new("node").arg(file).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn signed_and_unsigned_emit_numerus_display_hint() {
    let mut types = TypeTable::new();
    let signed_ty = types.primitive(Primitive::Signed);
    let unsigned_ty = types.primitive(Primitive::Unsigned);
    let int_ty = types.primitive(Primitive::Int);
    let i64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64));
    let u64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64));
    let opt_signed = types.option(signed_ty);
    let opt_unsigned = types.option(unsigned_ty);
    let interner = Interner::new();
    let mod_hir = module();
    let codegen = TsCodegen::new(&mod_hir, &types, &interner);

    let hint_of = |ty: TypeId| {
        let mut writer = CodeWriter::new();
        super::write_display_hint_for_type(ty, &codegen, &mut writer);
        writer.finish()
    };

    assert_eq!(hint_of(signed_ty), "\"numerus\"");
    assert_eq!(hint_of(unsigned_ty), "\"numerus\"");
    assert_eq!(hint_of(int_ty), "\"numerus\"");
    assert_eq!(hint_of(i64_ty), "\"numerus\"");
    assert_eq!(hint_of(u64_ty), "\"numerus\"");
    assert_eq!(
        hint_of(opt_signed),
        "{ kind: \"nullable\", inner: \"numerus\" }"
    );
    assert_eq!(
        hint_of(opt_unsigned),
        "{ kind: \"nullable\", inner: \"numerus\" }"
    );
}

#[test]
fn signed_and_unsigned_failable_scalar_arith_methods_match_i64_u64() {
    use radix_hir::{HirCatch, HirStatement, HirStatementKind};
    use radix_types::SemanticMutability;
    use std::{fs, process::Command};

    let mut types = TypeTable::new();
    let signed_ty = types.primitive(Primitive::Signed);
    let unsigned_ty = types.primitive(Primitive::Unsigned);
    let i64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I64));
    let u64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U64));
    let sized_signed_i64_ty =
        types.intern(Type::SizedNumeric(Primitive::Signed, NumericWidth::I64));
    let sized_unsigned_u64_ty =
        types.intern(Type::SizedNumeric(Primitive::Unsigned, NumericWidth::U64));
    let sized_signed_i32_ty =
        types.intern(Type::SizedNumeric(Primitive::Signed, NumericWidth::I32));
    let i32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I32));
    let sized_unsigned_u32_ty =
        types.intern(Type::SizedNumeric(Primitive::Unsigned, NumericWidth::U32));
    let u32_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::U32));
    let inf_signed_ty = types.intern(Type::SizedNumeric(Primitive::Signed, NumericWidth::Inf));
    let dec_unsigned_ty = types.intern(Type::SizedNumeric(Primitive::Unsigned, NumericWidth::D64));
    let ref_signed_ty = types.reference(SemanticMutability::Mutable, signed_ty);
    let text_ty = types.primitive(Primitive::String);
    let void_ty = types.primitive(Primitive::Void);

    let mut interner = Interner::new();
    let alias_unsigned_ty = types.intern(Type::Alias(radix_hir::DefId(99), unsigned_ty));

    let methods = [
        ("divisa", "exact.div("),
        ("modulata", "exact.mod("),
        ("power", "exact.pow("),
        ("sinistrata", "exact.shl("),
        ("dextrata", "exact.shr("),
    ];
    let mutating_methods = [
        ("divida", "exact.div("),
        ("modula", "exact.mod("),
        ("sinistra", "exact.shl("),
        ("dextra", "exact.shr("),
    ];

    let method_syms: Vec<(&str, &str, radix_lexer::Symbol)> = methods
        .iter()
        .map(|(name, expected)| (*name, *expected, interner.intern(name)))
        .collect();
    let mutating_syms: Vec<(&str, &str, radix_lexer::Symbol)> = mutating_methods
        .iter()
        .map(|(name, expected)| (*name, *expected, interner.intern(name)))
        .collect();

    let err_sym = interner.intern("err");
    let x_def = radix_hir::DefId(10);
    let mod_hir = module();
    let codegen = TsCodegen::new(&mod_hir, &types, &interner);

    for (_, _, sym) in method_syms.iter().chain(mutating_syms.iter()) {
        assert!(codegen.is_failable_scalar_arith_method_call(Some(signed_ty), *sym));
        assert!(codegen.is_failable_scalar_arith_method_call(Some(unsigned_ty), *sym));
        assert!(codegen.is_failable_scalar_arith_method_call(Some(sized_signed_i64_ty), *sym));
        assert!(codegen.is_failable_scalar_arith_method_call(Some(sized_unsigned_u64_ty), *sym));
        assert!(codegen.is_failable_scalar_arith_method_call(Some(sized_signed_i32_ty), *sym));
        assert!(codegen.is_failable_scalar_arith_method_call(Some(sized_unsigned_u32_ty), *sym));
        assert!(codegen.is_failable_scalar_arith_method_call(Some(ref_signed_ty), *sym));
        assert!(codegen.is_failable_scalar_arith_method_call(Some(alias_unsigned_ty), *sym));
        assert!(!codegen.is_failable_scalar_arith_method_call(Some(inf_signed_ty), *sym));
        assert!(!codegen.is_failable_scalar_arith_method_call(Some(dec_unsigned_ty), *sym));
    }

    let emit_value_call = |sym: radix_lexer::Symbol, lhs: u64, rhs: u64, ty: TypeId, raw: bool| {
        let base = expr(1, Kind::Literal(HirLiteral::Int(lhs)), ty);
        let arg = HirCallArg {
            name: None,
            spread: false,
            marker: None,
            span: base.span,
            expr: expr(2, Kind::Literal(HirLiteral::Int(rhs)), ty),
        };
        let call = expr(
            3,
            Kind::MethodCall(Box::new(base), sym, vec![], vec![arg], None),
            ty,
        );
        if raw {
            codegen.mark_result_call(&call);
        }
        let mut writer = CodeWriter::new();
        super::generate_expr(&codegen, &call, &mut writer).unwrap();
        if raw {
            codegen.unmark_result_call(&call);
        }
        writer.finish()
    };

    let emit_mutating_call = |sym: radix_lexer::Symbol, rhs: u64, ty: TypeId| {
        let receiver = expr(1, Kind::Path(x_def), ty);
        let arg = HirCallArg {
            name: None,
            spread: false,
            marker: None,
            span: receiver.span,
            expr: expr(2, Kind::Literal(HirLiteral::Int(rhs)), ty),
        };
        let call = expr(
            3,
            Kind::MethodCall(Box::new(receiver), sym, vec![], vec![arg], None),
            void_ty,
        );
        let mut writer = CodeWriter::new();
        super::generate_expr(&codegen, &call, &mut writer).unwrap();
        writer.finish()
    };

    for (name, expected_helper, sym) in &method_syms {
        for raw in [true, false] {
            let signed_ts = emit_value_call(*sym, 24, 3, signed_ty, raw);
            let i64_ts = emit_value_call(*sym, 24, 3, i64_ty, raw);
            assert!(
                signed_ts.contains(expected_helper),
                "{name} (raw={raw}): {signed_ts}"
            );
            assert_eq!(signed_ts, i64_ts, "{name} mismatch for signed vs i64");
            assert_eq!(
                emit_value_call(*sym, 24, 3, sized_signed_i64_ty, raw),
                i64_ts,
                "{name} mismatch for sized signed i64 vs i64"
            );
            assert_eq!(
                emit_value_call(*sym, 24, 3, sized_signed_i32_ty, raw),
                emit_value_call(*sym, 24, 3, i32_ty, raw),
                "{name} mismatch for sized signed i32 vs i32"
            );

            let unsigned_ts = emit_value_call(*sym, 24, 3, unsigned_ty, raw);
            let u64_ts = emit_value_call(*sym, 24, 3, u64_ty, raw);
            assert!(
                unsigned_ts.contains(expected_helper),
                "{name} (raw={raw}): {unsigned_ts}"
            );
            assert_eq!(unsigned_ts, u64_ts, "{name} mismatch for unsigned vs u64");
            assert_eq!(
                emit_value_call(*sym, 24, 3, sized_unsigned_u64_ty, raw),
                u64_ts,
                "{name} mismatch for sized unsigned u64 vs u64"
            );
            assert_eq!(
                emit_value_call(*sym, 24, 3, sized_unsigned_u32_ty, raw),
                emit_value_call(*sym, 24, 3, u32_ty, raw),
                "{name} mismatch for sized unsigned u32 vs u32"
            );
        }
    }

    for (name, expected_helper, sym) in &mutating_syms {
        let signed_ts = emit_mutating_call(*sym, 3, signed_ty);
        let i64_ts = emit_mutating_call(*sym, 3, i64_ty);
        assert!(signed_ts.contains(expected_helper), "{name}: {signed_ts}");
        assert_eq!(signed_ts, i64_ts, "{name} mismatch for signed vs i64");
        assert_eq!(
            emit_mutating_call(*sym, 3, sized_signed_i64_ty),
            i64_ts,
            "{name} mismatch for sized signed i64 vs i64"
        );
        assert_eq!(
            emit_mutating_call(*sym, 3, ref_signed_ty),
            i64_ts,
            "{name} mismatch for ref(signed) vs i64"
        );

        let unsigned_ts = emit_mutating_call(*sym, 3, unsigned_ty);
        let u64_ts = emit_mutating_call(*sym, 3, u64_ty);
        assert!(
            unsigned_ts.contains(expected_helper),
            "{name}: {unsigned_ts}"
        );
        assert_eq!(unsigned_ts, u64_ts, "{name} mismatch for unsigned vs u64");
        assert_eq!(
            emit_mutating_call(*sym, 3, sized_unsigned_u64_ty),
            u64_ts,
            "{name} mismatch for sized unsigned u64 vs u64"
        );
    }

    // Verify a nested failable scalar arith call on `signed` inside `fac`/`cape`
    // wraps the region with the error-channel sentinel catch instead of failing closed.
    let handled_call = |ty: TypeId, sym: radix_lexer::Symbol, rhs: u64| {
        let base = expr(11, Kind::Literal(HirLiteral::Int(24)), ty);
        let arg = HirCallArg {
            name: None,
            spread: false,
            marker: None,
            span: base.span,
            expr: expr(12, Kind::Literal(HirLiteral::Int(rhs)), ty),
        };
        let call = expr(
            13,
            Kind::MethodCall(Box::new(base), sym, vec![], vec![arg], None),
            ty,
        );
        expr(
            14,
            Kind::Handled {
                body: HirBlock::simple(
                    vec![HirStatement {
                        id: HirId(15),
                        kind: HirStatementKind::Expr(call),
                        span: Span::new(0, 1),
                    }],
                    Some(Box::new(expr(16, Kind::Literal(HirLiteral::Int(1)), ty))),
                    Span::new(0, 1),
                ),
                catch: Box::new(HirCatch {
                    binding_def_id: radix_hir::DefId(20),
                    binding_name: err_sym,
                    binding_ty: Some(text_ty),
                    body: HirBlock::simple(
                        vec![],
                        Some(Box::new(expr(17, Kind::Literal(HirLiteral::Int(99)), ty))),
                        Span::new(0, 1),
                    ),
                    span: Span::new(0, 1),
                }),
            },
            ty,
        )
    };
    let div_sym = method_syms[0].2;
    let mut handled_writer = CodeWriter::new();
    super::generate_expr(
        &codegen,
        &handled_call(signed_ty, div_sym, 0),
        &mut handled_writer,
    )
    .unwrap();
    let handled_ts = handled_writer.finish();
    assert!(handled_ts.contains("__faberFail"), "{handled_ts}");

    // Execute raw `result.Result` expressions in Node to verify both success and
    // error-channel failures for `signed` and `unsigned`.
    let signed_div_ok = emit_value_call(method_syms[0].2, 24, 5, signed_ty, true);
    let signed_div_zero = emit_value_call(method_syms[0].2, 24, 0, signed_ty, true);
    let unsigned_mod_ok = emit_value_call(method_syms[1].2, 24, 5, unsigned_ty, true);
    let unsigned_mod_zero = emit_value_call(method_syms[1].2, 24, 0, unsigned_ty, true);
    let signed_pow_ok = emit_value_call(method_syms[2].2, 2, 60, signed_ty, true);
    let unsigned_shl_ok = emit_value_call(method_syms[3].2, 1, 63, unsigned_ty, true);
    let unsigned_shl_ovf = emit_value_call(method_syms[3].2, 1, 64, unsigned_ty, true);
    let signed_shr_ok = emit_value_call(method_syms[4].2, 24, 2, signed_ty, true);

    let script = format!(
        r#"
        import {{ exact, result }} from "@faber/runtime";
        import assert from "node:assert/strict";
        assert.deepEqual({signed_div_ok}, {{ ok: true, value: 4 }});
        assert.deepEqual({signed_div_zero}, {{ ok: false, error: "integer division failed" }});
        assert.deepEqual({unsigned_mod_ok}, {{ ok: true, value: 4 }});
        assert.deepEqual({unsigned_mod_zero}, {{ ok: false, error: "integer division failed" }});
        assert.deepEqual({signed_pow_ok}, {{ ok: true, value: 1152921504606846976n }});
        assert.deepEqual({unsigned_shl_ok}, {{ ok: true, value: 9223372036854775808n }});
        assert.deepEqual({unsigned_shl_ovf}, {{ ok: false, error: "integer overflow" }});
        assert.deepEqual({signed_shr_ok}, {{ ok: true, value: 6 }});
    "#
    );
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("signed_unsigned_failable_arith.mjs");
    fs::write(&file, crate::node_artifact::build(&script).unwrap()).unwrap();
    let output = Command::new("node").arg(file).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn direct_superscript_power_traps_without_do_catch_recovery() {
    use radix_hir::{
        HirBlock, HirCatch, HirLocal, HirLocalSize, HirStatement, HirStatementKind, HirUnOp,
    };
    use std::fs;
    use std::process::Command;

    let mut types = TypeTable::new();
    let signed_ty = types.primitive(Primitive::Signed);
    let i8_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I8));
    let i16_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::I16));
    let i128_ty = types.intern(Type::SizedNumeric(
        Primitive::Int,
        NumericWidth::SignedBits(128),
    ));
    let d64_ty = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::D64));
    let text_ty = types.primitive(Primitive::String);
    let mut interner = Interner::new();
    let glyph_pow = interner.intern("__faber_glyph_power:direct");
    let err_sym = interner.intern("err");
    let y_sym = interner.intern("y");

    let neg_exp = expr(
        10,
        Kind::MethodCall(
            Box::new(expr(11, Kind::Literal(HirLiteral::Int(2)), signed_ty)),
            glyph_pow,
            vec![],
            vec![HirCallArg {
                name: None,
                spread: false,
                marker: None,
                span: Span::new(0, 1),
                expr: expr(
                    12,
                    Kind::Unary(
                        HirUnOp::Neg,
                        Box::new(expr(13, Kind::Literal(HirLiteral::Int(1)), signed_ty)),
                    ),
                    signed_ty,
                ),
            }],
            None,
        ),
        signed_ty,
    );
    let handled_neg = expr(
        14,
        Kind::Handled {
            body: HirBlock::simple(
                vec![HirStatement {
                    id: HirId(15),
                    kind: HirStatementKind::Local(HirLocal {
                        def_id: radix_hir::DefId(30),
                        name: y_sym,
                        ty: Some(signed_ty),
                        mutable: false,
                        init: Some(neg_exp),
                        is_await: false,
                        runtime_provided: false,
                        await_store: None,
                        size: HirLocalSize::None,
                    }),
                    span: Span::new(0, 1),
                }],
                Some(Box::new(expr(
                    16,
                    Kind::Literal(HirLiteral::Int(1)),
                    signed_ty,
                ))),
                Span::new(0, 1),
            ),
            catch: Box::new(HirCatch {
                binding_def_id: radix_hir::DefId(31),
                binding_name: err_sym,
                binding_ty: Some(text_ty),
                body: HirBlock::simple(
                    vec![],
                    Some(Box::new(expr(
                        17,
                        Kind::Literal(HirLiteral::Int(99)),
                        signed_ty,
                    ))),
                    Span::new(0, 1),
                ),
                span: Span::new(0, 1),
            }),
        },
        signed_ty,
    );
    let mut hir = module();
    hir.entry = Some(HirBlock::simple(
        vec![],
        Some(Box::new(handled_neg.clone())),
        Span::new(0, 1),
    ));
    let codegen = TsCodegen::new(&hir, &types, &interner);

    let emit_direct = |base_expr: HirExpression, exp_val: i64, res_ty: TypeId| {
        let exp_expr = if exp_val < 0 {
            expr(
                90,
                Kind::Unary(
                    HirUnOp::Neg,
                    Box::new(expr(
                        91,
                        Kind::Literal(HirLiteral::Int((-exp_val) as u64)),
                        signed_ty,
                    )),
                ),
                signed_ty,
            )
        } else {
            expr(
                91,
                Kind::Literal(HirLiteral::Int(exp_val as u64)),
                signed_ty,
            )
        };
        let arg = HirCallArg {
            name: None,
            spread: false,
            marker: None,
            span: base_expr.span,
            expr: exp_expr,
        };
        let call = expr(
            92,
            Kind::MethodCall(Box::new(base_expr), glyph_pow, vec![], vec![arg], None),
            res_ty,
        );
        let mut writer = CodeWriter::new();
        super::generate_expr(&codegen, &call, &mut writer).unwrap();
        writer.finish()
    };

    // 1. Direct superscript power on `signed` (`i64`) and `i8` returns numeric values.
    let i8_sq = emit_direct(
        expr(1, Kind::Literal(HirLiteral::Int(12)), i8_ty),
        2,
        i16_ty,
    );
    let signed_sq = emit_direct(
        expr(2, Kind::Literal(HirLiteral::Int(10_000_000_000)), signed_ty),
        2,
        i128_ty,
    );
    let dec_neg = emit_direct(
        expr(3, Kind::Literal(HirLiteral::Int(2)), d64_ty),
        -1,
        d64_ty,
    );
    assert!(i8_sq.contains("exact.pow("), "{i8_sq}");
    assert!(signed_sq.contains("exact.pow("), "{signed_sq}");

    // 2. Direct superscript negative exponent inside `do/catch` must throw fatal `__faberTrap`
    //    and bypass `do/catch` recovery (`ok: false`).
    let mut handled_writer = CodeWriter::new();
    super::generate_expr(&codegen, &handled_neg, &mut handled_writer).unwrap();
    let handled_ts = handled_writer.finish();
    assert!(!handled_ts.contains("__faberFail"), "{handled_ts}");

    let script = format!(
        r#"
        import {{ dec, exact, result }} from "@faber/runtime";
        import assert from "node:assert/strict";
        function __faberRaise(text, cls, abort) {{
            return Object.assign(new Error(text), {{ __faberTrap: true, __faberClass: cls, __faberAbortLine: abort }});
        }}
        assert.equal({i8_sq}, 144);
        assert.equal({signed_sq}, 100000000000000000000n);
        assert.throws(
            () => {{ return ({handled_ts}); }},
            (e) => e instanceof Error && e.__faberTrap === true && e.__faberClass === 70 && e.__faberConversion === undefined
        );
        assert.throws(
            () => {{ return ({dec_neg}); }},
            (e) => e instanceof Error && e.__faberTrap === true && e.__faberClass === 70 && e.__faberConversion === undefined
        );
    "#
    );
    let dir = tempfile::tempdir().unwrap();
    let file = dir.path().join("direct_superscript_power_traps.mjs");
    fs::write(&file, crate::node_artifact::build(&script).unwrap()).unwrap();
    let output = Command::new("node").arg(file).output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}
