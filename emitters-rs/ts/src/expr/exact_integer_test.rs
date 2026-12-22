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
