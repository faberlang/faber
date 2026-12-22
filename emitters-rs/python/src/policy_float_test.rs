//! N7E-9 (D1, D2, D3): the Python backend lowers `trapping<W>` and
//! `saturating<W>` float cells. A `saturating` cell clamps at stores and
//! conversions and traps on NaN; a `trapping` cell is checked at those same
//! boundaries, never per operation.

use super::*;
use radix_hir::{
    HirBinOp, HirBlock, HirConversionTarget, HirExpression, HirExpressionKind, HirId, HirLiteral,
    HirStatement, HirStatementKind, HirStoreKind, HirStoreSite,
};
use radix_lexer::{Interner, Span};
use radix_types::{FloatPolicy, NumericWidth, Primitive, Type, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: span(),
    }
}

fn entry(statements: Vec<HirStatement>) -> HirModule {
    HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(statements, None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }
}

fn statement(id: u32, node: HirExpression) -> HirStatement {
    HirStatement {
        id: HirId(id),
        kind: HirStatementKind::Expr(node),
        span: span(),
    }
}

fn emit(hir: &HirModule, types: &TypeTable, interner: &Interner) -> String {
    PythonCodegen::new(hir, types, interner)
        .generate(hir, types, interner)
        .map(|output| output.code)
        .expect("a float cell emits")
}

fn float_literal(id: u32, value: f64, ty: TypeId) -> HirExpression {
    expr(
        id,
        HirExpressionKind::Literal(HirLiteral::Float(value)),
        Some(ty),
    )
}

fn cell(policy: FloatPolicy, width: NumericWidth) -> Type {
    Type::PolicyFloat(policy, width)
}

/// `declaration of u`: an implicit store of `1.5 * 2.0` into a cell.
fn store_probe(target: Type) -> String {
    let mut interner = Interner::new();
    let slot = interner.intern("u");
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let target = types.intern(target);
    let product = expr(
        1,
        HirExpressionKind::Binary(
            HirBinOp::Mul,
            Box::new(float_literal(2, 1.5, float)),
            Box::new(float_literal(3, 2.0, float)),
        ),
        Some(float),
    );
    let store = expr(
        4,
        HirExpressionKind::Conversion {
            source: Box::new(product),
            target: HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: Some(HirStoreSite {
                kind: HirStoreKind::Declaration,
                slot: Some(slot),
                inferred_from: None,
                inferred_text: None,
            }),
        },
        Some(target),
    );
    emit(&entry(vec![statement(5, store)]), &types, &interner)
}

/// An authored `1.5 ↦ cell`, with a `⊥ 7.0` recovery when `recover`.
fn conversion_probe(target: Type, recover: bool) -> String {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let float = types.primitive(Primitive::Float);
    let target = types.intern(target);
    let recovery = recover.then(|| Box::new(float_literal(3, 7.0, float)));
    let node = expr(
        1,
        HirExpressionKind::Conversion {
            source: Box::new(float_literal(2, 1.5, float)),
            target: HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery,
            route: None,
            implicit: None,
        },
        Some(target),
    );
    emit(&entry(vec![statement(4, node)]), &types, &interner)
}

/// A `textus` source parsing into a float destination.
fn text_conversion_probe(target: Type) -> String {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let text = types.primitive(Primitive::String);
    let target = types.intern(target);
    let literal = expr(
        1,
        HirExpressionKind::Literal(HirLiteral::String(interner.intern("1.5"))),
        Some(text),
    );
    let node = expr(
        2,
        HirExpressionKind::Conversion {
            source: Box::new(literal),
            target: HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        Some(target),
    );
    emit(&entry(vec![statement(3, node)]), &types, &interner)
}

/// A `numerus` decimal source converting into a float destination.
fn decimal_conversion_probe(target: Type) -> String {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let decimal = types.primitive(Primitive::Decimal);
    let target = types.intern(target);
    let text = interner.intern("1.5");
    let literal = expr(
        1,
        HirExpressionKind::Literal(HirLiteral::FloatText {
            value: 1.5,
            text,
            atom: None,
        }),
        Some(decimal),
    );
    let node = expr(
        2,
        HirExpressionKind::Conversion {
            source: Box::new(literal),
            target: HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        Some(target),
    );
    emit(&entry(vec![statement(3, node)]), &types, &interner)
}

#[test]
fn policy_float_trapping_store_names_the_tie_of_each_width() {
    let f64_code = store_probe(cell(FloatPolicy::Trapping, NumericWidth::F64));
    assert!(f64_code.contains("float(\"inf\"), \"f64\""), "{f64_code}");
    let f16_code = store_probe(cell(FloatPolicy::Trapping, NumericWidth::F16));
    assert!(f16_code.contains("65520.0, \"f16\""), "{f16_code}");
    let bf16_code = store_probe(cell(FloatPolicy::Trapping, NumericWidth::BF16));
    assert!(
        bf16_code.contains("3.39617752923046e38, \"bf16\""),
        "{bf16_code}"
    );
}

#[test]
fn policy_float_trapping_conversion_checks_the_result_once() {
    let code = conversion_probe(cell(FloatPolicy::Trapping, NumericWidth::F32), false);
    assert!(code.contains("def _faber_fcell_trap("), "{code}");
    assert!(code.contains("class FaberTrap"), "{code}");
    assert!(
        code.contains("_faber_fcell_trap(float(1.5), 3.4028235677973366e38)"),
        "{code}"
    );
    let recovered = conversion_probe(cell(FloatPolicy::Trapping, NumericWidth::F64), true);
    assert!(
        recovered.contains("_faber_fcell(float(1.5), float(\"inf\"), lambda: 7.0)"),
        "{recovered}"
    );
}

/// An authored `1152921573326323713 ↦ float` with the exact integer source
/// (the unbounded `inf`, so every width is in the value's range).
fn int_conversion_probe(target: Type) -> String {
    let interner = Interner::new();
    let mut types = TypeTable::new();
    let int = types.intern(Type::SizedNumeric(Primitive::Int, NumericWidth::Inf));
    let target = types.intern(target);
    let big = expr(
        1,
        HirExpressionKind::Literal(HirLiteral::Int(
            (1_u64 << 60) + (1_u64 << 36) + 1, // 1152921573326323713
        )),
        Some(int),
    );
    let node = expr(
        2,
        HirExpressionKind::Conversion {
            source: Box::new(big),
            target: HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit: None,
        },
        Some(target),
    );
    emit(&entry(vec![statement(3, node)]), &types, &interner)
}

/// `int ↦ f32` rounds once, nearest-even, from the integer (the runner's
/// scalar conversion): 2^60 + 2^36 + 1 sits just above the tie of two `f32`
/// values, so the `f64` detour (`float(...)`, then an `f32` rounding) lands
/// on the tie and picks 2^60, where the exact value rounds to 2^60 + 2^37.
#[test]
fn policy_float_int_to_f32_rounds_once() {
    let code = int_conversion_probe(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    assert!(code.contains("def _faber_i2f32(value):"), "{code}");
    assert!(code.contains("_faber_i2f32(1152921573326323713)"), "{code}");
    // A trapping `f32` cell checks the once-rounded result.
    let trapped = int_conversion_probe(cell(FloatPolicy::Trapping, NumericWidth::F32));
    assert!(
        trapped.contains(
            "_faber_fcell_trap(_faber_i2f32(1152921573326323713), 3.4028235677973366e38)"
        ),
        "{trapped}"
    );
    // The `f64` row is untouched: an `inf` source still takes `_faber_i2f`.
    let f64_code = int_conversion_probe(Type::Primitive(Primitive::Float));
    assert!(
        f64_code.contains("_faber_i2f(1152921573326323713)"),
        "{f64_code}"
    );
    // The half widths slot-round the f64 carrier: the integer source detours
    // through `_faber_i2f` and the destination format rounds it.
    let f16_code = int_conversion_probe(Type::SizedNumeric(Primitive::Float, NumericWidth::F16));
    assert!(f16_code.contains("def _faber_f16("), "{f16_code}");
    assert!(
        f16_code.contains("_faber_f16(_faber_i2f(1152921573326323713))"),
        "{f16_code}"
    );
}

/// A numeric conversion into `f16`/`bf16` rounds into the destination format:
/// the helper is defined and wraps the f64 carrier at the conversion site.
#[test]
fn conversion_into_half_floats_rounds_at_the_destination() {
    let f16_code = conversion_probe(
        Type::SizedNumeric(Primitive::Float, NumericWidth::F16),
        false,
    );
    assert!(f16_code.contains("def _faber_f16("), "{f16_code}");
    assert!(f16_code.contains("_faber_f16(float(1.5))"), "{f16_code}");
    let bf16_code = conversion_probe(
        Type::SizedNumeric(Primitive::Float, NumericWidth::BF16),
        false,
    );
    assert!(bf16_code.contains("def _faber_bf16("), "{bf16_code}");
    assert!(bf16_code.contains("_faber_bf16(float(1.5))"), "{bf16_code}");
    // The `f32` row keeps its own helper: no half rounding there.
    let f32_code = conversion_probe(
        Type::SizedNumeric(Primitive::Float, NumericWidth::F32),
        false,
    );
    assert!(!f32_code.contains("_faber_f16("), "{f32_code}");
    assert!(!f32_code.contains("_faber_bf16("), "{f32_code}");
    // A parsed `textus` narrows at the destination slot like the runner.
    let text_code = text_conversion_probe(Type::SizedNumeric(Primitive::Float, NumericWidth::F16));
    assert!(text_code.contains("def _faber_text_float("), "{text_code}");
    assert!(text_code.contains("def _faber_f16("), "{text_code}");
    assert!(
        text_code.contains("_faber_f16(_faber_text_float("),
        "{text_code}"
    );
    // A decimal source detours through its `f64` carrier, so the half
    // destination rounds that carrier once more.
    let decimal_f16 =
        decimal_conversion_probe(Type::SizedNumeric(Primitive::Float, NumericWidth::F16));
    assert!(decimal_f16.contains("def _faber_f16("), "{decimal_f16}");
    assert!(
        decimal_f16.contains("_faber_f16(_faber_dec_f64("),
        "{decimal_f16}"
    );
    let decimal_bf16 =
        decimal_conversion_probe(Type::SizedNumeric(Primitive::Float, NumericWidth::BF16));
    assert!(decimal_bf16.contains("def _faber_bf16("), "{decimal_bf16}");
    assert!(
        decimal_bf16.contains("_faber_bf16(_faber_dec_f64("),
        "{decimal_bf16}"
    );
    // The `f32` (and `f64`) rows keep the bare carrier: no half round there.
    let decimal_f32 =
        decimal_conversion_probe(Type::SizedNumeric(Primitive::Float, NumericWidth::F32));
    assert!(!decimal_f32.contains("_faber_f16("), "{decimal_f32}");
    assert!(!decimal_f32.contains("_faber_bf16("), "{decimal_f32}");
    assert!(!decimal_f32.contains("def _faber_f16("), "{decimal_f32}");
    assert!(decimal_f32.contains("_faber_dec_f64("), "{decimal_f32}");
    // A trapping half cell keeps its raw-carrier tie check: no half round.
    let trapping = decimal_conversion_probe(cell(FloatPolicy::Trapping, NumericWidth::F16));
    assert!(
        trapping.contains("_faber_fcell_trap(_faber_dec_f64("),
        "{trapping}"
    );
    assert!(!trapping.contains("def _faber_f16("), "{trapping}");
}
