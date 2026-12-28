//! Regression tests for `exact_int` emission of proven-fitting stores whose
//! envelope fits the destination width (such as `i128`) without fitting any
//! ≤64-bit native carrier.

use super::*;
use crate::module::RustCodegen;
use radix_codegen_shared::CodeWriter;
use radix_hir::{DefId, HirConversionTarget, HirId, HirModule, HirStoreKind, HirStoreSite};
use radix_lexer::{Interner, Span};
use radix_types::{IntPolicy, NumericWidth, Primitive, TypeTable};

fn expr(id: u32, kind: HirExpressionKind, ty: Option<TypeId>) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind,
        ty,
        span: Span::new(0, 1),
    }
}

fn path(id: u32, def: u32, ty: TypeId) -> HirExpression {
    expr(id, HirExpressionKind::Path(DefId(def)), Some(ty))
}

fn int_lit(id: u32, value: u64, ty: TypeId) -> HirExpression {
    expr(
        id,
        HirExpressionKind::Literal(HirLiteral::Int(value)),
        Some(ty),
    )
}

fn return_site() -> HirStoreSite {
    HirStoreSite {
        kind: HirStoreKind::Return,
        slot: None,
        inferred_from: None,
        inferred_text: None,
    }
}

fn convert(
    id: u32,
    source: HirExpression,
    target: TypeId,
    implicit: Option<HirStoreSite>,
) -> HirExpression {
    expr(
        id,
        HirExpressionKind::Conversion {
            source: Box::new(source),
            target: HirConversionTarget::Type(target),
            params: Vec::new(),
            recovery: None,
            route: None,
            implicit,
        },
        Some(target),
    )
}

fn emit_store(store: &HirExpression, types: &TypeTable) -> Result<String, CodegenError> {
    let interner = Interner::new();
    let program = HirModule {
        items: Vec::new(),
        entry: None,
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    };
    let codegen = RustCodegen::new(&program, &interner);
    let mut writer = CodeWriter::new();
    crate::expr::generate_expr(&codegen, store, types, &mut writer, false, false, false)?;
    Ok(writer.finish())
}

#[test]
fn proven_fitting_i128_store_falls_back_when_envelope_has_no_native_carrier() {
    let mut types = TypeTable::new();
    let i64_ty = types.sized_numeric(Primitive::Int, NumericWidth::I64);
    let i128_ty = types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128));
    let u64_ty = types.sized_numeric(Primitive::Int, NumericWidth::U64);

    // `(to_v: i64 ↦ i128) + (1 ↦ i128)` stored into `i128`:
    // envelope is `[i64::MIN, i64::MAX + 1]`, which fits `i128` but no ≤64-bit carrier.
    let add_i64_one = expr(
        10,
        HirExpressionKind::Binary(
            HirBinOp::Add,
            Box::new(convert(11, path(12, 1, i64_ty), i128_ty, None)),
            Box::new(convert(13, int_lit(14, 1, i64_ty), i128_ty, None)),
        ),
        Some(i128_ty),
    );
    let add_i64_one_store = convert(15, add_i64_one.clone(), i128_ty, Some(return_site()));
    let emitted = emit_store(&add_i64_one_store, &types)
        .expect("i64->i128 + 1 stored into i128 must not fail native re-proof");
    assert!(
        emitted.contains("faber::exact::add("),
        "expected exact add fallback inside ruling-17a cap, got: {emitted}"
    );

    // `(to_v: i64 ↦ i128) - (from_v: i64 ↦ i128)` stored into `i128`:
    // envelope is `[-(2^64 - 1), 2^64 - 1]`, beyond the 64-bit cap.
    let sub_i64_pair = expr(
        20,
        HirExpressionKind::Binary(
            HirBinOp::Sub,
            Box::new(convert(21, path(22, 1, i64_ty), i128_ty, None)),
            Box::new(convert(23, path(24, 2, i64_ty), i128_ty, None)),
        ),
        Some(i128_ty),
    );
    let sub_i64_pair_store = convert(25, sub_i64_pair, i128_ty, Some(return_site()));
    let emitted = emit_store(&sub_i64_pair_store, &types)
        .expect("i64->i128 - i64->i128 stored into i128 must not fail native re-proof");
    assert!(
        emitted.contains("faber::exact::sub_wide("),
        "expected wide checked sub fallback beyond ruling-17a cap, got: {emitted}"
    );

    // `(a: u64 ↦ i128) + (1 ↦ i128)` stored into `i128`:
    // envelope is `[0, u64::MAX + 1]`, beyond the 64-bit cap.
    let add_u64_one = expr(
        30,
        HirExpressionKind::Binary(
            HirBinOp::Add,
            Box::new(convert(31, path(32, 3, u64_ty), i128_ty, None)),
            Box::new(convert(33, int_lit(34, 1, i64_ty), i128_ty, None)),
        ),
        Some(i128_ty),
    );
    let add_u64_one_store = convert(35, add_u64_one, i128_ty, Some(return_site()));
    let emitted = emit_store(&add_u64_one_store, &types)
        .expect("u64->i128 + 1 stored into i128 must not fail native re-proof");
    assert!(
        emitted.contains("faber::exact::add_wide("),
        "expected wide checked add fallback beyond ruling-17a cap, got: {emitted}"
    );

    // Trapping ranged `i128` cell hits the same `write_proven_fitting_store` path.
    let ranged_i128 = types.ranged_int(
        IntPolicy::Trapping,
        NumericWidth::SignedBits(128),
        i128::from(i64::MIN) + 1,
        i128::from(i64::MAX) + 1,
    );
    let ranged_store = convert(40, add_i64_one, ranged_i128, Some(return_site()));
    let emitted =
        emit_store(&ranged_store, &types).expect("ranged i128 store must not fail native re-proof");
    assert!(
        emitted.contains("faber::exact::add("),
        "expected exact add fallback for ranged i128 store, got: {emitted}"
    );

    // Positive control: `(to_v: i64 ↦ i128) + (0 ↦ i128)` has envelope
    // `[i64::MIN, i64::MAX]`, which fits `i64` and still takes the native tree.
    let add_i64_zero = expr(
        50,
        HirExpressionKind::Binary(
            HirBinOp::Add,
            Box::new(convert(51, path(52, 1, i64_ty), i128_ty, None)),
            Box::new(convert(53, int_lit(54, 0, i64_ty), i128_ty, None)),
        ),
        Some(i128_ty),
    );
    let add_i64_zero_store = convert(55, add_i64_zero, i128_ty, Some(return_site()));
    let emitted =
        emit_store(&add_i64_zero_store, &types).expect("i64->i128 + 0 should still emit natively");
    assert!(
        !emitted.contains("faber::exact::"),
        "expected native tree for i64-carried envelope, got: {emitted}"
    );
}
