//! Pins the Go integer carrier of `x.maximus(lo)` / `x.minimus(lo)` on the
//! sized-number path: the helper computes at one carrier, the call's joined
//! result width, so the transitional `Int == Signed == i64` equality (a plain
//! `int` receiver or operand beside a worded result) cannot mix `int` and
//! `int64` inside the compare-and-select.

use super::*;
use radix_hir::{DefId, HirBlock, HirId, HirLocal, HirModule, HirStatement, HirStatementKind};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{Primitive, TypeId, TypeTable};

fn span() -> Span {
    Span::new(0, 1)
}

/// Two plain-`int` bindings (`x`, `lo`) whose Go storage is the plain `int`
/// carrier, like parameters of a Faber `int` function.
fn codegen_with_plain_int_bindings<'a>(
    types: &'a TypeTable,
    interner: &'a mut Interner,
) -> (GoCodegen<'a>, DefId, DefId) {
    let int_ty = types.primitive(Primitive::Int);
    let name_x = interner.intern("x");
    let name_lo = interner.intern("lo");
    let def_x = DefId(1);
    let def_lo = DefId(2);
    let local = |def_id, name, ty| HirStatement {
        id: HirId(1),
        kind: HirStatementKind::Local(HirLocal {
            def_id,
            name,
            ty: Some(ty),
            init: None,
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: span(),
    };
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(
            vec![local(def_x, name_x, int_ty), local(def_lo, name_lo, int_ty)],
            None,
            span(),
        )),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    (GoCodegen::new(hir, types, interner), def_x, def_lo)
}

fn path_expr(def_id: DefId, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(9),
        kind: HirExpressionKind::Path(def_id),
        ty: Some(ty),
        span: span(),
    }
}

fn emit_extremum(
    codegen: &GoCodegen<'_>,
    method: Symbol,
    receiver: &HirExpression,
    operand: &HirExpression,
    result_ty: TypeId,
) -> String {
    let call = MethodCall {
        method,
        type_args: &[],
        args: &[HirCallArg {
            name: None,
            spread: false,
            marker: None,
            expr: operand.clone(),
            span: span(),
        }],
        result_ty: Some(result_ty),
    };
    let mut writer = CodeWriter::new();
    let handled = try_generate_translated_method_call(codegen, receiver, &call, &mut writer)
        .expect("sized extremum emits");
    assert!(handled, "sized extremum emits the helper");
    writer.finish()
}

#[test]
fn worded_result_keeps_plain_int_receiver_on_one_carrier() {
    let mut interner = Interner::new();
    let minimum = interner.intern("minimus");
    let mut types = TypeTable::new();
    let int_i64 = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I64);
    let (codegen, def_x, def_lo) = codegen_with_plain_int_bindings(&types, &mut interner);

    // A plain-`int` receiver whose join-typed use site is `int<i64>`: the
    // transitional equality makes the types equal, but the Go carriers differ.
    let receiver = path_expr(def_x, int_i64);
    let operand = path_expr(def_lo, types.primitive(Primitive::Int));
    let code = emit_extremum(&codegen, minimum, &receiver, &operand, int_i64);

    assert!(code.contains("func() int64 {"), "code was `{code}`");
    assert!(
        code.contains("left := int64("),
        "the receiver widens to the result carrier; code was `{code}`"
    );
    assert!(
        code.contains("right := int64("),
        "the operand widens to the result carrier; code was `{code}`"
    );
    assert!(
        !code.contains("left := x"),
        "no bare plain-int left beside a worded right; code was `{code}`"
    );
}

#[test]
fn worded_result_coerces_to_a_plain_int_target() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let int_i64 = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I64);
    let int_ty = types.primitive(Primitive::Int);
    let (codegen, def_x, _) = codegen_with_plain_int_bindings(&types, &mut interner);

    // The return/assignment seam: an integer join (`int<i64>`) flowing into a
    // plain `int` slot coerces instead of assuming one Go carrier.
    let expr = path_expr(def_x, int_i64);
    let mut writer = CodeWriter::new();
    generate_expr_for_go_type(&codegen, &expr, int_ty, &mut writer).expect("numeric coerces");
    let code = writer.finish();
    assert!(code.contains("int("), "code was `{code}`");
    assert!(!code.starts_with("x"), "code was `{code}`");
}

#[test]
fn plain_int_receiver_coerces_worded_argument_to_its_carrier() {
    let mut interner = Interner::new();
    let maximum = interner.intern("maximus");
    let mut types = TypeTable::new();
    let int_i64 = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I64);
    let int_ty = types.primitive(Primitive::Int);
    let (codegen, def_x, def_lo) = codegen_with_plain_int_bindings(&types, &mut interner);

    // The plain-`int` receiver path (the join made the receiver read plain)
    // must not put a worded argument beside it unconverted.
    let receiver = path_expr(def_x, int_ty);
    let operand = path_expr(def_lo, int_i64);
    let code = emit_extremum(&codegen, maximum, &receiver, &operand, int_i64);

    assert!(code.contains("func() int {"), "code was `{code}`");
    assert!(
        code.contains("right := int("),
        "the worded argument narrows to the receiver carrier; code was `{code}`"
    );
    assert!(
        !code.contains("int64"),
        "one carrier across the helper; code was `{code}`"
    );
}

#[test]
fn equal_carriers_stay_unwrapped() {
    let mut interner = Interner::new();
    let maximum = interner.intern("maximus");
    let mut types = TypeTable::new();
    let int_i64 = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I64);
    let (codegen, def_x, def_lo) = codegen_with_plain_int_bindings(&types, &mut interner);

    // Receiver and result at the same worded carrier need no conversion.
    let receiver = path_expr(def_x, int_i64);
    let operand = path_expr(def_lo, int_i64);
    let code = emit_extremum(&codegen, maximum, &receiver, &operand, int_i64);

    assert!(code.contains("func() int64 {"), "code was `{code}`");
    assert!(
        !code.contains("int64(int64("),
        "no redundant nesting; code was `{code}`"
    );
}

#[test]
fn sized_receiver_plain_result_uses_plain_carrier() {
    let mut interner = Interner::new();
    let maximum = interner.intern("maximus");
    let minimum = interner.intern("minimus");
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32);
    let i64_ty = types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I64);
    let int_ty = types.primitive(Primitive::Int);
    let (codegen, def_x, def_lo) = codegen_with_plain_int_bindings(&types, &mut interner);
    for (method, receiver_ty) in [(maximum, i32_ty), (minimum, i64_ty)] {
        let receiver = path_expr(def_x, receiver_ty);
        let operand = path_expr(def_lo, int_ty);
        let code = emit_extremum(&codegen, method, &receiver, &operand, int_ty);
        assert!(code.contains("func() int {"), "code was `{code}`");
        assert!(code.contains("left := int("), "code was `{code}`");
    }
}
