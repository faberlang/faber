//! Emit tests for the d64 method surface on the Go tier: `sign` and `abs`
//! keep their receiver exact and store only the result (D11.7; mirrors the
//! TypeScript gate in radix-hir-ts). Regression cover for the tiny half
//! product: `0.00000001 * 0.5` is `0.000000005`, half-way at scale 8, so a
//! store before the method rounds it to `0` and loses the sign.

use super::decimal::{try_generate_decimal_method, write_dec, write_stored};
use super::*;
use radix_hir::{
    HirBinOp, HirBlock, HirId, HirLocal, HirModule, HirStatement, HirStatementKind, HirUnOp,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{NumericWidth, TypeId};

fn span() -> Span {
    Span::new(0, 1)
}

/// A codegen whose entry block declares one local per `(def, name, type)`.
fn codegen<'a>(
    types: &'a TypeTable,
    interner: &'a mut Interner,
    bindings: &[(u32, &str, TypeId)],
) -> GoCodegen<'a> {
    let locals = bindings
        .iter()
        .map(|(def, name, ty)| HirStatement {
            id: HirId(*def),
            kind: HirStatementKind::Local(HirLocal {
                def_id: radix_hir::DefId(*def),
                name: interner.intern(name),
                ty: Some(*ty),
                init: None,
                mutable: false,
                is_await: false,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span: span(),
        })
        .collect();
    let hir = Box::leak(Box::new(HirModule {
        items: Vec::new(),
        entry: Some(HirBlock::simple(locals, None, span())),
        entry_annotations: Vec::new(),
        entry_args_name: None,
        entry_is_async: false,
    }));
    GoCodegen::new(hir, types, interner)
}

fn d64(types: &mut TypeTable) -> TypeId {
    types.sized_numeric(Primitive::Int, NumericWidth::D64)
}

fn path(def: u32, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(def),
        kind: HirExpressionKind::Path(radix_hir::DefId(def)),
        ty: Some(ty),
        span: span(),
    }
}

fn binary(op: HirBinOp, lhs: HirExpression, rhs: HirExpression, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(91),
        kind: HirExpressionKind::Binary(op, Box::new(lhs), Box::new(rhs)),
        ty: Some(ty),
        span: span(),
    }
}

fn neg(operand: HirExpression, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(92),
        kind: HirExpressionKind::Unary(HirUnOp::Neg, Box::new(operand)),
        ty: Some(ty),
        span: span(),
    }
}

fn method_call(name: Symbol, receiver: HirExpression, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(93),
        kind: HirExpressionKind::MethodCall(Box::new(receiver), name, Vec::new(), Vec::new(), None),
        ty: Some(ty),
        span: span(),
    }
}

/// The tiny half product `tiny * half` over two d64 locals.
fn tiny_times_half(ty: TypeId) -> HirExpression {
    binary(HirBinOp::Mul, path(2, ty), path(3, ty), ty)
}

#[test]
fn sign_stored_result_keeps_receiver_exact() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let ty = d64(&mut types);
    let cg = codegen(&types, &mut interner, &[(2, "tiny", ty), (3, "half", ty)]);
    let receiver = tiny_times_half(ty);
    let mut writer = CodeWriter::new();
    try_generate_decimal_method(&cg, &receiver, "sign", &[], &mut writer)
        .expect("a decimal sign method emits on the Go tier");
    let emitted = writer.finish();
    assert!(
        emitted.contains("v := rt.DecMul("),
        "the receiver stays exact before the sign: {emitted}"
    );
    assert!(
        !emitted.contains("DecStore(rt.DecMul"),
        "the store must not round the receiver before the sign: {emitted}"
    );
    assert!(
        emitted.contains("if rt.DecCmp(v, rt.DecOf(0)) > 0 { return 100000000 }"),
        "the exact carrier picks the decimal sign: {emitted}"
    );
}

#[test]
fn abs_stored_result_keeps_receiver_exact() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let ty = d64(&mut types);
    let cg = codegen(&types, &mut interner, &[(2, "tiny", ty), (3, "half", ty)]);
    let receiver = neg(tiny_times_half(ty), ty);
    let mut writer = CodeWriter::new();
    try_generate_decimal_method(&cg, &receiver, "abs", &[], &mut writer)
        .expect("a decimal abs method emits on the Go tier");
    let emitted = writer.finish();
    assert!(
        emitted.contains("v := rt.DecNeg(rt.DecMul("),
        "the receiver stays exact before the abs: {emitted}"
    );
    assert!(
        !emitted.contains("DecStore(rt.DecNeg(rt.DecMul"),
        "the store must not round the receiver before the abs: {emitted}"
    );
    assert!(
        emitted.contains("return rt.DecStore(rt.DecNeg(v), \"expression result\", \"\")"),
        "only the result is stored: {emitted}"
    );
}

#[test]
fn sign_as_operand_is_exact_before_the_outer_store() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let sign = interner.intern("sign");
    let ty = d64(&mut types);
    let cg = codegen(&types, &mut interner, &[(2, "tiny", ty), (3, "half", ty)]);
    let call = method_call(sign, tiny_times_half(ty), ty);
    let mut writer = CodeWriter::new();
    write_stored(&cg, &call, "expression result", "", &mut writer)
        .expect("an unstored sign computation stores only its result");
    let emitted = writer.finish();
    assert!(
        emitted.starts_with("rt.DecStore(func() rt.DecCarrier { v := rt.DecMul("),
        "one store over the exact sign, not a store on the receiver: {emitted}"
    );
    assert!(
        emitted.contains("return rt.DecOf(100000000)"),
        "the exact sign lands in the carrier domain: {emitted}"
    );
}

#[test]
fn abs_as_exact_operand_negates_at_the_carrier() {
    let mut interner = Interner::new();
    let mut types = TypeTable::new();
    let abs = interner.intern("abs");
    let ty = d64(&mut types);
    let cg = codegen(&types, &mut interner, &[(2, "tiny", ty), (3, "half", ty)]);
    let call = method_call(abs, neg(tiny_times_half(ty), ty), ty);
    let mut writer = CodeWriter::new();
    write_dec(&cg, &call, &mut writer).expect("an exact abs operand emits in the carrier domain");
    let emitted = writer.finish();
    assert!(
        emitted.starts_with("func() rt.DecCarrier { v := rt.DecNeg(rt.DecMul("),
        "the exact abs runs over the exact receiver: {emitted}"
    );
    assert!(
        emitted.contains("if rt.DecCmp(v, rt.DecOf(0)) < 0 { return rt.DecNeg(v) }"),
        "the negation happens at the carrier, after the exact receiver: {emitted}"
    );
    assert!(
        !emitted.contains("DecStore"),
        "the exact operand path never stores: {emitted}"
    );
}
