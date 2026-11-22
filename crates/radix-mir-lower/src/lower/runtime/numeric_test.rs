//! Integer `potentia` carrier selection for a signed base with an unsigned result.
//!
//! An even power's range-typed result is unsigned (`numerus.potentia(4)` is
//! `u64`), but the receiver's values can still be negative. The lowered loop
//! must square the signed base into that unsigned carrier before it stores a
//! base value, or the store traps on the negative base. These pins assert the
//! emitted initialization, not execution.

use super::*;
use radix_hir::HirId;

fn int_literal(magnitude: u64, ty: TypeId, id: HirId) -> HirExpression {
    HirExpression {
        id,
        kind: HirExpressionKind::Literal(HirLiteral::Int(magnitude)),
        ty: Some(ty),
        span: Span::default(),
    }
}

/// Lower `(-2).potentia(<exponent>)` with the receiver and result types the
/// analyzer assigns, returning the builder, its entry block, and the base and
/// exponent locals.
fn lower_power(
    types: &TypeTable,
    receiver_ty: TypeId,
    result_ty: TypeId,
    exponent: u64,
) -> (FunctionBuilder<'_>, usize, MirLocalId, MirLocalId) {
    let mut builder = FunctionBuilder::new(types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let locals_before = builder.locals.len();
    let receiver = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Unary(HirUnOp::Neg, Box::new(int_literal(2, receiver_ty, HirId(2)))),
        ty: Some(receiver_ty),
        span: Span::default(),
    };
    let argument = HirCallArg {
        name: None,
        spread: false,
        marker: None,
        expr: int_literal(exponent, types.primitive(Primitive::Numerus), HirId(3)),
        span: Span::default(),
    };
    let expr = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::MethodCall(
            Box::new(receiver.clone()),
            Symbol(0),
            Vec::new(),
            vec![argument.clone()],
            None,
        ),
        ty: Some(result_ty),
        span: Span::default(),
    };
    builder
        .lower_integer_potentia(&receiver, receiver_ty, &[argument], &expr)
        .expect("integer power lowers");
    let locals = &builder.locals[locals_before..];
    assert_eq!(locals.len(), 3, "accumulator, base, exponent locals");
    let (base_local, exponent_local) = (locals[1].id, locals[2].id);
    let entry_index = usize::try_from(entry.0).expect("block index");
    (builder, entry_index, base_local, exponent_local)
}

fn assigned_value<'a>(builder: &'a FunctionBuilder<'_>, entry: usize, local: MirLocalId) -> &'a MirValue {
    builder.blocks[entry]
        .statements
        .iter()
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Assign { place, value }
                if place.base == MirPlaceBase::Local(local) && place.projections.is_empty() =>
            {
                Some(value)
            }
            _ => None,
        })
        .expect("local is initialized in the entry block")
}

#[test]
fn even_power_squares_a_signed_base_into_the_unsigned_result_carrier() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Numerus);
    let u64_ty = types.intern(Type::SizedNumeric(Primitive::Numerus, NumericWidth::U64));
    let (builder, entry, _base_local, exponent_local) = lower_power(&types, numerus, u64_ty, 4);
    let exponent = assigned_value(&builder, entry, exponent_local);
    assert_eq!(
        exponent.kind,
        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(2))),
        "the peeled square halves the exponent"
    );
    let squared = builder.blocks[entry]
        .statements
        .iter()
        .find_map(|statement| match &statement.kind {
            MirStatementKind::Assign { value, .. }
                if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. }) =>
            {
                Some(value)
            }
            _ => None,
        })
        .expect("the signed base is squared before it is stored");
    assert_eq!(
        squared.ty.semantic_id(),
        u64_ty,
        "the square is stored in the result carrier, never in a signed base slot"
    );
}

#[test]
fn odd_power_keeps_the_signed_base_for_the_loop() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Numerus);
    let i64_ty = types.intern(Type::SizedNumeric(Primitive::Numerus, NumericWidth::I64));
    let (builder, entry, _base_local, exponent_local) = lower_power(&types, numerus, i64_ty, 3);
    let exponent = assigned_value(&builder, entry, exponent_local);
    assert_eq!(
        exponent.kind,
        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(3))),
        "an odd exponent keeps its count"
    );
    assert!(
        !builder.blocks[entry]
            .statements
            .iter()
            .any(|statement| matches!(
                &statement.kind,
                MirStatementKind::Assign { value, .. }
                    if matches!(value.kind, MirValueKind::Binary { op: MirBinOp::Mul, .. })
            )),
        "an odd power needs no peeled square"
    );
}

#[test]
fn zero_power_starts_from_the_identity_without_a_base_store() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Numerus);
    let u8_ty = types.intern(Type::SizedNumeric(Primitive::Numerus, NumericWidth::U8));
    let (builder, entry, base_local, exponent_local) = lower_power(&types, numerus, u8_ty, 0);
    let exponent = assigned_value(&builder, entry, exponent_local);
    assert_eq!(
        exponent.kind,
        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
        "the zero power keeps its zero count"
    );
    let base = assigned_value(&builder, entry, base_local);
    assert_eq!(
        base.kind,
        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
        "the loop starts from one, so no negative base enters the unsigned carrier"
    );
}
