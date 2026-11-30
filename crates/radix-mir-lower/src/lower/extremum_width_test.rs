//! Mixed-width scalar extrema lift each operand to the call's result width.

use super::*;

#[test]
fn a_narrower_extremum_operand_lifts_to_the_call_width() {
    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::U8);
    let u16_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::U16);
    let mut builder = FunctionBuilder::new(&types);
    let block = builder.fresh_block(Span::default());
    builder.switch_to(block);
    let argument = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(7)),
        ty: Some(u8_ty),
        span: Span::default(),
    };
    let operand = MirOperand::Constant(MirConstant::Int(7));

    let lifted = builder.lift_extremum_operand_to_call_width(operand, &argument, MirType::semantic(u16_ty));

    let MirOperand::Temp(temp) = lifted else {
        panic!("a narrower extremum operand must convert, got {lifted:?}");
    };
    assert_eq!(
        builder
            .temps
            .iter()
            .find(|decl| decl.id == temp)
            .expect("conversion temp")
            .ty,
        MirType::semantic(u16_ty),
        "the lifted operand must carry the call's result width"
    );
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
}

#[test]
fn an_extremum_operand_at_the_call_width_passes_through() {
    let mut types = TypeTable::new();
    let u16_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::U16);
    let mut builder = FunctionBuilder::new(&types);
    let argument = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(7)),
        ty: Some(u16_ty),
        span: Span::default(),
    };
    let operand = MirOperand::Constant(MirConstant::Int(7));

    let lifted = builder.lift_extremum_operand_to_call_width(operand.clone(), &argument, MirType::semantic(u16_ty));

    assert_eq!(lifted, operand);
    assert!(builder.temps.is_empty(), "no conversion is needed at one width");
}
