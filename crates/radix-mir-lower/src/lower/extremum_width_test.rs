//! Mixed-width scalar extrema lift each operand to the call's result width.

use super::*;

#[test]
fn a_narrower_extremum_operand_lifts_to_the_call_width() {
    let mut types = TypeTable::new();
    let u8_ty = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let u16_ty = types.sized_numeric(Primitive::Int, NumericWidth::U16);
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
    let u16_ty = types.sized_numeric(Primitive::Int, NumericWidth::U16);
    let mut builder = FunctionBuilder::new(&types);
    let argument = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(7)),
        ty: Some(u16_ty),
        span: Span::default(),
    };
    let operand = MirOperand::Temp(MirTempId(7));

    let lifted = builder.lift_extremum_operand_to_call_width(operand.clone(), &argument, MirType::semantic(u16_ty));

    assert_eq!(lifted, operand);
    assert!(builder.temps.is_empty(), "no conversion is needed at one width");
}

#[test]
fn an_integer_literal_at_the_call_width_materializes_its_mir_carrier() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let mut builder = FunctionBuilder::new(&types);
    let block = builder.fresh_block(Span::default());
    builder.switch_to(block);
    let argument = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(8)),
        ty: Some(i32_ty),
        span: Span::default(),
    };
    let lifted = builder.lift_extremum_operand_to_call_width(
        MirOperand::Constant(MirConstant::Int(8)),
        &argument,
        MirType::semantic(i32_ty),
    );
    let MirOperand::Temp(temp) = lifted else {
        panic!("literal must materialize its contextual width, got {lifted:?}");
    };
    assert_eq!(
        builder
            .temps
            .iter()
            .find(|decl| decl.id == temp)
            .unwrap()
            .ty,
        MirType::semantic(i32_ty)
    );
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
}

#[test]
fn a_u16_literal_keeps_its_value_and_is_converted_to_u16() {
    let mut types = TypeTable::new();
    let u16_ty = types.sized_numeric(Primitive::Int, NumericWidth::U16);
    let int_ty = types.primitive(Primitive::Int);
    let mut builder = FunctionBuilder::new(&types);
    let block = builder.fresh_block(Span::default());
    builder.switch_to(block);
    let argument = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(500)),
        ty: Some(u16_ty),
        span: Span::default(),
    };
    let lifted = builder.lift_extremum_operand_to_call_width(
        MirOperand::Constant(MirConstant::Int(500)),
        &argument,
        MirType::semantic(u16_ty),
    );
    let MirOperand::Temp(temp) = lifted else {
        panic!("u16 literal must materialize its contextual width, got {lifted:?}");
    };
    assert_eq!(
        builder
            .temps
            .iter()
            .find(|decl| decl.id == temp)
            .unwrap()
            .ty,
        MirType::semantic(u16_ty)
    );
    let call = builder.blocks[block.0 as usize]
        .statements
        .iter()
        .find_map(|stmt| {
            if let MirStatementKind::RuntimeCall { call, .. } = &stmt.kind {
                Some(call)
            } else {
                None
            }
        })
        .expect("literal conversion");
    let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
        panic!("expected conversion")
    };
    assert_eq!(conversion.source_ty, MirType::semantic(int_ty));
    assert_eq!(conversion.target_ty, MirType::semantic(u16_ty));
    assert_eq!(call.args, vec![MirOperand::Constant(MirConstant::Int(500))]);
}

#[test]
fn an_invalid_literal_width_conversion_passes_through() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let u16_ty = types.sized_numeric(Primitive::Int, NumericWidth::U16);
    let mut builder = FunctionBuilder::new(&types);
    let argument = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Literal(HirLiteral::Int(65_536)),
        ty: Some(i32_ty),
        span: Span::default(),
    };
    let operand = MirOperand::Constant(MirConstant::Int(65_536));
    let lifted = builder.lift_extremum_operand_to_call_width(operand.clone(), &argument, MirType::semantic(u16_ty));
    assert_eq!(lifted, operand);
    assert!(builder.temps.is_empty());
}
