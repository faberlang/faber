//! Typed lane-coordinate views: the seams that present a coordinate's semantic
//! `i32` carrier over the device form's `Numerus` storage.

use super::*;
use crate::lower::lane_form::LaneRegion;

#[test]
fn lane_coordinate_without_semantic_type_is_not_adapted() {
    let types = TypeTable::new();
    let mut builder = FunctionBuilder::new(&types);
    let operand = MirOperand::Constant(MirConstant::Int(7));
    let source = HirExpression { id: HirId(1), kind: HirExpressionKind::Error, ty: None, span: Span::default() };

    assert_eq!(builder.adapt_lane_coordinate_operand(operand.clone(), &source), operand);
}

/// A call argument naming an admitted lane coordinate presents the coordinate's
/// HIR-typed view, so a callee's specialized `i32` parameter receives a typed
/// operand instead of the `Numerus`-storage place (`nucleum_fragment_type`).
#[test]
fn call_argument_materializes_the_typed_view_of_an_admitted_lane_coordinate() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Numerus);
    let i32_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::I32);
    let coordinate_def = DefId(17);
    let mut builder = FunctionBuilder::new(&types);
    let coordinate_local = builder.add_test_binding(coordinate_def, MirType::semantic(numerus), false);
    let block = builder.fresh_block(Span::default());
    builder.switch_to(block);
    builder.lane_region = Some(LaneRegion {
        id: HirId(9),
        lane: MirLocalId(100),
        coordinate_locals: Some((coordinate_local, MirLocalId(coordinate_local.0 + 1))),
        source_local: None,
    });
    let argument = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(coordinate_def),
        ty: Some(i32_ty),
        span: Span::default(),
    };

    let operand = builder
        .lower_call_arg_value(&argument)
        .expect("a lane-coordinate call argument must lower");

    let MirOperand::Temp(temp) = operand else {
        panic!("the call argument must be the typed coordinate view, not {operand:?}");
    };
    assert_eq!(
        builder
            .temps
            .iter()
            .find(|decl| decl.id == temp)
            .expect("typed view temp")
            .ty,
        MirType::semantic(i32_ty),
        "the coordinate view temp carries the semantic i32 carrier, not the Numerus storage"
    );
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
}
