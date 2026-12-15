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
    let numerus = types.primitive(Primitive::Int);
    let i32_ty = types.sized_numeric(Primitive::Int, NumericWidth::I32);
    let coordinate_def = DefId(17);
    let mut builder = FunctionBuilder::new(&types);
    let coordinate_local = builder.add_test_binding(coordinate_def, MirType::semantic(numerus), false);
    let block = builder.fresh_block(Span::default());
    builder.switch_to(block);
    builder.device.lane = Some(LaneRegion {
        id: HirId(9),
        mode: radix_hir::HirFilumMode::Lane,
        lane: MirLocalId(100),
        coordinate_locals: Some((coordinate_local, MirLocalId(coordinate_local.0 + 1))),
        source_local: None,
        source_field: None,
        head_product: false,
        returned_grid_reduction: false,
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

#[test]
fn lane_coordinate_adapter_preserves_ranged_and_witness_ranged_i32_views() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let ranged = types.ranged_int(radix_types::IntPolicy::Trapping, NumericWidth::I32, 0, 959);
    let zero = types.intern_index(radix_types::IndexExpr::Literal(0));
    let sym = types.intern_index(radix_types::IndexExpr::Runtime(
        radix_types::RuntimeExtentId::FunctionParameterAxis { parameter: 0, axis: 0 },
    ));
    let witness = types.witness_ranged_int(radix_types::IntPolicy::Trapping, NumericWidth::I32, zero, sym);

    let coordinate_def = DefId(18);
    let mut builder = FunctionBuilder::new(&types);
    let coordinate_local = builder.add_test_binding(coordinate_def, MirType::semantic(numerus), false);
    let block = builder.fresh_block(Span::default());
    builder.switch_to(block);
    builder.device.lane = Some(LaneRegion {
        id: HirId(10),
        mode: radix_hir::HirFilumMode::Lane,
        lane: MirLocalId(100),
        coordinate_locals: Some((coordinate_local, MirLocalId(coordinate_local.0 + 1))),
        source_local: None,
        source_field: None,
        head_product: false,
        returned_grid_reduction: false,
    });
    let place_operand = MirOperand::Place(MirPlace::local(coordinate_local));

    for expected_ty in [ranged, witness] {
        let source = HirExpression {
            id: HirId(2),
            kind: HirExpressionKind::Path(coordinate_def),
            ty: Some(expected_ty),
            span: Span::default(),
        };
        let adapted = builder.adapt_lane_coordinate_operand(place_operand.clone(), &source);
        let MirOperand::Temp(temp) = adapted else {
            panic!("expected adapted temp for ranged i32 coordinate, got {adapted:?}");
        };
        let decl = builder
            .temps
            .iter()
            .find(|decl| decl.id == temp)
            .expect("adapted coordinate temp");
        assert_eq!(decl.ty, MirType::semantic(expected_ty));
        assert_eq!(
            builder.lowered_conversio_source_ty(&source, &adapted, expected_ty, numerus),
            MirType::semantic(expected_ty),
            "lane-adapted coordinate temp keeps its ranged source type"
        );
    }
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
}

#[test]
fn host_coordinate_conversion_source_ty_unwraps_to_plain_integer_carrier() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let fractus = types.primitive(Primitive::Float);
    let ranged = types.ranged_int(radix_types::IntPolicy::Trapping, NumericWidth::I64, 0, 9);
    let zero = types.intern_index(radix_types::IndexExpr::Literal(0));
    let sym = types.intern_index(radix_types::IndexExpr::Runtime(
        radix_types::RuntimeExtentId::FunctionParameterAxis { parameter: 0, axis: 0 },
    ));
    let witness = types.witness_ranged_int(radix_types::IntPolicy::Trapping, NumericWidth::I64, zero, sym);

    let coordinate_def = DefId(19);
    let mut builder = FunctionBuilder::new(&types);
    let coordinate_local = builder.add_test_binding(coordinate_def, MirType::semantic(numerus), false);
    let place_operand = MirOperand::Place(MirPlace::local(coordinate_local));

    for source_ty in [ranged, witness] {
        let source = HirExpression {
            id: HirId(3),
            kind: HirExpressionKind::Path(coordinate_def),
            ty: Some(source_ty),
            span: Span::default(),
        };
        assert_eq!(
            builder.lowered_conversio_source_ty(&source, &place_operand, source_ty, fractus),
            MirType::semantic(numerus),
            "host coordinate local carries plain numerus, so conversion.source_ty must match"
        );
    }
}
