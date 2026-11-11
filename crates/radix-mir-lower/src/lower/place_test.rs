use super::*;

#[test]
fn only_checker_recorded_access_ids_lower_to_proven_indexes() {
    let mut types = TypeTable::new();
    let int_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::I32);
    let index_def = DefId(17);
    let mut builder = FunctionBuilder::new(&types);
    let index_local = builder.add_test_binding(index_def, MirType::semantic(int_ty), false);
    let index = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(index_def),
        ty: Some(int_ty),
        span: Span::default(),
    };
    Arc::make_mut(&mut builder.context.proven_indexes).insert(HirId(2));

    let base = MirPlace::local(MirLocalId(0));
    let proven = builder
        .lower_index_projection(&base, None, &index, HirId(2))
        .expect("proven index lowers");
    let checked = builder
        .lower_index_projection(&base, None, &index, HirId(3))
        .expect("ordinary index lowers");
    let operand = MirOperand::Place(MirPlace::local(index_local));
    assert_eq!(proven, MirProjection::ProvenIndex(operand.clone()));
    assert_eq!(checked, MirProjection::Index(operand));
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
}

#[test]
fn host_kernel_tensor_view_index_list_lowers_to_its_scalar_coordinate() {
    let mut types = TypeTable::new();
    let i32_ty = types.sized_numeric(Primitive::Numerus, NumericWidth::I32);
    let f32_ty = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let vector_width = types.intern_index(IndexExpr::Literal(4));
    let vector_ty = types.intern(Type::Vector(f32_ty, vector_width));
    let tensor_shape = types.intern_index(IndexExpr::Literal(5));
    let tensor_ty = types.tensor_with_shape(vector_ty, tensor_shape);
    let list_capacity = types.intern_index(IndexExpr::Literal(1));
    let coordinate_list_ty = types.bounded_array(i32_ty, list_capacity);

    let coordinate_def = DefId(17);
    let mut builder = FunctionBuilder::new(&types);
    builder.context.kernel_lowering = KernelLowering::Host;
    let coordinate_local = builder.add_test_binding(coordinate_def, MirType::semantic(i32_ty), false);
    let coordinate = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(coordinate_def),
        ty: Some(i32_ty),
        span: Span::default(),
    };
    let index_list = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Array(vec![HirArrayElement::Expr(coordinate)]),
        ty: Some(coordinate_list_ty),
        span: Span::default(),
    };

    let projection = builder
        .lower_index_projection(&MirPlace::local(MirLocalId(0)), Some(tensor_ty), &index_list, HirId(3))
        .expect("tensor coordinate list lowers");
    assert_eq!(
        projection,
        MirProjection::Index(MirOperand::Place(MirPlace::local(coordinate_local))),
        "host-kernel tensor view indexes must carry the scalar i32 coordinate, not the coordinate list"
    );
    assert!(builder.errors.is_empty(), "unexpected lowering errors: {:?}", builder.errors);
}

#[test]
fn literal_range_enumeration_stops_on_overflow_and_keeps_inclusive_endpoint() {
    assert_eq!(enumerate_literal_range(1, 4, i128::MAX, false), Some(vec![1]));
    assert_eq!(enumerate_literal_range(i128::MAX, i128::MAX, 1, true), Some(vec![i128::MAX]));
    assert_eq!(enumerate_literal_range(0, 4, 0, false), None);
}
