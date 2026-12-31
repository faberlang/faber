use super::*;

// -----------------------------------------------------------------------
// `⇇` copy-into: TensorCopyInto(dest, src) -> vacuum
// -----------------------------------------------------------------------

/// One function with a destination local (0) and a source local (1) and a
/// single `TensorCopyInto(dest, src)` call returning `return_ty`.
fn copy_into_program(
    dest_ty: MirType,
    src_ty: MirType,
    dest: MirOperand,
    return_ty: MirType,
    function_return: MirType,
) -> MirProgram {
    let local = |id: u32, ty: MirType| MirLocal {
        id: MirLocalId(id),
        ty,
        name: None,
        mutable: true,
        span: Span::default(),
    };
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![local(0, dest_ty), local(1, src_ty)],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorCopyInto),
                            args: vec![dest, MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                            return_ty,
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: function_return,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

fn dest_place() -> MirOperand {
    MirOperand::Place(MirPlace::local(MirLocalId(0)))
}

#[test]
fn copy_into_accepts_a_tensor_place_and_an_equal_shape_tensor() {
    let mut types = TypeTable::new();
    let dest = tensor_mty(&mut types, &[2, 3]);
    let src = tensor_mty(&mut types, &[2, 3]);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let errors = validate(
        &copy_into_program(dest, src, dest_place(), vacuum, vacuum),
        &types,
    );
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

#[test]
fn copy_into_rejects_a_shape_mismatch() {
    let mut types = TypeTable::new();
    let dest = tensor_mty(&mut types, &[2, 3]);
    let src = tensor_mty(&mut types, &[3, 2]);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let errors = validate(
        &copy_into_program(dest, src, dest_place(), vacuum, vacuum),
        &types,
    );
    assert!(
        errors.iter().any(|e| e.contains("copy-into shapes differ")),
        "expected a shape error, got: {errors:?}"
    );
}

#[test]
fn copy_into_rejects_an_element_type_mismatch() {
    let mut types = TypeTable::new();
    let dest = tensor_mty(&mut types, &[2, 3]);
    let src = MirType::semantic(tensor_type(&mut types, Primitive::Int, &[2, 3]));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let errors = validate(
        &copy_into_program(dest, src, dest_place(), vacuum, vacuum),
        &types,
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("copy-into element types differ")),
        "expected an element-type error, got: {errors:?}"
    );
}

#[test]
fn copy_into_rejects_a_non_tensor_destination_or_source() {
    let mut types = TypeTable::new();
    let tensor = tensor_mty(&mut types, &[2, 3]);
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let errors = validate(
        &copy_into_program(number, tensor, dest_place(), vacuum, vacuum),
        &types,
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("copy-into destination is not tensor")),
        "expected a destination error, got: {errors:?}"
    );
    let errors = validate(
        &copy_into_program(tensor, number, dest_place(), vacuum, vacuum),
        &types,
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("copy-into source is not tensor")),
        "expected a source error, got: {errors:?}"
    );
}

#[test]
fn copy_into_rejects_a_destination_that_is_not_a_place() {
    let mut types = TypeTable::new();
    let tensor = tensor_mty(&mut types, &[2, 3]);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let program = copy_into_program(
        tensor,
        tensor,
        MirOperand::Constant(MirConstant::Int(0)),
        vacuum,
        vacuum,
    );
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("copy-into destination is not a place")),
        "expected a place error, got: {errors:?}"
    );
}

#[test]
fn copy_into_rejects_a_non_vacuum_result() {
    let mut types = TypeTable::new();
    let tensor = tensor_mty(&mut types, &[2, 3]);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let errors = validate(
        &copy_into_program(tensor, tensor, dest_place(), tensor, vacuum),
        &types,
    );
    assert!(
        errors
            .iter()
            .any(|e| e.contains("copy-into result is not vacuum")),
        "expected a result error, got: {errors:?}"
    );
}

// -----------------------------------------------------------------------
// Device tensor view: one integer index into row-major storage of any rank
// -----------------------------------------------------------------------

/// One function reading `tensor[index]` where `index` is an integer local.
fn device_view_linear_read_program(types: &mut TypeTable, dims: &[u64]) -> MirProgram {
    let tensor_ty = MirType::semantic(tensor_type(types, Primitive::Float, dims));
    let element_ty = MirType::semantic(types.primitive(Primitive::Float));
    device_view_linear_read_program_typed(types, tensor_ty, element_ty)
}

/// Same program with an explicit tensor type and the read's result type.
fn device_view_linear_read_program_typed(
    types: &mut TypeTable,
    tensor_ty: MirType,
    element_ty: MirType,
) -> MirProgram {
    let index_ty = MirType::semantic(types.primitive(Primitive::Int));
    let local = |id: u32, ty: MirType| MirLocal {
        id: MirLocalId(id),
        ty,
        name: None,
        mutable: false,
        span: Span::default(),
    };
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                local(0, tensor_ty),
                local(1, index_ty),
                local(2, element_ty),
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(2)),
                            projections: vec![],
                        },
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![MirProjection::Index(MirOperand::Place(
                                    MirPlace {
                                        base: MirPlaceBase::Local(MirLocalId(1)),
                                        projections: vec![],
                                    },
                                ))],
                            })),
                            ty: element_ty,
                            span: Span::default(),
                        },
                    },
                    span: Span::default(),
                }],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: MirType::semantic(types.primitive(Primitive::Void)),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

#[test]
fn device_view_linear_index_validates_for_rank2_and_rank3_storage() {
    for dims in [&[4u64, 6][..], &[2, 3, 5][..]] {
        let mut types = TypeTable::new();
        let program = device_view_linear_read_program(&mut types, dims);
        let errors = validate(&program, &types);
        assert!(
            errors.is_empty(),
            "rank {} linear device index must validate: {errors:?}",
            dims.len()
        );
    }
}

/// `tensor<element, [4, 6]>` and its element type id.
fn tensor_of_element(types: &mut TypeTable, element: TypeId) -> MirType {
    let d0 = types.intern_index(IndexExpr::Literal(4));
    let d1 = types.intern_index(IndexExpr::Literal(6));
    let shape = types.intern_index(IndexExpr::Tuple(vec![d0, d1]));
    MirType::semantic(types.tensor_with_shape(element, shape))
}

#[test]
fn device_view_linear_index_accepts_i32_and_rejects_non_integer_types() {
    let mut types = TypeTable::new();
    let tensor = MirType::semantic(tensor_type(&mut types, Primitive::Float, &[4]));
    let scalar = MirType::semantic(types.primitive(Primitive::Float));
    let i32_ty = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I32));
    let mut program = device_view_linear_read_program_typed(&mut types, tensor, scalar);
    program.functions[0].locals[1].ty = i32_ty;
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "i32 tensor-view index must validate: {errors:?}"
    );

    let mut program = device_view_linear_read_program_typed(&mut types, tensor, scalar);
    program.functions[0].locals[1].ty = MirType::semantic(types.primitive(Primitive::Bool));
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|error| error.contains("device view index is not integer")),
        "non-integer tensor-view index must remain rejected: {errors:?}"
    );
}

#[test]
fn device_view_index_on_vector_element_view_yields_the_vector_layout() {
    let mut types = TypeTable::new();
    let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let width = types.intern_index(IndexExpr::Literal(4));
    let vector = types.intern(Type::Vector(f32_ty, width));
    let tensor_ty = tensor_of_element(&mut types, vector);
    let program =
        device_view_linear_read_program_typed(&mut types, tensor_ty, MirType::semantic(vector));
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "vector-element view index must validate: {errors:?}"
    );
}

#[test]
fn device_view_index_on_opaque_tensor_runtime_is_still_rejected() {
    let mut types = TypeTable::new();
    let f64_ty = types.sized_numeric(Primitive::Float, NumericWidth::F64);
    let tuple = types.intern(Type::Tuple(vec![f64_ty]));
    let tensor_ty = tensor_of_element(&mut types, tuple);
    let program =
        device_view_linear_read_program_typed(&mut types, tensor_ty, MirType::semantic(tuple));
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("tensor runtime aggregate has no device-view projection contract")),
        "expected the opaque-tensor rejection, got: {errors:?}"
    );
}

// -----------------------------------------------------------------------
// TensorExtent
// -----------------------------------------------------------------------

/// One-function program: `local1 = TensorExtent { local0, axis }` where
/// local 0 has `operand_ty` and local 1 has `result_ty`.
fn tensor_extent_program(
    types: &TypeTable,
    operand_ty: MirType,
    axis: u32,
    result_ty: MirType,
) -> MirProgram {
    let mut program = unary_op_program(types, MirUnOp::Neg, operand_ty, result_ty);
    let MirStatementKind::Assign { value, .. } =
        &mut program.functions[0].blocks[0].statements[0].kind
    else {
        unreachable!("fixture statement is an assign");
    };
    value.kind = MirValueKind::TensorExtent {
        tensor: MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![],
        }),
        axis,
    };
    program
}

#[test]
fn tensor_extent_valid_axis_passes() {
    let mut types = TypeTable::new();
    let tensor = MirType::semantic(tensor_type(&mut types, Primitive::Float, &[4, 6]));
    let number = MirType::semantic(types.primitive(Primitive::Int));
    for axis in 0..2 {
        let errors = validate(&tensor_extent_program(&types, tensor, axis, number), &types);
        assert!(errors.is_empty(), "axis {axis}: {errors:?}");
    }
}

#[test]
fn tensor_extent_runtime_shaped_tensor_passes() {
    let mut types = TypeTable::new();
    let element = types.primitive(Primitive::Float);
    let runtime = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarExpression {
        expression: 3,
    }));
    let tensor = MirType::semantic(types.tensor_with_shape(element, runtime));
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let errors = validate(&tensor_extent_program(&types, tensor, 0, number), &types);
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn tensor_extent_axis_at_or_past_rank_is_rejected() {
    let mut types = TypeTable::new();
    let tensor = MirType::semantic(tensor_type(&mut types, Primitive::Float, &[4, 6]));
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let errors = validate(&tensor_extent_program(&types, tensor, 2, number), &types);
    assert!(
        errors.iter().any(|e| e.contains("out of range for rank 2")),
        "expected an axis range error, got: {errors:?}"
    );
}

#[test]
fn tensor_extent_non_tensor_operand_is_rejected() {
    let types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let errors = validate(&tensor_extent_program(&types, number, 0, number), &types);
    assert!(
        errors.iter().any(|e| e.contains("operand is not a tensor")),
        "expected a non-tensor operand error, got: {errors:?}"
    );
}

#[test]
fn tensor_extent_non_number_result_is_rejected() {
    let mut types = TypeTable::new();
    let tensor = MirType::semantic(tensor_type(&mut types, Primitive::Float, &[4]));
    let float = MirType::semantic(types.primitive(Primitive::Float));
    let errors = validate(&tensor_extent_program(&types, tensor, 0, float), &types);
    assert!(
        errors.iter().any(|e| e.contains("result is not numerus")),
        "expected a result type error, got: {errors:?}"
    );
}

#[test]
fn list_read_index_accepts_wide_integers_but_not_decimals() {
    let mut types = TypeTable::new();
    let element_id = types.primitive(Primitive::Float);
    let list = MirType::semantic(types.array(element_id));
    let element = MirType::semantic(element_id);
    let mut program = device_view_linear_read_program_typed(&mut types, list, element);
    for width in [
        NumericWidth::SignedBits(128),
        NumericWidth::UnsignedBits(256),
    ] {
        program.functions[0].locals[1].ty =
            MirType::semantic(types.sized_numeric(Primitive::Int, width));
        assert!(
            validate(&program, &types).is_empty(),
            "wide index {width:?}"
        );
    }
    for ty in [
        types.primitive(Primitive::Signed),
        types.sized_numeric(Primitive::Int, NumericWidth::U64),
    ] {
        program.functions[0].locals[1].ty = MirType::semantic(ty);
        assert!(
            validate(&program, &types).is_empty(),
            "previously accepted index {ty:?}"
        );
    }
    // The read rule must not widen assignment destinations.
    program.functions[0].locals[1].ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::SignedBits(128)));
    let mut write = program.clone();
    let MirStatementKind::Assign { place, value } =
        &mut write.functions[0].blocks[0].statements[0].kind
    else {
        panic!("index fixture assignment");
    };
    let MirValueKind::Operand(MirOperand::Place(read)) = &mut value.kind else {
        panic!("index fixture read");
    };
    std::mem::swap(place, read);
    let errors = validate_structured(&write, &types);
    assert!(
        errors
            .iter()
            .any(|error| error.issue == "mir_validation_array_index_is_not_numerus"),
        "{errors:?}"
    );
    for ty in [
        types.sized_numeric(Primitive::Int, NumericWidth::D64),
        types.primitive(Primitive::Bool),
    ] {
        program.functions[0].locals[1].ty = MirType::semantic(ty);
        let errors = validate_structured(&program, &types);
        assert!(
            errors
                .iter()
                .any(|error| error.issue == "mir_validation_array_index_is_not_numerus"),
            "{errors:?}"
        );
    }
}
