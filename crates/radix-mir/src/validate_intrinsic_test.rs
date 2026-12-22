use super::*;

// -----------------------------------------------------------------------
// F-028 – gradient arity-only → add minimal type/handle checks
// -----------------------------------------------------------------------

/// Gradient Read with a non-pointer-type handle should be rejected.
#[test]
fn gradient_read_handle_not_opaque_rejected() {
    let types = TypeTable::new();
    let number_mty = MirType::semantic(types.primitive(Primitive::Int));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    // Gradient Read with an integer handle (should be an opaque pointer).
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: number_mty,
                name: None,
                mutable: false,
                span: Span::default(),
            }],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(2)),
                            projections: vec![],
                        }),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Gradient(MirGradientOp::Read),
                            args: vec![MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![],
                            })],
                            return_ty: number_mty,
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
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("gradient handle")),
        "expected gradient handle type error, got: {errors:?}"
    );
}

/// Gradient Create with non-integer rank should be rejected.
#[test]
fn gradient_create_rank_not_number_rejected() {
    let types = TypeTable::new();
    let bivalens_mty = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    ty: bivalens_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: bivalens_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(2),
                    ty: bivalens_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(3),
                    ty: bivalens_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(4),
                    ty: bivalens_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(2)),
                            projections: vec![],
                        }),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Gradient(MirGradientOp::Create),
                            args: vec![
                                MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![],
                                }),
                                MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(1)),
                                    projections: vec![],
                                }),
                                MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(2)),
                                    projections: vec![],
                                }),
                                MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(3)),
                                    projections: vec![],
                                }),
                                MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(4)),
                                    projections: vec![],
                                }),
                            ],
                            return_ty: vacuum,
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
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("gradient") && e.contains("rank")),
        "expected gradient rank type error, got: {errors:?}"
    );
}

// -----------------------------------------------------------------------
// CCI-1: TensorRmsNorm / TensorRope / TensorGather MIR validation
// -----------------------------------------------------------------------

/// A single collection-op program: one tensor-typed receiver local at
/// local 0, then the given call args (the receiver place is prepended).
fn cci_collection_program(
    types: &mut TypeTable,
    op: MirCollectionOp,
    args: Vec<MirOperand>,
    receiver_and_return_ty: MirType,
) -> MirProgram {
    let mut locals = vec![
        MirLocal {
            id: MirLocalId(0),
            ty: receiver_and_return_ty,
            name: None,
            mutable: false,
            span: Span::default(),
        },
        // Destination local for the non-vacuum collection result.
        MirLocal {
            id: MirLocalId(2),
            ty: receiver_and_return_ty,
            name: None,
            mutable: false,
            span: Span::default(),
        },
    ];
    if matches!(
        op,
        MirCollectionOp::TensorRope | MirCollectionOp::TensorRopeHalf
    ) {
        locals.insert(
            1,
            MirLocal {
                id: MirLocalId(1),
                ty: receiver_and_return_ty,
                name: None,
                mutable: false,
                span: Span::default(),
            },
        );
    }
    let mut call_args = args;
    call_args.insert(
        0,
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![],
        }),
    );
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals,
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(2)),
                            projections: vec![],
                        }),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(op),
                            args: call_args,
                            return_ty: receiver_and_return_ty,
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
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

fn array_mty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.array(types.primitive(Primitive::Int)))
}

/// A single unary scalar collection-op program: one scalar receiver local at
/// local 0 and a destination local typed with the call's result type (the
/// rounding ops map float-family receivers to plain `numerus`; the
/// absolute/signum ops return the receiver type unchanged).
fn unary_scalar_collection_program(
    types: &mut TypeTable,
    op: MirCollectionOp,
    receiver_ty: MirType,
    return_ty: MirType,
) -> MirProgram {
    let locals = vec![
        MirLocal {
            id: MirLocalId(0),
            ty: receiver_ty,
            name: None,
            mutable: false,
            span: Span::default(),
        },
        // Destination local for the non-vacuum rounding result.
        MirLocal {
            id: MirLocalId(2),
            ty: return_ty,
            name: None,
            mutable: false,
            span: Span::default(),
        },
    ];
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals,
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(2)),
                            projections: vec![],
                        }),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(op),
                            args: vec![MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![],
                            })],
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
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

/// A three-operand scalar collection-op program for `approximata`: receiver,
/// comparison value, and tolerance all share the selected scalar type.
fn approximate_collection_program(
    types: &mut TypeTable,
    receiver_ty: MirType,
    argument_ty: MirType,
) -> MirProgram {
    let return_ty = MirType::semantic(types.primitive(Primitive::Bool));
    let locals = vec![
        MirLocal {
            id: MirLocalId(0),
            ty: receiver_ty,
            name: None,
            mutable: false,
            span: Span::default(),
        },
        MirLocal {
            id: MirLocalId(1),
            ty: argument_ty,
            name: None,
            mutable: false,
            span: Span::default(),
        },
        MirLocal {
            id: MirLocalId(2),
            ty: argument_ty,
            name: None,
            mutable: false,
            span: Span::default(),
        },
        MirLocal {
            id: MirLocalId(3),
            ty: return_ty,
            name: None,
            mutable: false,
            span: Span::default(),
        },
    ];
    let place = |id| {
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(id)),
            projections: vec![],
        })
    };
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals,
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(3)),
                            projections: vec![],
                        }),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::Approximate),
                            args: vec![place(0), place(1), place(2)],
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
            return_ty: vacuum,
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
fn rms_norm_valid_rank2_consts_and_gamma() {
    let mut types = TypeTable::new();
    let gamma_ty = tensor_mty(&mut types, &[8]);
    let return_ty = tensor_mty(&mut types, &[2, 8]);
    let program = cci_collection_program(
        &mut types,
        MirCollectionOp::TensorRmsNorm,
        vec![
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Float(1e-5)),
            MirOperand::Place(MirPlace {
                base: MirPlaceBase::Local(MirLocalId(1)),
                projections: vec![],
            }),
        ],
        return_ty,
    );
    let mut program = program;
    program.functions[0].locals.push(MirLocal {
        id: MirLocalId(1),
        ty: gamma_ty,
        name: None,
        mutable: false,
        span: Span::default(),
    });
    let errors = validate(&program, &types);
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

#[test]
fn rms_norm_rejects_out_of_range_axis_const() {
    let mut types = TypeTable::new();
    let return_ty = tensor_mty(&mut types, &[2, 8]);
    let program = cci_collection_program(
        &mut types,
        MirCollectionOp::TensorRmsNorm,
        vec![
            MirOperand::Constant(MirConstant::Int(5)),
            MirOperand::Constant(MirConstant::Float(1e-5)),
        ],
        return_ty,
    );
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("rms_norm") && e.contains("axis")),
        "expected rms_norm axis error, got: {errors:?}"
    );
}

#[test]
fn rope_rejects_odd_dim_const() {
    let mut types = TypeTable::new();
    let return_ty = tensor_mty(&mut types, &[8]);
    let program = cci_collection_program(
        &mut types,
        MirCollectionOp::TensorRope,
        vec![
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Int(3)),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ],
        return_ty,
    );
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("rope") && e.contains("even")),
        "expected rope parity error, got: {errors:?}"
    );
}

#[test]
fn rope_rejects_negative_pos_const() {
    let mut types = TypeTable::new();
    let return_ty = tensor_mty(&mut types, &[8]);
    let program = cci_collection_program(
        &mut types,
        MirCollectionOp::TensorRope,
        vec![
            MirOperand::Constant(MirConstant::Int(-1)),
            MirOperand::Constant(MirConstant::Int(2)),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ],
        return_ty,
    );
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("tensor rope pos -1 must be non-negative")),
        "expected rope position bound error, got: {errors:?}"
    );
}

#[test]
fn rope_rejects_non_int_pos_const() {
    let mut types = TypeTable::new();
    let return_ty = tensor_mty(&mut types, &[8]);
    let program = cci_collection_program(
        &mut types,
        MirCollectionOp::TensorRope,
        vec![
            MirOperand::Constant(MirConstant::Float(1.0)),
            MirOperand::Constant(MirConstant::Int(2)),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ],
        return_ty,
    );
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("tensor rope pos must be an signed constant or temp")),
        "expected rope position constant-kind error, got: {errors:?}"
    );
}

#[test]
fn rope_accepts_symbolic_shape_size_dim() {
    // Generic templates carry `Param(d)` dims as symbolic ShapeSize; the
    // validator must admit them like a temp and wait for instantiate fold.
    let mut types = TypeTable::new();
    let return_ty = tensor_mty(&mut types, &[8]);
    let param_shape = types.intern_index(IndexExpr::Param(Symbol(900)));
    let program = cci_collection_program(
        &mut types,
        MirCollectionOp::TensorRope,
        vec![
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::ShapeSize {
                shape: param_shape,
                axis: None,
            }),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ],
        return_ty,
    );
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "symbolic rope dim must pass validation, got: {errors:?}"
    );
}

#[test]
fn rope_rejects_fractional_float_dim_const() {
    let mut types = TypeTable::new();
    let return_ty = tensor_mty(&mut types, &[8]);
    let program = cci_collection_program(
        &mut types,
        MirCollectionOp::TensorRope,
        vec![
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Float(1.5)),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ],
        return_ty,
    );
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("rope dim must be an signed constant or temp")),
        "expected rope dim constant-kind error, got: {errors:?}"
    );
}

#[test]
fn rope_accepts_whole_number_float_dim() {
    // Literal shape sizes fold to Float at lowering; whole-number dims
    // must clear the same checks as Int, not the constant-kind error.
    let mut types = TypeTable::new();
    let return_ty = tensor_mty(&mut types, &[8]);
    let program = cci_collection_program(
        &mut types,
        MirCollectionOp::TensorRope,
        vec![
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Float(4.0)),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ],
        return_ty,
    );
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "whole-number float rope dim must pass validation, got: {errors:?}"
    );
}

#[test]
fn rope_accepts_uint_dim() {
    let mut types = TypeTable::new();
    let return_ty = tensor_mty(&mut types, &[8]);
    let program = cci_collection_program(
        &mut types,
        MirCollectionOp::TensorRope,
        vec![
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::UInt(4)),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ],
        return_ty,
    );
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "uint rope dim must pass validation, got: {errors:?}"
    );
}

#[test]
fn rope_rejects_odd_whole_number_float_dim() {
    // Whole-number floats run the Int checks, so parity still fires.
    let mut types = TypeTable::new();
    let return_ty = tensor_mty(&mut types, &[8]);
    let program = cci_collection_program(
        &mut types,
        MirCollectionOp::TensorRope,
        vec![
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Float(3.0)),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ],
        return_ty,
    );
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("rope") && e.contains("even")),
        "expected rope parity error, got: {errors:?}"
    );
}

#[test]
fn rope_rejects_odd_uint_dim() {
    let mut types = TypeTable::new();
    let return_ty = tensor_mty(&mut types, &[8]);
    let program = cci_collection_program(
        &mut types,
        MirCollectionOp::TensorRope,
        vec![
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::UInt(3)),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ],
        return_ty,
    );
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("rope") && e.contains("even")),
        "expected rope parity error, got: {errors:?}"
    );
}

#[test]
fn rms_norm_rejects_non_tensor_receiver() {
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let program = cci_collection_program(
        &mut types,
        MirCollectionOp::TensorRmsNorm,
        vec![
            MirOperand::Constant(MirConstant::Int(0)),
            MirOperand::Constant(MirConstant::Float(1e-5)),
            MirOperand::Constant(MirConstant::Int(1)),
        ],
        number,
    );
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("rms_norm") && e.contains("not tensor")),
        "expected rms_norm non-tensor receiver error, got: {errors:?}"
    );
}

#[test]
fn rope_rejects_non_tensor_receiver() {
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let program = cci_collection_program(
        &mut types,
        MirCollectionOp::TensorRope,
        vec![
            MirOperand::Constant(MirConstant::Int(1)),
            MirOperand::Constant(MirConstant::Int(2)),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ],
        number,
    );
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("rope") && e.contains("not tensor")),
        "expected rope non-tensor receiver error, got: {errors:?}"
    );
}

/// K7c: the gather ids operand is a rank-1 `tensor<u32, [n]>`.
fn gather_ids_mty(
    types: &mut TypeTable,
    element: radix_types::NumericWidth,
    dims: &[u64],
) -> MirType {
    let element_ty = types.sized_numeric(Primitive::Int, element);
    let dim_ids: Vec<_> = dims
        .iter()
        .map(|&d| types.intern_index(IndexExpr::Literal(d)))
        .collect();
    let shape = types.intern_index(IndexExpr::Tuple(dim_ids));
    MirType::semantic(types.tensor_with_shape(element_ty, shape))
}

fn gather_program_with_ids(types: &mut TypeTable, ids_ty: MirType) -> MirProgram {
    let return_ty = tensor_mty(types, &[2, 3]);
    let mut program = cci_collection_program(
        types,
        MirCollectionOp::TensorGather,
        vec![MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(1)),
            projections: vec![],
        })],
        return_ty,
    );
    program.functions[0].locals.push(MirLocal {
        id: MirLocalId(1),
        ty: ids_ty,
        name: None,
        mutable: false,
        span: Span::default(),
    });
    program
}

#[test]
fn gather_valid_ids_tensor_operand() {
    let mut types = TypeTable::new();
    let ids = gather_ids_mty(&mut types, radix_types::NumericWidth::U32, &[2]);
    let program = gather_program_with_ids(&mut types, ids);
    let errors = validate(&program, &types);
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

#[test]
fn gather_rejects_a_list_ids_operand() {
    let mut types = TypeTable::new();
    let ids = array_mty(&mut types);
    let program = gather_program_with_ids(&mut types, ids);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("gather ids is not a tensor<i32 | u32, [n]>")),
        "expected the gather ids tensor error, got: {errors:?}"
    );
}

#[test]
fn gather_rejects_64_bit_ids() {
    for width in [
        radix_types::NumericWidth::I64,
        radix_types::NumericWidth::U64,
    ] {
        let mut types = TypeTable::new();
        let ids = gather_ids_mty(&mut types, width, &[2]);
        let program = gather_program_with_ids(&mut types, ids);
        let errors = validate(&program, &types);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("gather ids is not a tensor<i32 | u32, [n]>")),
            "expected the gather ids tensor error for {width:?}, got: {errors:?}"
        );
    }
}

#[test]
fn gather_accepts_signed_ids_and_rejects_non_rank_one_ids() {
    let mut types = TypeTable::new();
    let signed = gather_ids_mty(&mut types, radix_types::NumericWidth::I32, &[2]);
    let program = gather_program_with_ids(&mut types, signed);
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "expected signed ids to validate, got: {errors:?}"
    );

    let mut types = TypeTable::new();
    let rank2 = gather_ids_mty(&mut types, radix_types::NumericWidth::U32, &[2, 1]);
    let program = gather_program_with_ids(&mut types, rank2);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("gather ids must be a rank-1 tensor")),
        "expected the gather ids rank error, got: {errors:?}"
    );
}

/// A `TensorScatterAdd` program taking `[ids, updates]` and returning a
/// rank-2 destination, mirroring the gather fixture with the operands swapped.
fn scatter_add_program_with_ids(types: &mut TypeTable, ids_ty: MirType) -> MirProgram {
    let updates_ty = tensor_mty(types, &[2, 3]);
    let return_ty = tensor_mty(types, &[2, 3]);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    ty: ids_ty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: updates_ty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(2),
                    ty: return_ty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(2)),
                            projections: vec![],
                        }),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorScatterAdd),
                            args: vec![
                                MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![],
                                }),
                                MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(1)),
                                    projections: vec![],
                                }),
                            ],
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
            return_ty: vacuum,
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
fn scatter_add_accepts_signed_and_unsigned_ids() {
    for width in [
        radix_types::NumericWidth::I32,
        radix_types::NumericWidth::U32,
    ] {
        let mut types = TypeTable::new();
        let ids = gather_ids_mty(&mut types, width, &[2]);
        let program = scatter_add_program_with_ids(&mut types, ids);
        let errors = validate(&program, &types);
        assert!(
            errors.is_empty(),
            "expected {width:?} scatter-add ids to validate, got: {errors:?}"
        );
    }
}

#[test]
fn scatter_add_rejects_a_list_ids_operand() {
    let mut types = TypeTable::new();
    let ids = array_mty(&mut types);
    let program = scatter_add_program_with_ids(&mut types, ids);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("scatter-add ids is not a tensor<i32 | u32, [n]>")),
        "expected the scatter-add ids tensor error, got: {errors:?}"
    );
}

#[test]
fn scatter_add_rejects_float_ids_tensor() {
    let mut types = TypeTable::new();
    let element = types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32);
    let dim = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![dim]));
    let ids = MirType::semantic(types.tensor_with_shape(element, shape));
    let program = scatter_add_program_with_ids(&mut types, ids);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("scatter-add ids is not a tensor<i32 | u32, [n]>")),
        "expected the scatter-add ids tensor error, got: {errors:?}"
    );
}

#[test]
fn scatter_add_rejects_non_rank_one_ids() {
    let mut types = TypeTable::new();
    let rank2 = gather_ids_mty(&mut types, radix_types::NumericWidth::U32, &[2, 1]);
    let program = scatter_add_program_with_ids(&mut types, rank2);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("scatter-add ids must be a rank-1 tensor")),
        "expected the scatter-add ids rank error, got: {errors:?}"
    );
}

// ── Rounding intrinsics: float-family receivers ──────────────────────
// The registry deliberately maps sized-float receivers (f32/f64) to the
// `Fractus` receiver slot for the rounding helpers; MIR validation must
// accept a `SizedNumeric(Fractus, _)` receiver (sibling to the
// Minimum/Maximum arm) while keeping the plain `numerus` result.

const ROUNDING_OPS: [MirCollectionOp; 4] = [
    MirCollectionOp::Round,
    MirCollectionOp::Floor,
    MirCollectionOp::Ceiling,
    MirCollectionOp::Truncate,
];

fn f32_receiver_mty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Float, radix_types::NumericWidth::F32))
}

fn number_mty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.primitive(Primitive::Int))
}

#[test]
fn rounding_f32_receiver_valid_for_all_rounding_ops() {
    for op in ROUNDING_OPS {
        let mut types = TypeTable::new();
        let receiver_ty = f32_receiver_mty(&mut types);
        let return_ty = number_mty(&mut types);
        let program = unary_scalar_collection_program(&mut types, op, receiver_ty, return_ty);
        let errors = validate(&program, &types);
        assert!(
            errors.is_empty(),
            "expected a valid f32 receiver for {op:?}, got: {errors:?}"
        );
    }
}

#[test]
fn rounding_plain_float_receiver_valid_for_all_rounding_ops() {
    for op in ROUNDING_OPS {
        let mut types = TypeTable::new();
        let receiver_ty = MirType::semantic(types.primitive(Primitive::Float));
        let return_ty = number_mty(&mut types);
        let program = unary_scalar_collection_program(&mut types, op, receiver_ty, return_ty);
        let errors = validate(&program, &types);
        assert!(
            errors.is_empty(),
            "expected a valid fractus receiver for {op:?}, got: {errors:?}"
        );
    }
}

#[test]
fn rounding_rejects_number_receiver() {
    for op in ROUNDING_OPS {
        let mut types = TypeTable::new();
        let receiver_ty = number_mty(&mut types);
        let return_ty = number_mty(&mut types);
        let program = unary_scalar_collection_program(&mut types, op, receiver_ty, return_ty);
        let errors = validate(&program, &types);
        assert!(
            errors
                .iter()
                .any(|e| e.contains("numeric rounding receiver is not fractus")),
            "expected the fractus-receiver diagnostic for {op:?}, got: {errors:?}"
        );
    }
}

// The frontend types a rounding expression by its destination (contextual
// slot typing), so an explicit signed slot carries a `SizedNumeric(Numerus, _)`
// result into MIR. The runtime handles that result, so validation must accept
// every signed width while still rejecting a `fractus` return.
#[test]
fn rounding_sized_signed_result_valid_for_all_rounding_ops() {
    for op in ROUNDING_OPS {
        for width in [
            radix_types::NumericWidth::I8,
            radix_types::NumericWidth::I16,
            radix_types::NumericWidth::I32,
            radix_types::NumericWidth::I64,
        ] {
            let mut types = TypeTable::new();
            let receiver_ty = f32_receiver_mty(&mut types);
            let return_ty = MirType::semantic(types.sized_numeric(Primitive::Int, width));
            let program = unary_scalar_collection_program(&mut types, op, receiver_ty, return_ty);
            let errors = validate(&program, &types);
            assert!(
                errors.is_empty(),
                "expected a valid sized signed result for {op:?} {width:?}, got: {errors:?}"
            );
        }
    }
}

#[test]
fn rounding_float_policy_and_ranged_results_are_accepted() {
    for op in ROUNDING_OPS {
        let mut types = TypeTable::new();
        let receiver_ty = f32_receiver_mty(&mut types);
        let float_ty = types.primitive(Primitive::Float);
        let f32_ty = types.sized_numeric(Primitive::Float, NumericWidth::F32);
        let policy_ty = types.intern(Type::PolicyFloat(
            radix_types::FloatPolicy::Saturating,
            NumericWidth::F32,
        ));
        let ranged_ty = types.intern(Type::RangedFloat {
            policy: radix_types::FloatPolicy::Saturating,
            width: NumericWidth::F32,
            lo: 0.0_f64.to_bits(),
            hi: 10.0_f64.to_bits(),
            hi_inclusive: true,
        });
        for return_ty in [
            MirType::semantic(float_ty),
            MirType::semantic(f32_ty),
            MirType::semantic(policy_ty),
            MirType::semantic(ranged_ty),
        ] {
            let program = unary_scalar_collection_program(&mut types, op, receiver_ty, return_ty);
            let errors = validate(&program, &types);
            assert!(
                errors.is_empty(),
                "expected float/policy/ranged rounding result to be valid for {op:?}, got: {errors:?}"
            );
        }
    }
}

// ── Approximate comparison: float-family receivers ───────────────────

#[test]
fn approximate_f32_receiver_valid() {
    let mut types = TypeTable::new();
    let receiver_ty = f32_receiver_mty(&mut types);
    let program = approximate_collection_program(&mut types, receiver_ty, receiver_ty);
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "expected a valid f32 approximate receiver, got: {errors:?}"
    );
}

#[test]
fn approximate_plain_float_receiver_valid() {
    let mut types = TypeTable::new();
    let receiver_ty = float_mty(&mut types);
    let program = approximate_collection_program(&mut types, receiver_ty, receiver_ty);
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "expected a valid fractus approximate receiver, got: {errors:?}"
    );
}

#[test]
fn approximate_policy_float_receiver_valid() {
    // A `saturating`/`trapping` cell is the bare float of its width: width
    // limits apply only at the store, so the comparison receiver is valid.
    for policy in [
        radix_types::FloatPolicy::Saturating,
        radix_types::FloatPolicy::Trapping,
    ] {
        let mut types = TypeTable::new();
        let receiver_ty = MirType::semantic(
            types.intern(Type::PolicyFloat(policy, radix_types::NumericWidth::F32)),
        );
        let program = approximate_collection_program(&mut types, receiver_ty, receiver_ty);
        let errors = validate(&program, &types);
        assert!(
            errors.is_empty(),
            "expected a valid {policy:?} approximate receiver, got: {errors:?}"
        );
    }
}

#[test]
fn approximate_rejects_number_receiver() {
    let mut types = TypeTable::new();
    let receiver_ty = number_mty(&mut types);
    let program = approximate_collection_program(&mut types, receiver_ty, receiver_ty);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("approximate comparison receiver is not fractus")),
        "expected the fractus-receiver diagnostic, got: {errors:?}"
    );
}

// ── Absolute/Signum intrinsics: float-family receivers ───────────────
// `absolutum`/`signum` live on the registry's shared Numeric slot (plain
// `numerus` + `fractus` surface) with a `SameAsReceiver` return kind. The
// registry deliberately maps sized-float receivers (f32/f64) to the
// `Fractus` family; MIR validation must accept a `SizedNumeric(Fractus, _)`
// receiver (sibling to the Minimum/Maximum arm) while keeping the plain
// result checks. Sized-integer receivers are accepted too.

const ABSOLUTE_SIGNUM_OPS: [MirCollectionOp; 2] =
    [MirCollectionOp::Absolute, MirCollectionOp::Signum];

fn float_mty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.primitive(Primitive::Float))
}

fn i32_receiver_mty(types: &mut TypeTable) -> MirType {
    MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::I32))
}

#[test]
fn absolute_signum_f32_receiver_valid_for_all_ops() {
    for op in ABSOLUTE_SIGNUM_OPS {
        let mut types = TypeTable::new();
        let receiver_ty = f32_receiver_mty(&mut types);
        // SameAsReceiver: the result type mirrors the receiver type.
        let return_ty = receiver_ty;
        let program = unary_scalar_collection_program(&mut types, op, receiver_ty, return_ty);
        let errors = validate(&program, &types);
        assert!(
            errors.is_empty(),
            "expected a valid f32 receiver for {op:?}, got: {errors:?}"
        );
    }
}

#[test]
fn absolute_signum_plain_float_receiver_valid_for_all_ops() {
    for op in ABSOLUTE_SIGNUM_OPS {
        let mut types = TypeTable::new();
        let receiver_ty = float_mty(&mut types);
        let return_ty = receiver_ty;
        let program = unary_scalar_collection_program(&mut types, op, receiver_ty, return_ty);
        let errors = validate(&program, &types);
        assert!(
            errors.is_empty(),
            "expected a valid fractus receiver for {op:?}, got: {errors:?}"
        );
    }
}

#[test]
fn absolute_signum_plain_number_receiver_valid_for_all_ops() {
    // The corpus (`intrinseca/numerus-methodi.fab`) exercises int
    // `absolutum`/`signum`; the plain `numerus` surface must keep validating.
    for op in ABSOLUTE_SIGNUM_OPS {
        let mut types = TypeTable::new();
        let receiver_ty = number_mty(&mut types);
        let return_ty = receiver_ty;
        let program = unary_scalar_collection_program(&mut types, op, receiver_ty, return_ty);
        let errors = validate(&program, &types);
        assert!(
            errors.is_empty(),
            "expected a valid signatus receiver for {op:?}, got: {errors:?}"
        );
    }
}

#[test]
fn absolute_signum_sized_number_receiver_valid_for_all_ops() {
    // A sized integer receiver is admitted (the runner used to crash on it).
    for op in ABSOLUTE_SIGNUM_OPS {
        let mut types = TypeTable::new();
        let receiver_ty = i32_receiver_mty(&mut types);
        let return_ty = receiver_ty;
        let program = unary_scalar_collection_program(&mut types, op, receiver_ty, return_ty);
        let errors = validate(&program, &types);
        assert!(
            errors.is_empty(),
            "expected a valid sized-signatus receiver for {op:?}, got: {errors:?}"
        );
    }
}

#[test]
fn absolute_of_sized_number_takes_a_range_typed_integer_result() {
    // `|int<i32>|` is typed by the range rule, so the result width may differ
    // from the receiver's; a non-integer result is still rejected.
    let mut types = TypeTable::new();
    let receiver_ty = i32_receiver_mty(&mut types);
    let u32_ty =
        MirType::semantic(types.sized_numeric(Primitive::Int, radix_types::NumericWidth::U32));
    let program =
        unary_scalar_collection_program(&mut types, MirCollectionOp::Absolute, receiver_ty, u32_ty);
    assert_eq!(validate(&program, &types).len(), 0);

    let float_ty = float_mty(&mut types);
    let program = unary_scalar_collection_program(
        &mut types,
        MirCollectionOp::Absolute,
        receiver_ty,
        float_ty,
    );
    assert!(
        validate(&program, &types)
            .iter()
            .any(|e| e.contains("numeric intrinsic result type mismatch"))
    );
}

// ── ScalarMath (A2-LIFT G01): float-only scalar math functions ─────────

#[test]
fn scalar_math_float_receivers_are_valid_for_every_function() {
    for function in radix_types::MirMathFunction::SCALAR {
        let op = MirCollectionOp::ScalarMath(function);
        let mut types = TypeTable::new();
        for receiver_ty in [f32_receiver_mty(&mut types), float_mty(&mut types)] {
            let program = unary_scalar_collection_program(&mut types, op, receiver_ty, receiver_ty);
            let errors = validate(&program, &types);
            assert!(errors.is_empty(), "{op:?}: {errors:?}");
        }
    }
}

#[test]
fn scalar_math_rejects_an_integer_receiver() {
    for function in radix_types::MirMathFunction::SCALAR {
        let op = MirCollectionOp::ScalarMath(function);
        let mut types = TypeTable::new();
        for receiver_ty in [number_mty(&mut types), i32_receiver_mty(&mut types)] {
            let program = unary_scalar_collection_program(&mut types, op, receiver_ty, receiver_ty);
            assert!(
                validate(&program, &types)
                    .iter()
                    .any(|e| e.contains("scalar math receiver is not fractus")),
                "{op:?}"
            );
        }
    }
}

#[test]
fn scalar_math_result_must_be_the_receiver_type() {
    let mut types = TypeTable::new();
    let receiver_ty = f32_receiver_mty(&mut types);
    let wider = float_mty(&mut types);
    let program = unary_scalar_collection_program(
        &mut types,
        MirCollectionOp::ScalarMath(radix_types::MirMathFunction::Sqrt),
        receiver_ty,
        wider,
    );
    assert!(
        validate(&program, &types)
            .iter()
            .any(|e| e.contains("scalar math result type mismatch"))
    );
}

#[test]
fn scalar_math_sqrt_admits_only_d64_and_bare_decimal() {
    let mut types = TypeTable::new();
    let d64 = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::D64));
    let bare_decimal = MirType::semantic(types.primitive(Primitive::Decimal));
    let dec32 = MirType::semantic(types.sized_numeric(
        Primitive::Int,
        NumericWidth::DecimalBits(radix_types::DecimalFormat::new(32, 2).expect("decimal[32, 2]")),
    ));
    let sqrt = MirCollectionOp::ScalarMath(radix_types::MirMathFunction::Sqrt);

    for receiver_ty in [d64, bare_decimal] {
        let program = unary_scalar_collection_program(&mut types, sqrt, receiver_ty, receiver_ty);
        let errors = validate(&program, &types);
        assert!(errors.is_empty(), "{receiver_ty:?}: {errors:?}");

        // Result must match the decimal receiver type.
        let float_ty = float_mty(&mut types);
        let mismatched = unary_scalar_collection_program(&mut types, sqrt, receiver_ty, float_ty);
        assert!(
            validate(&mismatched, &types)
                .iter()
                .any(|e| e.contains("scalar math result type mismatch"))
        );

        // Other scalar math functions remain float-only on decimal receivers.
        let exp = MirCollectionOp::ScalarMath(radix_types::MirMathFunction::Exp);
        let rejected = unary_scalar_collection_program(&mut types, exp, receiver_ty, receiver_ty);
        assert!(
            validate(&rejected, &types)
                .iter()
                .any(|e| e.contains("scalar math receiver is not fractus"))
        );
    }

    // Non-d64 parameterized decimal widths stay refused.
    let dec32_program = unary_scalar_collection_program(&mut types, sqrt, dec32, dec32);
    assert!(
        validate(&dec32_program, &types)
            .iter()
            .any(|e| e.contains("scalar math receiver is not fractus"))
    );
}

#[test]
fn argsort_requires_receiver_and_direction() {
    let mut types = TypeTable::new();
    let array_ty = array_mty(&mut types);
    for (args, valid) in [
        (vec![], false),
        (vec![MirOperand::Constant(MirConstant::Bool(false))], true),
        (
            vec![
                MirOperand::Constant(MirConstant::Bool(false)),
                MirOperand::Constant(MirConstant::Bool(true)),
            ],
            false,
        ),
    ] {
        let program = cci_collection_program(&mut types, MirCollectionOp::Argsort, args, array_ty);
        let errors = validate(&program, &types);
        if valid {
            assert!(errors.is_empty(), "expected valid argsort, got: {errors:?}");
        } else {
            assert!(
                errors
                    .iter()
                    .any(|e| e.contains("Argsort") && e.contains("expects 2")),
                "expected argsort arity diagnostic, got: {errors:?}"
            );
        }
    }
}

// -----------------------------------------------------------------------
// GI3-1: TensorCausalMaskedSoftmax MIR validation (the causal masked-row
// softmax op the CausalMaskedSoftmax recipe resolves from).
// -----------------------------------------------------------------------

#[test]
fn causal_masked_softmax_valid_rank2_receiver() {
    let mut types = TypeTable::new();
    let return_ty = tensor_mty(&mut types, &[2, 2]);
    let program = cci_collection_program(
        &mut types,
        MirCollectionOp::TensorCausalMaskedSoftmax,
        vec![],
        return_ty,
    );
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "expected no errors for a valid causal masked-softmax call, got: {errors:?}"
    );
}

#[test]
fn causal_masked_softmax_rejects_wrong_arity() {
    let mut types = TypeTable::new();
    let return_ty = tensor_mty(&mut types, &[2, 2]);
    let program = cci_collection_program(
        &mut types,
        MirCollectionOp::TensorCausalMaskedSoftmax,
        vec![MirOperand::Constant(MirConstant::Int(1))],
        return_ty,
    );
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("TensorCausalMaskedSoftmax") && e.contains("expects 1")),
        "expected the arity diagnostic for a 2-arg causal masked-softmax call, got: {errors:?}"
    );
}

/// Build a one-function program whose block holds a single `TensorSliceNd`
/// runtime call: `[receiver, starts, ends, steps, keeps, inclusives]`.
fn tensor_slice_nd_program(
    types: &mut TypeTable,
    int_list_len: u64,
    keeps_list_len: u64,
    inclusives_list_len: u64,
    arity: usize,
) -> MirProgram {
    let receiver_ty = MirType::semantic(tensor_type(types, Primitive::Float, &[2, 3]));
    let number = types.primitive(Primitive::Int);
    let starts_capacity = types.intern_index(IndexExpr::Literal(int_list_len));
    let int_list_ty = MirType::semantic(types.bounded_array(number, starts_capacity));
    let bivalens = types.primitive(Primitive::Bool);
    let keeps_capacity = types.intern_index(IndexExpr::Literal(keeps_list_len));
    let keeps_ty = MirType::semantic(types.bounded_array(bivalens, keeps_capacity));
    let inclusives_capacity = types.intern_index(IndexExpr::Literal(inclusives_list_len));
    let inclusives_ty = MirType::semantic(types.bounded_array(bivalens, inclusives_capacity));
    let locals = vec![
        MirLocal {
            id: MirLocalId(0),
            ty: receiver_ty,
            name: None,
            mutable: false,
            span: Span::default(),
        },
        MirLocal {
            id: MirLocalId(1),
            ty: int_list_ty,
            name: None,
            mutable: false,
            span: Span::default(),
        },
        MirLocal {
            id: MirLocalId(2),
            ty: keeps_ty,
            name: None,
            mutable: false,
            span: Span::default(),
        },
        MirLocal {
            id: MirLocalId(3),
            ty: inclusives_ty,
            name: None,
            mutable: false,
            span: Span::default(),
        },
        MirLocal {
            id: MirLocalId(4),
            ty: receiver_ty,
            name: None,
            mutable: false,
            span: Span::default(),
        },
    ];

    let mut args = vec![local_operand(0)];
    for index in 1..arity {
        args.push(local_operand(match index {
            1..=3 => 1,
            4 => 2,
            _ => 3,
        }));
    }

    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals,
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(4)),
                            projections: vec![],
                        }),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSliceNd),
                            args,
                            return_ty: receiver_ty,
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

/// Operand reading a program local by index.
fn local_operand(id: u32) -> MirOperand {
    MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(id)),
        projections: vec![],
    })
}

/// `TensorSliceNd` with one entry per axis on all five lists is valid.
#[test]
fn tensor_slice_nd_validates_six_arg_form() {
    let mut types = TypeTable::new();
    let program = tensor_slice_nd_program(&mut types, 2, 2, 2, 6);
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "six in-range axis lists must validate, got: {errors:?}"
    );
}

#[test]
fn tensor_slice_nd_rejects_axis_length_different_from_receiver_rank() {
    let mut types = TypeTable::new();
    let program = tensor_slice_nd_program(&mut types, 3, 3, 3, 6);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|message| message.contains("lists do not match receiver rank")),
        "three axis entries cannot slice a rank-2 tensor, got: {errors:?}"
    );
}

/// Both the operand count and the shared axis length are enforced.
#[test]
fn tensor_slice_nd_rejects_arity_and_length_mismatch() {
    let mut types = TypeTable::new();
    let program = tensor_slice_nd_program(&mut types, 2, 2, 2, 5);
    let errors = validate_structured(&program, &types);
    assert_eq!(
        errors.len(),
        1,
        "five operands must report exactly one arity error, got: {errors:?}"
    );
    assert_eq!(
        errors[0].issue, "mir_validation_collection_tensorslicend_expects_6_mir_arguments",
        "unexpected arity diagnostic: {errors:?}"
    );

    let mut types = TypeTable::new();
    let program = tensor_slice_nd_program(&mut types, 2, 3, 2, 6);
    let errors = validate_structured(&program, &types);
    assert_eq!(
        errors.len(),
        1,
        "a keeps list longer than the starts list must report exactly one length error, got: {errors:?}"
    );
    assert_eq!(
        errors[0].issue, "mir_validation_tensor_slice_nd_lists_do_not_share_one_axis_length",
        "unexpected length diagnostic: {errors:?}"
    );
}

#[test]
fn host_lane_launch_validates_calls_and_body() {
    use crate::{MirHostLaneCaptureMode as Mode, MirHostLaneLaunch};
    let mut types = TypeTable::new();
    let lane = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::I64));
    let unsigned = MirType::semantic(types.sized_numeric(Primitive::Int, NumericWidth::U64));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let param = |id, ty, mode| MirParam {
        local: MirLocalId(id),
        name: None,
        ty,
        mode,
        span: Span::default(),
    };
    let function = |id, params| MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params,
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let mut caller = function(
        0,
        vec![
            param(0, boolean, MirParamMode::Owned),
            param(1, boolean, MirParamMode::Owned),
        ],
    );
    let body = function(
        1,
        vec![
            param(0, lane, MirParamMode::Owned),
            param(1, boolean, MirParamMode::Owned),
            param(2, boolean, MirParamMode::Ref),
            param(3, boolean, MirParamMode::MutRef),
        ],
    );
    caller.blocks[0].statements.push(MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
                    body: MirFunctionId(1),
                    captures: vec![Mode::Owned, Mode::Ref, Mode::MutRef],
                    min_parallel_lanes: 5,
                }),
                args: vec![
                    MirOperand::Constant(MirConstant::Int(4)),
                    MirOperand::Constant(MirConstant::Bool(true)),
                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                ],
                return_ty: vacuum,
            },
        },
        span: Span::default(),
    });
    let program = MirProgram {
        functions: vec![caller, body],
    };
    let rendered = crate::dump::dump_program(&program);
    assert!(
        rendered.contains(
            "host_lane_launch body=@1 captures=[Owned, Ref, MutRef] min_parallel_lanes=5"
        ),
        "{rendered}"
    );
    struct Seen(Vec<MirOperand>);
    impl crate::visit::MirVisitor for Seen {
        fn visit_operand(&mut self, operand: &MirOperand) {
            self.0.push(operand.clone());
        }
    }
    let MirStatementKind::RuntimeCall { call, .. } =
        &program.functions[0].blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    let mut seen = Seen(vec![]);
    crate::visit::walk_runtime_call(&mut seen, call);
    assert_eq!(seen.0, call.args);
    assert_eq!(validate(&program, &types), Vec::<String>::new());
    let mut cases = Vec::new();
    let mut bad = program.clone();
    bad.functions.pop();
    cases.push(bad);
    let mut bad = program.clone();
    bad.functions[1].params[0].ty = boolean;
    cases.push(bad);
    let mut bad = program.clone();
    bad.functions[1].params[0].ty = unsigned;
    cases.push(bad);
    let mut bad = program.clone();
    bad.functions[1].params[0].mode = MirParamMode::Lane;
    cases.push(bad);
    let mut bad = program.clone();
    bad.functions[1].params[2].mode = MirParamMode::Move;
    cases.push(bad);
    let mut bad = program.clone();
    bad.functions[1].params[1].ty = lane;
    cases.push(bad);
    let mut bad = program.clone();
    bad.functions[1].return_ty = boolean;
    cases.push(bad);
    for case in 0..6 {
        let mut bad = program.clone();
        let MirStatementKind::RuntimeCall { destination, call } =
            &mut bad.functions[0].blocks[0].statements[0].kind
        else {
            unreachable!()
        };
        match case {
            0 => {
                call.args[0] = MirOperand::Constant(MirConstant::Bool(true));
            }
            1 => {
                call.args.pop();
            }
            2 => {
                call.return_ty = boolean;
            }
            3 => {
                *destination = Some(MirPlace::local(MirLocalId(0)));
            }
            4 => {
                call.args[2] = MirOperand::Constant(MirConstant::Bool(true));
            }
            _ => {
                call.args[3] = MirOperand::Constant(MirConstant::Bool(true));
            }
        }
        cases.push(bad);
    }
    for (index, bad) in cases.iter().enumerate() {
        let errors = validate(bad, &types);
        assert!(
            errors
                .iter()
                .any(|error| error.contains("host lane launch")),
            "case {index}: {errors:?}"
        );
    }
    let mut empty = program.clone();
    empty.functions[1].params.truncate(1);
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut empty.functions[0].blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    let MirIntrinsic::HostLaneLaunch(launch) = &mut call.intrinsic else {
        unreachable!()
    };
    launch.captures.clear();
    call.args.truncate(1);
    assert_eq!(validate(&empty, &types), Vec::<String>::new());
}

#[test]
fn indexed_gather_and_scatter_validate_axis_ids_and_arity() {
    for op in [
        MirCollectionOp::TensorIndexedGather,
        MirCollectionOp::TensorIndexedScatter,
    ] {
        for width in [
            radix_types::NumericWidth::I32,
            radix_types::NumericWidth::U32,
        ] {
            let mut types = TypeTable::new();
            let ids = gather_ids_mty(&mut types, width, &[2]);
            let mut program = gather_program_with_ids(&mut types, ids);
            let MirStatementKind::RuntimeCall { call, .. } =
                &mut program.functions[0].blocks[0].statements[0].kind
            else {
                panic!("call")
            };
            call.intrinsic = MirIntrinsic::Collection(op);
            if op == MirCollectionOp::TensorIndexedScatter {
                call.args
                    .push(MirOperand::Place(MirPlace::local(MirLocalId(0))));
            }
            call.args.push(MirOperand::Constant(MirConstant::Int(1)));
            if op == MirCollectionOp::TensorIndexedScatter {
                call.args.push(MirOperand::Constant(MirConstant::Int(0)));
            }
            assert!(validate(&program, &types).is_empty());
            if op == MirCollectionOp::TensorIndexedScatter {
                for policy in 0..=4 {
                    let MirStatementKind::RuntimeCall { call, .. } =
                        &mut program.functions[0].blocks[0].statements[0].kind
                    else {
                        unreachable!()
                    };
                    call.args[4] = MirOperand::Constant(MirConstant::Int(policy));
                    assert!(validate(&program, &types).is_empty());
                }
            }
            let MirStatementKind::RuntimeCall { call, .. } =
                &mut program.functions[0].blocks[0].statements[0].kind
            else {
                unreachable!()
            };
            let axis = if op == MirCollectionOp::TensorIndexedScatter {
                3
            } else {
                2
            };
            call.args[axis] = MirOperand::Constant(MirConstant::Int(2));
            assert!(
                validate(&program, &types)
                    .iter()
                    .any(|e| e.contains("axis 2 is out of range"))
            );
            let MirStatementKind::RuntimeCall { call, .. } =
                &mut program.functions[0].blocks[0].statements[0].kind
            else {
                unreachable!()
            };
            call.args[axis] = MirOperand::Constant(MirConstant::Int(-1));
            assert!(
                validate(&program, &types)
                    .iter()
                    .any(|e| e.contains("axis must be a nonnegative signed constant"))
            );
            let MirStatementKind::RuntimeCall { call, .. } =
                &mut program.functions[0].blocks[0].statements[0].kind
            else {
                unreachable!()
            };
            call.args[axis] = MirOperand::Constant(MirConstant::Int(0));
            if op == MirCollectionOp::TensorIndexedScatter {
                call.args[4] = MirOperand::Constant(MirConstant::Int(5));
                assert!(
                    validate(&program, &types)
                        .iter()
                        .any(|e| e.contains("policy must be an signed constant from 0 to 4"))
                );
                let MirStatementKind::RuntimeCall { call, .. } =
                    &mut program.functions[0].blocks[0].statements[0].kind
                else {
                    unreachable!()
                };
                call.args[4] = MirOperand::Constant(MirConstant::Int(0));
            }
            let MirStatementKind::RuntimeCall { call, .. } =
                &mut program.functions[0].blocks[0].statements[0].kind
            else {
                unreachable!()
            };
            call.args.pop();
            let expected = if op == MirCollectionOp::TensorIndexedScatter {
                5
            } else {
                3
            };
            assert!(
                validate(&program, &types)
                    .iter()
                    .any(|e| e.contains(&format!("expects {expected} MIR arguments")))
            );
        }
        let mut types = TypeTable::new();
        let ids = gather_ids_mty(&mut types, radix_types::NumericWidth::I32, &[1, 2]);
        let mut program = gather_program_with_ids(&mut types, ids);
        let MirStatementKind::RuntimeCall { call, .. } =
            &mut program.functions[0].blocks[0].statements[0].kind
        else {
            unreachable!()
        };
        call.intrinsic = MirIntrinsic::Collection(op);
        if op == MirCollectionOp::TensorIndexedScatter {
            call.args
                .push(MirOperand::Place(MirPlace::local(MirLocalId(0))));
        }
        call.args.push(MirOperand::Constant(MirConstant::Int(0)));
        if op == MirCollectionOp::TensorIndexedScatter {
            call.args.push(MirOperand::Constant(MirConstant::Int(0)));
        }
        assert!(
            validate(&program, &types)
                .iter()
                .any(|e| e.contains("ids must be a rank-1 tensor"))
        );
        let bad_ids = gather_ids_mty(&mut types, radix_types::NumericWidth::I64, &[2]);
        program.functions[0]
            .locals
            .iter_mut()
            .find(|local| local.id == MirLocalId(1))
            .unwrap()
            .ty = bad_ids;
        assert!(
            validate(&program, &types)
                .iter()
                .any(|e| e.contains("ids is not a tensor<i32 | u32, [n]>"))
        );
    }
}
