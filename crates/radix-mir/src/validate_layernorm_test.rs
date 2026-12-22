use super::*;

/// Build a one-function program whose block contains a single
/// `TensorLayerNorm` runtime call.
#[allow(clippy::too_many_arguments)]
fn layernorm_program(
    types: &mut TypeTable,
    input_dims: &[u64],
    axis: i64,
    epsilon: f64,
    has_gamma: bool,
    has_beta: bool,
    // Override types for negative testing (None = derive from dims).
    override_input_ty: Option<MirType>,
    override_gamma_ty: Option<MirType>,
    override_beta_ty: Option<MirType>,
    override_return_ty: Option<MirType>,
) -> MirProgram {
    let input_mty = override_input_ty.unwrap_or_else(|| {
        let tid = tensor_type(types, Primitive::Float, input_dims);
        MirType::semantic(tid)
    });
    let gamma_mty = override_gamma_ty.unwrap_or_else(|| {
        let tid = tensor_type(types, Primitive::Float, input_dims);
        MirType::semantic(tid)
    });
    let beta_mty = override_beta_ty.unwrap_or_else(|| {
        let tid = tensor_type(types, Primitive::Float, input_dims);
        MirType::semantic(tid)
    });
    let return_mty = override_return_ty.unwrap_or_else(|| {
        let tid = tensor_type(types, Primitive::Float, input_dims);
        MirType::semantic(tid)
    });

    let mut locals: Vec<MirLocal> = vec![
        MirLocal {
            id: MirLocalId(0),
            ty: input_mty,
            name: None,
            mutable: false,
            span: Span::default(),
        },
        MirLocal {
            id: MirLocalId(1),
            ty: return_mty,
            name: None,
            mutable: false,
            span: Span::default(),
        },
    ];
    let mut next_local = MirLocalId(2);

    let mut args: Vec<MirOperand> = vec![MirOperand::Place(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![],
    })];

    // Method-call order: input.laminatio(axis, epsilon, gamma?, beta?).
    args.push(MirOperand::Constant(MirConstant::Int(axis)));
    args.push(MirOperand::Constant(MirConstant::Float(epsilon)));

    let destination = Some(MirPlace {
        base: MirPlaceBase::Local(MirLocalId(1)),
        projections: vec![],
    });

    if has_gamma {
        locals.push(MirLocal {
            id: next_local,
            ty: gamma_mty,
            name: None,
            mutable: false,
            span: Span::default(),
        });
        args.push(MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(next_local),
            projections: vec![],
        }));
        next_local.0 += 1;
    }

    if has_beta {
        locals.push(MirLocal {
            id: next_local,
            ty: beta_mty,
            name: None,
            mutable: false,
            span: Span::default(),
        });
        args.push(MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(next_local),
            projections: vec![],
        }));
    }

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
                        destination,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorLayerNorm),
                            args,
                            return_ty: return_mty,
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

// -----------------------------------------------------------------------
// Positive tests — structurally valid TensorLayerNorm calls
// -----------------------------------------------------------------------

#[test]
fn layernorm_valid_rank1_3args() {
    let mut types = TypeTable::new();
    let program = layernorm_program(
        &mut types,
        &[4],  // rank-1 [4]
        0,     // axis 0
        1e-5,  // epsilon
        false, // no gamma
        false, // no beta
        None,
        None,
        None,
        None,
    );
    let errors = validate(&program, &types);
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

#[test]
fn layernorm_valid_rank2_3args() {
    let mut types = TypeTable::new();
    let program = layernorm_program(
        &mut types,
        &[8, 16], // rank-2 [8, 16]
        1,        // axis 1
        1e-5,
        false,
        false,
        None,
        None,
        None,
        None,
    );
    let errors = validate(&program, &types);
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

#[test]
fn layernorm_valid_with_gamma() {
    let mut types = TypeTable::new();
    // gamma is rank-1 [4] matching the input.
    let program = layernorm_program(
        &mut types,
        &[4],
        0,
        1e-5,
        true,  // has gamma
        false, // no beta
        None,
        None,
        None,
        None,
    );
    let errors = validate(&program, &types);
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

#[test]
fn layernorm_valid_with_gamma_beta() {
    let mut types = TypeTable::new();
    let program = layernorm_program(
        &mut types,
        &[4],
        0,
        1e-5,
        true, // has gamma
        true, // has beta
        None,
        None,
        None,
        None,
    );
    let errors = validate(&program, &types);
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

#[test]
fn layernorm_valid_rank2_axis0() {
    let mut types = TypeTable::new();
    let program = layernorm_program(
        &mut types,
        &[8, 16],
        0, // axis 0 (normalize over dim 0)
        1e-5,
        false,
        false,
        None,
        None,
        None,
        None,
    );
    let errors = validate(&program, &types);
    assert!(errors.is_empty(), "expected no errors, got: {errors:?}");
}

// -----------------------------------------------------------------------
// Negative tests — structurally invalid TensorLayerNorm calls
// -----------------------------------------------------------------------

#[test]
fn layernorm_invalid_not_tensor() {
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let program = layernorm_program(
        &mut types,
        &[4],
        0,
        1e-5,
        false,
        false,
        Some(number), // input is number, not tensor
        None,
        None,
        None,
    );
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("input is not tensor")),
        "expected 'input is not tensor' error, got: {errors:?}"
    );
}

#[test]
fn layernorm_invalid_rank3() {
    let mut types = TypeTable::new();
    // Rank-3 tensor — validation limits layernorm to rank 1 or 2.
    let tid = tensor_type(&mut types, Primitive::Float, &[2, 4, 8]);
    let ty = MirType::semantic(tid);
    let program = layernorm_program(
        &mut types,
        &[4],
        0,
        1e-5,
        false,
        false,
        Some(ty), // input is rank-3
        None,
        None,
        None,
    );
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("must have rank 1 or 2")),
        "expected rank error, got: {errors:?}"
    );
}

#[test]
fn layernorm_invalid_axis_out_of_range() {
    let mut types = TypeTable::new();
    let program = layernorm_program(
        &mut types,
        &[4], // rank-1
        2,    // axis 2 is out of range for rank 1
        1e-5,
        false,
        false,
        None,
        None,
        None,
        None,
    );
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("out of range")),
        "expected 'out of range' error, got: {errors:?}"
    );
}

#[test]
fn layernorm_invalid_axis_negative() {
    let mut types = TypeTable::new();
    let program = layernorm_program(
        &mut types,
        &[4],
        -1, // negative axis is invalid
        1e-5,
        false,
        false,
        None,
        None,
        None,
        None,
    );
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("out of range")),
        "expected 'out of range' error, got: {errors:?}"
    );
}

#[test]
fn layernorm_invalid_axis_not_int() {
    let mut types = TypeTable::new();
    // Only override axis: use float constant instead of int by constructing
    // the program manually — we need to replace the axis operand.
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let tid = tensor_type(&mut types, Primitive::Float, &[4]);
    let input_mty = MirType::semantic(tid);
    let out_tid = tensor_type(&mut types, Primitive::Float, &[4]);
    let out_mty = MirType::semantic(out_tid);

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: input_mty,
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
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorLayerNorm),
                            args: vec![
                                MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![],
                                }),
                                MirOperand::Constant(MirConstant::Float(1.0)), // ← not Int
                                MirOperand::Constant(MirConstant::Float(1e-5)),
                            ],
                            return_ty: out_mty,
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
            .any(|e| e.contains("axis must be an signed constant")),
        "expected 'axis must be an signed constant' error, got: {errors:?}"
    );
}

#[test]
fn layernorm_invalid_epsilon_not_float() {
    let mut types = TypeTable::new();
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let tid = tensor_type(&mut types, Primitive::Float, &[4]);
    let input_mty = MirType::semantic(tid);
    let out_tid = tensor_type(&mut types, Primitive::Float, &[4]);
    let out_mty = MirType::semantic(out_tid);

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: input_mty,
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
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorLayerNorm),
                            args: vec![
                                MirOperand::Place(MirPlace {
                                    base: MirPlaceBase::Local(MirLocalId(0)),
                                    projections: vec![],
                                }),
                                MirOperand::Constant(MirConstant::Int(0)),
                                MirOperand::Constant(MirConstant::Int(1)), // ← Int, not float
                            ],
                            return_ty: out_mty,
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
            .any(|e| e.contains("epsilon must be a float constant")),
        "expected 'epsilon must be a float constant' error, got: {errors:?}"
    );
}

#[test]
fn layernorm_invalid_epsilon_non_positive() {
    let mut types = TypeTable::new();
    let program = layernorm_program(
        &mut types,
        &[4],
        0,
        -1.0, // epsilon must be positive
        false,
        false,
        None,
        None,
        None,
        None,
    );
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("epsilon must be positive")),
        "expected 'epsilon must be positive' error, got: {errors:?}"
    );
}

#[test]
fn layernorm_invalid_gamma_not_tensor() {
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let program = layernorm_program(
        &mut types,
        &[4],
        0,
        1e-5,
        true, // has gamma
        false,
        None,
        Some(number), // gamma is number, not tensor
        None,
        None,
    );
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("gamma is not tensor")),
        "expected 'gamma is not tensor' error, got: {errors:?}"
    );
}

#[test]
fn layernorm_invalid_beta_not_tensor() {
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let program = layernorm_program(
        &mut types,
        &[4],
        0,
        1e-5,
        true, // has gamma
        true, // has beta
        None,
        None,         // gamma is fine
        Some(number), // beta is number
        None,
    );
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("beta is not tensor")),
        "expected 'beta is not tensor' error, got: {errors:?}"
    );
}

#[test]
fn layernorm_invalid_result_not_tensor() {
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let program = layernorm_program(
        &mut types,
        &[4],
        0,
        1e-5,
        false,
        false,
        None,
        None,
        None,
        Some(number), // return type is number
    );
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("result is not tensor")),
        "expected 'result is not tensor' error, got: {errors:?}"
    );
}

#[test]
fn layernorm_invalid_arity_too_few() {
    // Only one arg — should not panic from axis_idx underflow.
    let mut types = TypeTable::new();
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let f32_id = types.primitive(Primitive::Float);
    let shape1 = types.intern_index(IndexExpr::Literal(4));
    let input_tid = types.tensor_with_shape(f32_id, shape1);
    let input_mty = MirType::semantic(input_tid);

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: input_mty,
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
                            intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorLayerNorm),
                            args: vec![MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![],
                            })],
                            return_ty: input_mty,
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
    // Validate should NOT panic from usize underflow on axis_idx = n - 2.
    let errors = validate(&program, &types);
    // At minimum the arity check should have fired.
    assert!(
        !errors.is_empty(),
        "expected at least one arity error, got none"
    );
}
