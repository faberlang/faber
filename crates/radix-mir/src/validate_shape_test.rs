use super::*;

// -----------------------------------------------------------------------
// MMG-D1 — surface 4, first boundary: run-depth shape witness red
// -----------------------------------------------------------------------

/// Build the smallest direct-MIR call that matches the CTP-3 run-depth red:
/// six concrete `[4, 4]` tensors are passed to a generic `[N, N]` signature,
/// and the concrete destination is checked against the same symbolic return.
fn mlp_shape_mismatch_program(types: &mut TypeTable) -> MirProgram {
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let n = types.intern_index(IndexExpr::Param(Symbol(900)));
    let symbolic_shape = types.intern_index(IndexExpr::Tuple(vec![n, n]));
    let expected = MirType::semantic(types.tensor_with_shape(element, symbolic_shape));
    let four = types.intern_index(IndexExpr::Literal(4));
    let actual_shape = types.intern_index(IndexExpr::Tuple(vec![four, four]));
    let actual = MirType::semantic(types.tensor_with_shape(element, actual_shape));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    // `callee`/`caller` are the standard domain pair; the similarity is deliberate.
    #[allow(clippy::similar_names)]
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: (0..6)
            .map(|index| MirParam {
                local: MirLocalId(index),
                name: None,
                ty: expected,
                mode: MirParamMode::Owned,
                span: Span::default(),
            })
            .collect(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Unreachable,
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: expected,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };

    #[allow(clippy::similar_names)]
    let caller = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: (0..7)
            .map(|index| MirLocal {
                id: MirLocalId(index),
                name: None,
                ty: actual,
                mutable: false,
                span: Span::default(),
            })
            .collect(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: Some(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(6)),
                        projections: Vec::new(),
                    }),
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: (0..6)
                        .map(|index| {
                            MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(index)),
                                projections: Vec::new(),
                            })
                        })
                        .collect(),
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
    };

    MirProgram {
        functions: vec![caller, callee],
    }
}

fn mlp_shape_try_call_program(types: &mut TypeTable) -> MirProgram {
    let mut program = mlp_shape_mismatch_program(types);
    let statement = program.functions[0].blocks[0]
        .statements
        .pop()
        .expect("shape fixture has a call statement");
    let MirStatementKind::Call {
        destination,
        callee,
        args,
    } = statement.kind
    else {
        panic!("shape fixture statement is not a call");
    };
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    program.functions[1].error_ty = Some(vacuum);
    program.functions[0].locals.push(MirLocal {
        id: MirLocalId(7),
        ty: vacuum,
        name: None,
        mutable: false,
        span: Span::default(),
    });
    program.functions[0].blocks[0].terminator.kind = MirTerminatorKind::TryCall {
        destination,
        callee,
        args,
        ok_block: MirBlockId(1),
        error_place: MirPlace {
            base: MirPlaceBase::Local(MirLocalId(7)),
            projections: Vec::new(),
        },
        error_block: MirBlockId(2),
    };
    for id in [MirBlockId(1), MirBlockId(2)] {
        program.functions[0].blocks.push(MirBlock {
            id,
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        });
    }
    program
}

#[test]
fn mlp_shape_witness_binds_through_ordinary_call_args_and_destination() {
    let mut types = TypeTable::new();
    let program = mlp_shape_mismatch_program(&mut types);
    let table_size = (types.type_count(), types.index_count());
    let messages = validate(&program, &types);
    assert!(
        messages.is_empty(),
        "expected shape witness binding, got: {messages:?}"
    );
    assert_eq!(
        (types.type_count(), types.index_count()),
        table_size,
        "validation must not intern shape types or indices"
    );
}

#[test]
fn mlp_shape_witness_binds_through_try_call_args_and_destination() {
    let mut types = TypeTable::new();
    let messages = validate(&mlp_shape_try_call_program(&mut types), &types);
    assert!(
        messages.is_empty(),
        "expected shape witness binding, got: {messages:?}"
    );
}

#[test]
fn mlp_shape_wrong_shape_call_preserves_argument_mismatch() {
    let mut types = TypeTable::new();
    let mut program = mlp_shape_mismatch_program(&mut types);
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let eight = types.intern_index(IndexExpr::Literal(8));
    let wrong_shape = types.intern_index(IndexExpr::Tuple(vec![eight, eight]));
    let wrong = MirType::semantic(types.tensor_with_shape(element, wrong_shape));
    program.functions[1]
        .params
        .iter_mut()
        .for_each(|param| param.ty = wrong);
    program.functions[1].return_ty = wrong;

    let messages = validate(&program, &types);
    let expected = (0..6)
        .map(|index| {
            format!(
                "call argument type mismatch (arg {index}: expected tensor<f32, [8, 8]>, got tensor<f32, [4, 4]>)"
            )
        })
        .chain(std::iter::once("destination type mismatch".to_owned()))
        .collect::<Vec<_>>();
    assert_eq!(messages, expected);
}

#[test]
fn mlp_shape_destination_mismatch_preserves_structured_issue() {
    let mut types = TypeTable::new();
    let mut program = mlp_shape_mismatch_program(&mut types);
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let eight = types.intern_index(IndexExpr::Literal(8));
    let wrong_shape = types.intern_index(IndexExpr::Tuple(vec![eight, eight]));
    program.functions[0].locals[6].ty =
        MirType::semantic(types.tensor_with_shape(element, wrong_shape));

    let messages = validate(&program, &types);
    assert_eq!(
        messages,
        vec!["destination type mismatch", "destination type mismatch"]
    );
}

fn runtime_shape_call_program(
    types: &mut TypeTable,
    guard: bool,
    relation_axis: u32,
    second_static_extent: Option<u64>,
    try_call: bool,
) -> MirProgram {
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let formal_extent =
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
            parameter: 0,
            axis: 0,
        }));
    let actual_first = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(
        DefId(700),
    )));
    let actual_second = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(
        DefId(701),
    )));
    let second_extent = types.intern_index(IndexExpr::Literal(second_static_extent.unwrap_or(2)));
    let static_two = types.intern_index(IndexExpr::Literal(2));
    let shape = |types: &mut TypeTable, first, second| {
        let shape = types.intern_index(IndexExpr::Tuple(vec![first, second]));
        MirType::semantic(types.tensor_with_shape(element, shape))
    };
    let formal = shape(types, formal_extent, static_two);
    let first = shape(types, actual_first, static_two);
    let second = shape(types, actual_second, second_extent);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let text = MirType::semantic(types.primitive(Primitive::String));
    let args = vec![
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: Vec::new(),
        }),
        MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(1)),
            projections: Vec::new(),
        }),
    ];
    let mut statements = Vec::new();
    if guard {
        let carrier = crate::MirShapeExpr::TensorAxis {
            argument: 0,
            axis: 0,
        };
        let repeated = crate::MirShapeExpr::TensorAxis {
            argument: 1,
            axis: relation_axis,
        };
        statements.push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::TensorShapeCheck(crate::MirShapeCheck {
                        relations: vec![crate::MirShapeRelation {
                            left: carrier.clone(),
                            right: repeated,
                        }],
                        size_bindings: vec![crate::MirShapeBinding {
                            parameter: 0,
                            witness: carrier,
                        }],
                    }),
                    args: args.clone(),
                    return_ty: vacuum,
                },
            },
            span: Span::default(),
        });
    }
    if !try_call {
        statements.push(MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(1)),
                args: args.clone(),
            },
            span: Span::default(),
        });
    }
    let caller_terminator = if try_call {
        MirTerminatorKind::TryCall {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(1)),
            args,
            ok_block: MirBlockId(1),
            error_place: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(2)),
                projections: Vec::new(),
            },
            error_block: MirBlockId(2),
        }
    } else {
        MirTerminatorKind::Return(None)
    };
    let mut caller_blocks = vec![MirBlock {
        id: MirBlockId(0),
        statements,
        terminator: MirTerminator {
            kind: caller_terminator,
            span: Span::default(),
        },
        span: Span::default(),
    }];
    let mut caller_locals = vec![
        MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: first,
            mutable: false,
            span: Span::default(),
        },
        MirLocal {
            id: MirLocalId(1),
            name: None,
            ty: second,
            mutable: false,
            span: Span::default(),
        },
    ];
    if try_call {
        caller_locals.push(MirLocal {
            id: MirLocalId(2),
            name: None,
            ty: text,
            mutable: false,
            span: Span::default(),
        });
        for id in [MirBlockId(1), MirBlockId(2)] {
            caller_blocks.push(MirBlock {
                id,
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            });
        }
    }
    let caller = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: caller_locals,
        temps: Vec::new(),
        blocks: caller_blocks,
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![
            MirParam {
                local: MirLocalId(0),
                name: None,
                ty: formal,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
            MirParam {
                local: MirLocalId(1),
                name: None,
                ty: formal,
                mode: MirParamMode::Owned,
                span: Span::default(),
            },
        ],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: vacuum,
        error_ty: try_call.then_some(text),
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    MirProgram {
        functions: vec![caller, callee],
    }
}

#[test]
fn runtime_shape_check_authorizes_only_adjacent_matching_call_axes() {
    let mut types = TypeTable::new();
    let program = runtime_shape_call_program(&mut types, true, 0, None, false);
    assert_eq!(validate(&program, &types).len(), 0);

    let mut types = TypeTable::new();
    let program = runtime_shape_call_program(&mut types, true, 0, None, true);
    assert!(
        validate(&program, &types).is_empty(),
        "TryCall consumes its immediately preceding shape check"
    );

    let mut types = TypeTable::new();
    let program = runtime_shape_call_program(&mut types, false, 0, None, false);
    assert!(
        validate(&program, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch"))
    );

    let mut types = TypeTable::new();
    let program = runtime_shape_call_program(&mut types, true, 1, None, false);
    assert!(
        validate(&program, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch"))
    );

    let mut types = TypeTable::new();
    let program = runtime_shape_call_program(&mut types, true, 0, Some(3), false);
    assert!(
        validate(&program, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch"))
    );

    let mut types = TypeTable::new();
    let mut program = runtime_shape_call_program(&mut types, true, 0, None, false);
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut program.functions[0].blocks[0].statements[0].kind
    else {
        unreachable!();
    };
    call.args.swap(0, 1);
    assert!(
        validate(&program, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch")),
        "a guard for different operands cannot authorize this call"
    );

    let mut types = TypeTable::new();
    let mut program = runtime_shape_call_program(&mut types, true, 0, None, false);
    let block = &mut program.functions[0].blocks[0];
    block.statements.push(block.statements[1].clone());
    assert!(
        validate(&program, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch")),
        "the first call consumes adjacency; a later call needs its own guard"
    );
}

/// Wrap every formal of the callee in a nullable carrier (`T ∪ none x coalesce null`).
fn nullable_formals(types: &mut TypeTable, program: &mut MirProgram) {
    for param in &mut program.functions[1].params {
        param.ty = MirType::semantic(types.intern(Type::Option(param.ty.semantic_id())));
    }
}

#[test]
fn nullable_formal_matches_its_payload_through_the_shape_check() {
    // A present argument is a bare payload: the formal-axis witness reads the payload's
    // axes, exactly as for the bare formal.
    let mut types = TypeTable::new();
    let mut program = runtime_shape_call_program(&mut types, true, 0, None, false);
    nullable_formals(&mut types, &mut program);
    assert_eq!(validate(&program, &types).len(), 0);

    // Nullability alone bridges nothing: without the adjacent check the runtime axis is
    // still refused.
    let mut types = TypeTable::new();
    let mut program = runtime_shape_call_program(&mut types, false, 0, None, false);
    nullable_formals(&mut types, &mut program);
    assert!(
        validate(&program, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch")),
        "a nullable formal without a shape check must still refuse the runtime axis"
    );

    // A guard relating other axes authorizes nothing through the nullable carrier.
    let mut types = TypeTable::new();
    let mut program = runtime_shape_call_program(&mut types, true, 1, None, false);
    nullable_formals(&mut types, &mut program);
    assert!(
        validate(&program, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch")),
        "a nullable formal must not widen the shape check's authorization"
    );
}

#[test]
fn runtime_affine_call_and_return_require_the_matching_derived_witness() {
    let mut types = TypeTable::new();
    let mut program = runtime_shape_call_program(&mut types, true, 0, None, false);
    let first = program.functions[0].locals[0].ty;
    let Type::Tensor(element, shape) = types.get(first.semantic_id()).clone() else {
        unreachable!()
    };
    let IndexExpr::Tuple(mut dims) = types.get_index(shape).clone() else {
        unreachable!()
    };
    dims[0] = types.intern_index(IndexExpr::Affine {
        base: dims[0],
        offset: -1,
    });
    let shape = types.intern_index(IndexExpr::Tuple(dims));
    let affine = MirType::semantic(types.tensor_with_shape(element, shape));
    program.functions[0].locals[0].ty = affine;
    program.functions[0].locals.push(MirLocal {
        id: MirLocalId(2),
        name: None,
        ty: affine,
        mutable: false,
        span: Span::default(),
    });
    let destination = MirPlace {
        base: MirPlaceBase::Local(MirLocalId(2)),
        projections: Vec::new(),
    };
    let MirStatementKind::Call {
        destination: call_destination,
        ..
    } = &mut program.functions[0].blocks[0].statements[1].kind
    else {
        unreachable!()
    };
    *call_destination = Some(destination);
    let formal = program.functions[1].params[0].ty;
    program.functions[1].return_ty = formal;
    program.functions[1].blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: Vec::new(),
        })));
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut program.functions[0].blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.args.push(MirOperand::Constant(MirConstant::Int(4)));
    let MirIntrinsic::TensorShapeCheck(check) = &mut call.intrinsic else {
        unreachable!()
    };
    let witness = crate::MirShapeExpr::ScalarArgument { argument: 2 };
    check.size_bindings[0].witness = witness.clone();
    check.relations.push(crate::MirShapeRelation {
        left: crate::MirShapeExpr::TensorAxis {
            argument: 0,
            axis: 0,
        },
        right: crate::MirShapeExpr::Affine {
            base: Box::new(witness),
            offset: -1,
        },
    });
    assert_eq!(validate(&program, &types).len(), 0);

    let mut unguarded = program.clone();
    unguarded.functions[0].blocks[0].statements.remove(0);
    assert!(
        validate(&unguarded, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch"))
    );

    let mut wrong_destination = program.clone();
    wrong_destination.functions[0].locals[2].ty = wrong_destination.functions[0].locals[1].ty;
    assert!(
        validate(&wrong_destination, &types)
            .iter()
            .any(|message| message.contains("destination type mismatch"))
    );

    let mut wrong_witness = program;
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut wrong_witness.functions[0].blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    call.args.push(MirOperand::Constant(MirConstant::Int(5)));
    let MirIntrinsic::TensorShapeCheck(check) = &mut call.intrinsic else {
        unreachable!()
    };
    check.size_bindings[0].witness = crate::MirShapeExpr::ScalarArgument { argument: 3 };
    assert!(
        validate(&wrong_witness, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch"))
    );
}

#[test]
fn runtime_shape_facts_preserve_two_axes_across_calls_and_returns() {
    let mut types = TypeTable::new();
    let mut program = runtime_shape_call_program(&mut types, true, 0, None, false);
    let element = match types.get(program.functions[0].locals[0].ty.semantic_id()) {
        Type::Tensor(element, _) => *element,
        other => panic!("expected tensor type, got {other:?}"),
    };
    let runtime_axis = |types: &mut TypeTable, parameter, axis| {
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::FunctionParameterAxis {
            parameter,
            axis,
        }))
    };
    let formal_dims = [
        runtime_axis(&mut types, 0, 0),
        runtime_axis(&mut types, 0, 1),
    ];
    let formal_shape = types.intern_index(IndexExpr::Tuple(formal_dims.to_vec()));
    let formal = MirType::semantic(types.tensor_with_shape(element, formal_shape));
    let actual_dims = [
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
            700,
        )))),
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
            702,
        )))),
    ];
    let other_dims = [
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
            701,
        )))),
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
            703,
        )))),
    ];
    let tensor = |types: &mut TypeTable, dims: [radix_types::IndexId; 2]| {
        let shape = types.intern_index(IndexExpr::Tuple(dims.to_vec()));
        MirType::semantic(types.tensor_with_shape(element, shape))
    };
    let first = tensor(&mut types, actual_dims);
    let second = tensor(&mut types, other_dims);
    program.functions[0].locals[0].ty = first;
    program.functions[0].locals[1].ty = second;
    program.functions[0].locals.push(MirLocal {
        id: MirLocalId(2),
        name: None,
        ty: first,
        mutable: false,
        span: Span::default(),
    });
    for param in &mut program.functions[1].params {
        param.ty = formal;
    }
    program.functions[1].return_ty = formal;
    program.functions[1].blocks[0].terminator.kind =
        MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: Vec::new(),
        })));
    let MirStatementKind::Call { destination, .. } =
        &mut program.functions[0].blocks[0].statements[1].kind
    else {
        unreachable!()
    };
    *destination = Some(MirPlace::local(MirLocalId(2)));
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut program.functions[0].blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    let axis_expr = |argument, axis| crate::MirShapeExpr::TensorAxis { argument, axis };
    let axis0 = axis_expr(0, 0);
    let axis1 = axis_expr(0, 1);
    let MirIntrinsic::TensorShapeCheck(check) = &mut call.intrinsic else {
        unreachable!()
    };
    check.size_bindings = vec![
        crate::MirShapeBinding {
            parameter: 0,
            witness: axis0.clone(),
        },
        crate::MirShapeBinding {
            parameter: 0,
            witness: axis1.clone(),
        },
    ];
    check.relations = vec![
        crate::MirShapeRelation {
            left: axis0,
            right: axis_expr(1, 0),
        },
        crate::MirShapeRelation {
            left: axis1,
            right: axis_expr(1, 1),
        },
    ];

    assert_eq!(validate(&program, &types).len(), 0);

    let mut missing_axis_fact = program.clone();
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut missing_axis_fact.functions[0].blocks[0].statements[0].kind
    else {
        unreachable!()
    };
    let MirIntrinsic::TensorShapeCheck(check) = &mut call.intrinsic else {
        unreachable!()
    };
    check.relations.pop();
    assert!(
        validate(&missing_axis_fact, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch")),
        "axis 1 needs its own equality fact"
    );

    let mut wrong_return_axis = program.clone();
    let wrong_axis = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
        704,
    ))));
    let wrong_shape = types.intern_index(IndexExpr::Tuple(vec![actual_dims[0], wrong_axis]));
    wrong_return_axis.functions[0].locals[2].ty =
        MirType::semantic(types.tensor_with_shape(element, wrong_shape));
    assert!(
        validate(&wrong_return_axis, &types)
            .iter()
            .any(|message| message.contains("destination type mismatch")),
        "the return destination must preserve the independently mapped second axis"
    );
}

#[test]
fn dependent_parameter_axes_use_exact_actual_argument_witnesses() {
    for try_call in [false, true] {
        let mut types = TypeTable::new();
        let mut program = runtime_shape_call_program(&mut types, false, 0, None, try_call);
        assert!(
            validate(&program, &types)
                .iter()
                .any(|message| message.contains("call argument type mismatch"))
        );
        program.functions[0].locals[1].ty = program.functions[0].locals[0].ty;
        assert!(
            validate(&program, &types).is_empty(),
            "equal actual axes prove the dependent parameter without a runtime guard"
        );
    }
}

// -----------------------------------------------------------------------
// Call destination with an expression-origin runtime axis
// -----------------------------------------------------------------------

/// Caller `f0` stores the result of `f1(x: tensor<f32, [3]>) -> tensor<f32, [3]>`
/// (a monomorphized affine instance) into a local of `destination_axis`.
fn expression_axis_destination_program(
    types: &mut TypeTable,
    destination_axis: IndexExpr,
) -> MirProgram {
    let element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let three = types.intern_index(IndexExpr::Literal(3));
    let destination_axis = types.intern_index(destination_axis);
    let concrete = MirType::semantic(types.tensor_with_shape(element, three));
    let destination = MirType::semantic(types.tensor_with_shape(element, destination_axis));
    let place = |local: u32| MirPlace {
        base: MirPlaceBase::Local(MirLocalId(local)),
        projections: Vec::new(),
    };
    let local = |id: u32, ty| MirLocal {
        id: MirLocalId(id),
        name: None,
        ty,
        mutable: false,
        span: Span::default(),
    };
    let block = |statements| MirBlock {
        id: MirBlockId(0),
        statements,
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(None),
            span: Span::default(),
        },
        span: Span::default(),
    };
    let function = |id: u32, params, locals, statements, return_ty| MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params,
        locals,
        temps: Vec::new(),
        blocks: vec![block(statements)],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    };
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let caller = function(
        0,
        Vec::new(),
        vec![local(0, concrete), local(1, destination)],
        vec![MirStatement {
            kind: MirStatementKind::Call {
                destination: Some(place(1)),
                callee: MirCallee::Function(MirFunctionId(1)),
                args: vec![MirOperand::Place(place(0))],
            },
            span: Span::default(),
        }],
        vacuum,
    );
    let mut callee = function(
        1,
        vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: concrete,
            mode: MirParamMode::Owned,
            span: Span::default(),
        }],
        vec![local(0, concrete)],
        Vec::new(),
        concrete,
    );
    callee.blocks[0].terminator.kind = MirTerminatorKind::Return(Some(MirOperand::Place(place(0))));
    MirProgram {
        functions: vec![caller, callee],
    }
}

#[test]
fn call_destination_with_expression_axis_accepts_a_concrete_callee_extent() {
    let mut types = TypeTable::new();
    let program = expression_axis_destination_program(
        &mut types,
        IndexExpr::Runtime(RuntimeExtentId::ExpressionAxis {
            expression: 21,
            axis: 0,
        }),
    );
    assert_eq!(validate(&program, &types), Vec::<String>::new());
}

#[test]
fn call_destination_with_other_runtime_or_static_axis_stays_a_mismatch() {
    for axis in [
        IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(700))),
        IndexExpr::Literal(2),
    ] {
        let mut types = TypeTable::new();
        let program = expression_axis_destination_program(&mut types, axis);
        assert_eq!(
            validate(&program, &types),
            vec!["destination type mismatch"]
        );
    }
}

/// A list-indexed element (`list[0]`) is a resolved carrier for a formal
/// `FunctionParameterAxis`: its own element extent answers the dependent
/// axis, and two independent runtime extents still need the guard's equality.
#[test]
fn projected_list_carrier_resolves_its_element_extent_for_a_dependent_formal_axis() {
    fn project_first_argument(types: &mut TypeTable, program: &mut MirProgram) {
        let carrier = program.functions[0].locals[0].ty;
        program.functions[0].locals[0].ty =
            MirType::semantic(types.intern(Type::Array(carrier.semantic_id())));
        let projected = MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![MirProjection::Index(MirOperand::Constant(
                MirConstant::Int(0),
            ))],
        };
        for statement in &mut program.functions[0].blocks[0].statements {
            match &mut statement.kind {
                MirStatementKind::RuntimeCall { call, .. } => {
                    call.args[0] = MirOperand::Place(projected.clone());
                }
                MirStatementKind::Call { args, .. } => {
                    args[0] = MirOperand::Place(projected.clone());
                }
                _ => {}
            }
        }
    }

    let mut types = TypeTable::new();
    let mut program = runtime_shape_call_program(&mut types, true, 0, None, false);
    project_first_argument(&mut types, &mut program);
    assert_eq!(
        validate(&program, &types),
        Vec::<String>::new(),
        "the projected carrier's extent is proven equal to the dependent axis"
    );

    let mut types = TypeTable::new();
    let mut program = runtime_shape_call_program(&mut types, false, 0, None, false);
    project_first_argument(&mut types, &mut program);
    assert!(
        validate(&program, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch")),
        "without the guard, two independent runtime extents stay incompatible"
    );
}

/// A direct call passing one nullable local (`actual` wrapped in `∪ none`) to a
/// callee whose single formal is `formal` wrapped in `∪ none`.
fn nullable_call_program(types: &mut TypeTable, formal: TypeId, actual: TypeId) -> MirProgram {
    let formal = MirType::semantic(types.intern(Type::Option(formal)));
    let actual = MirType::semantic(types.intern(Type::Option(actual)));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: formal,
            mode: MirParamMode::Owned,
            span: Span::default(),
        }],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: Vec::new(),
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
    let caller = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: actual,
            mutable: false,
            span: Span::default(),
        }],
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: None,
                    callee: MirCallee::Function(MirFunctionId(1)),
                    args: vec![MirOperand::Place(MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: Vec::new(),
                    })],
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
    };
    MirProgram {
        functions: vec![caller, callee],
    }
}

/// Ruling 51 at a call boundary: a same-width optional policy integer stores into
/// the plain optional integer formal without a store node, so the acceptance
/// ladder's assignability step must see the whole nullable pair. A peeled
/// payload pair (`saturating<u8>` against `u8`) is not assignable and refused.
#[test]
fn nullable_same_width_policy_integer_argument_is_assignable_at_a_call() {
    let mut types = TypeTable::new();
    let u8 = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let saturating_u8 = types.intern(Type::SaturatingWord(NumericWidth::U8));
    let program = nullable_call_program(&mut types, u8, saturating_u8);
    assert_eq!(
        validate(&program, &types).len(),
        0,
        "saturating<u8> ∪ none stores into u8 ∪ none"
    );

    // A wider plain formal takes the narrower policy payload too: the range fits.
    let mut types = TypeTable::new();
    let u16 = types.sized_numeric(Primitive::Int, NumericWidth::U16);
    let saturating_u8 = types.intern(Type::SaturatingWord(NumericWidth::U8));
    let program = nullable_call_program(&mut types, u16, saturating_u8);
    assert!(
        validate(&program, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch")),
        "the optional store rule is same-width only"
    );

    // A policy payload wider than the formal does not fit.
    let mut types = TypeTable::new();
    let u8 = types.sized_numeric(Primitive::Int, NumericWidth::U8);
    let saturating_u16 = types.intern(Type::SaturatingWord(NumericWidth::U16));
    let program = nullable_call_program(&mut types, u8, saturating_u16);
    assert!(
        validate(&program, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch")),
        "a wider policy payload must be refused"
    );
}
