use super::*;

// -----------------------------------------------------------------------
// F-027 – non-function Value callee unchecked
// -----------------------------------------------------------------------

/// Calling a Value whose type is not a function must produce an error.
#[test]
fn value_callee_not_callable_rejected() {
    let types = TypeTable::new();
    let number = types.primitive(Primitive::Int);
    let number_mty = MirType::semantic(number);
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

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
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Value(MirOperand::Place(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![],
                        })),
                        args: vec![],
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
        errors.iter().any(|e| e.contains("not callable")),
        "expected 'not callable' error for Value callee, got: {errors:?}"
    );
}

/// The lowering shape for a stepped-cursor settle: the cursor-stream temp was
/// retyped to its array type (`mark_stepped_cursor_stream`) and is invoked
/// with no arguments as a `TryCall`. The cursor runtime carries the failable
/// contract, so no signature exists for the callee.
fn array_value_callee_fixture(types: &mut TypeTable, try_call: bool) -> MirProgram {
    let element = types.primitive(Primitive::Int);
    let array = MirType::semantic(types.array(element));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let text = MirType::semantic(types.primitive(Primitive::String));
    let cursor = || MirCallee::Value(MirOperand::Temp(crate::MirTempId(0)));
    let mut blocks = vec![MirBlock {
        id: MirBlockId(0),
        statements: if try_call {
            Vec::new()
        } else {
            vec![MirStatement {
                kind: MirStatementKind::Call {
                    destination: None,
                    callee: cursor(),
                    args: vec![],
                },
                span: Span::default(),
            }]
        },
        terminator: MirTerminator {
            kind: if try_call {
                MirTerminatorKind::TryCall {
                    destination: Some(MirPlace::temp(crate::MirTempId(1))),
                    callee: cursor(),
                    args: vec![],
                    ok_block: MirBlockId(1),
                    error_place: MirPlace {
                        base: MirPlaceBase::Local(MirLocalId(0)),
                        projections: Vec::new(),
                    },
                    error_block: MirBlockId(2),
                }
            } else {
                MirTerminatorKind::Return(None)
            },
            span: Span::default(),
        },
        span: Span::default(),
    }];
    if try_call {
        for id in [MirBlockId(1), MirBlockId(2)] {
            blocks.push(MirBlock {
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
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: vacuum,
                name: None,
                mutable: false,
                span: Span::default(),
            }],
            temps: vec![
                crate::MirTemp {
                    id: crate::MirTempId(0),
                    ty: array,
                    span: Span::default(),
                },
                crate::MirTemp {
                    id: crate::MirTempId(1),
                    ty: vacuum,
                    span: Span::default(),
                },
            ],
            blocks,
            return_ty: vacuum,
            error_ty: Some(text),
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

/// The array-typed cursor temp settles through `TryCall` without a signature;
/// the error place only has to be a valid place.
#[test]
fn try_call_on_array_value_callee_is_accepted_as_cursor_settle() {
    let mut types = TypeTable::new();
    let program = array_value_callee_fixture(&mut types, true);
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "expected cursor-settle TryCall acceptance, got: {errors:?}"
    );
}

/// Only the cursor-settle `TryCall` shape is exempt: a plain `Call` on the
/// same array value is still not callable.
#[test]
fn plain_call_on_array_value_callee_is_still_rejected() {
    let mut types = TypeTable::new();
    let program = array_value_callee_fixture(&mut types, false);
    let errors = validate(&program, &types);
    assert!(
        errors.iter().any(|e| e.contains("not callable")),
        "expected 'not callable' error for array Value callee, got: {errors:?}"
    );
}

// -----------------------------------------------------------------------
// Applied (instantiated generic class) receiver for a Struct `self`
// -----------------------------------------------------------------------

/// `caller` holds a value of type `receiver` and calls `callee(self: Struct(def))`.
fn applied_receiver_call_program(types: &mut TypeTable, base_def: DefId) -> MirProgram {
    let class_def = DefId(1);
    let struct_ty = types.intern(Type::Struct(class_def));
    let base = types.intern(Type::Struct(base_def));
    let size = types.intern_index(IndexExpr::Literal(3));
    let applied = types.intern(Type::Applied(base, vec![AppliedArg::Size(size)]));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let block = |statements| MirBlock {
        id: MirBlockId(0),
        statements,
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(None),
            span: Span::default(),
        },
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
            ty: MirType::semantic(applied),
            mutable: false,
            span: Span::default(),
        }],
        temps: Vec::new(),
        blocks: vec![block(vec![MirStatement {
            kind: MirStatementKind::Call {
                destination: None,
                callee: MirCallee::Function(MirFunctionId(1)),
                args: vec![MirOperand::Place(MirPlace {
                    base: MirPlaceBase::Local(MirLocalId(0)),
                    projections: Vec::new(),
                })],
            },
            span: Span::default(),
        }])],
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
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: MirType::semantic(struct_ty),
            mode: MirParamMode::Owned,
            span: Span::default(),
        }],
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![block(Vec::new())],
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

#[test]
fn applied_receiver_of_the_same_class_satisfies_a_struct_self_parameter() {
    let mut types = TypeTable::new();
    let program = applied_receiver_call_program(&mut types, DefId(1));
    assert_eq!(validate(&program, &types).len(), 0);

    let mut types = TypeTable::new();
    let program = applied_receiver_call_program(&mut types, DefId(2));
    assert!(
        validate(&program, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch")),
        "an Applied receiver of a different class is still a mismatch"
    );
}

// -----------------------------------------------------------------------
// Context rehoming keeps contract conformance
// -----------------------------------------------------------------------

#[test]
fn with_types_carries_struct_contracts() {
    let types = TypeTable::new();
    let mut context = MirValidationContext::new(&types);
    let mut contracts = handroll::FxHashSet::default();
    contracts.insert(DefId(2));
    context.struct_contracts.insert(DefId(3), contracts);

    let rehomed_types = types.clone();
    let rehomed = context.with_types(&rehomed_types);

    assert_eq!(rehomed.struct_contracts, context.struct_contracts);
}

// -----------------------------------------------------------------------
// Ruling 2026-10-15 – matrix receivers on the tensor coordinate ops
// -----------------------------------------------------------------------

/// A `matrix<f32, [2, 2]>` receiver behind a mutable access marker on `TensorGet` (return
/// `Option<f32>`) and `TensorSet` (return `vacuum`) validates. Coordinate access must classify the
/// underlying matrix rather than rejecting its transparent reference wrapper.
#[test]
fn matrix_receiver_coordinate_get_and_set_validate_through_mutable_alias() {
    let mut types = TypeTable::new();
    let f32_element = types.sized_numeric(Primitive::Float, NumericWidth::F32);
    let rows = types.intern_index(IndexExpr::Literal(2));
    let columns = types.intern_index(IndexExpr::Literal(2));
    let shape = types.intern_index(IndexExpr::Tuple(vec![rows, columns]));
    let matrix = types.matrix_with_shape(f32_element, shape);
    let matrix_ref = MirType::semantic(types.reference(SemanticMutability::Mutable, matrix));
    let index = MirType::semantic(types.array(types.primitive(Primitive::Int)));
    let optional = MirType::semantic(types.option(f32_element));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let receiver = MirOperand::Place(MirPlace::local(MirLocalId(0)));
    let coordinates = MirOperand::Place(MirPlace::local(MirLocalId(1)));
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    name: None,
                    ty: matrix_ref,
                    mutable: true,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    name: None,
                    ty: index,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![crate::MirTemp {
                id: crate::MirTempId(0),
                ty: optional,
                span: Span::default(),
            }],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::temp(crate::MirTempId(0))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorGet),
                                args: vec![receiver.clone(), coordinates.clone()],
                                return_ty: optional,
                            },
                        },
                        span: Span::default(),
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(MirCollectionOp::TensorSet),
                                args: vec![
                                    receiver,
                                    coordinates,
                                    MirOperand::Constant(MirConstant::Float(1.0)),
                                ],
                                return_ty: vacuum,
                            },
                        },
                        span: Span::default(),
                    },
                ],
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
        errors.is_empty(),
        "a matrix receiver must admit the tensor coordinate read/write, got: {errors:?}"
    );
}

// -----------------------------------------------------------------------
// Optional-chain call links
// -----------------------------------------------------------------------

/// Build a one-function program whose block assigns an optional chain call to
/// a result local: `result ← base?.call(args)`.
fn option_chain_call_program(
    types: &mut TypeTable,
    base_ty: MirType,
    result_ty: MirType,
    callee: MirCallee,
    args: Vec<MirOperand>,
) -> MirProgram {
    MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![
                MirLocal {
                    id: MirLocalId(0),
                    ty: base_ty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: result_ty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(0),
                            ty: result_ty,
                            kind: MirValueKind::Option(MirOptionOp::Chain {
                                base: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                link: MirOptionChainLink::Call { callee, args },
                            }),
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

/// `?.` on an `(int) → int` value must unwrap the option before resolving the
/// callee's signature; the old path looked the signature up on `Option<Func>`
/// and reported "value callee is not callable".
#[test]
fn option_chain_call_value_callee_unwraps_option() {
    let mut types = TypeTable::new();
    let int = types.primitive(Primitive::Int);
    let fn_ty = types.intern(Type::Func(FuncSig {
        type_params: Vec::new(),
        params: vec![ParamType {
            ty: int,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: int,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let option_fn = MirType::semantic(types.option(fn_ty));
    let option_int = MirType::semantic(types.option(int));
    let program = option_chain_call_program(
        &mut types,
        option_fn,
        option_int,
        MirCallee::Value(MirOperand::Place(MirPlace::local(MirLocalId(0)))),
        vec![MirOperand::Constant(MirConstant::Int(5))],
    );
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "an optional function value must be callable through ?, got: {errors:?}"
    );
}

/// A method called through `?.` receives the chain base as argument 0 (the
/// runner passes `args` verbatim), so the self-first MIR signature is checked
/// whole: receiver plus the remaining arguments.
#[test]
fn option_chain_call_method_callee_counts_receiver_argument() {
    let mut types = TypeTable::new();
    let string = types.primitive(Primitive::String);
    let int = types.primitive(Primitive::Int);
    let option_string = MirType::semantic(types.option(string));
    let option_int = MirType::semantic(types.option(int));
    let program = option_chain_call_program(
        &mut types,
        option_string,
        option_int,
        MirCallee::definition(DefId(7)),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Constant(MirConstant::Int(5)),
        ],
    );
    let mut context = MirValidationContext::new(&types);
    context.functions.insert(
        DefId(7),
        MirFunctionSignature {
            params: vec![
                MirParamSignature {
                    ty: MirType::semantic(string),
                    optional: false,
                },
                MirParamSignature {
                    ty: MirType::semantic(int),
                    optional: false,
                },
            ],
            return_ty: MirType::semantic(int),
            error_ty: None,
        },
    );
    context.method_defs.insert(DefId(7));
    let errors = validate_with(&program, &context);
    assert!(
        errors.is_empty(),
        "a method called through ? must accept the chain base as its receiver argument, got: {errors:?}"
    );
}

/// Arity is still checked: with the receiver but no further argument the
/// remaining `int` parameter is required.
#[test]
fn option_chain_call_method_callee_arity_still_checked() {
    let mut types = TypeTable::new();
    let string = types.primitive(Primitive::String);
    let int = types.primitive(Primitive::Int);
    let option_string = MirType::semantic(types.option(string));
    let option_int = MirType::semantic(types.option(int));
    let program = option_chain_call_program(
        &mut types,
        option_string,
        option_int,
        MirCallee::definition(DefId(7)),
        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
    );
    let mut context = MirValidationContext::new(&types);
    context.functions.insert(
        DefId(7),
        MirFunctionSignature {
            params: vec![
                MirParamSignature {
                    ty: MirType::semantic(string),
                    optional: false,
                },
                MirParamSignature {
                    ty: MirType::semantic(int),
                    optional: false,
                },
            ],
            return_ty: MirType::semantic(int),
            error_ty: None,
        },
    );
    context.method_defs.insert(DefId(7));
    let errors = validate_with(&program, &context);
    assert!(
        errors
            .iter()
            .any(|error| error.contains("call argument count mismatch")),
        "a method call through ? must still require its non-receiver arguments, got: {errors:?}"
    );
}

#[test]
fn definition_callee_accepts_immutable_ref_payload_arguments() {
    let mut types = TypeTable::new();
    let string = types.primitive(Primitive::String);
    let int = types.primitive(Primitive::Int);
    let ref_string = types.reference(SemanticMutability::Immutable, string);
    let option_string = MirType::semantic(types.option(string));
    let option_int = MirType::semantic(types.option(int));
    let mut program = option_chain_call_program(
        &mut types,
        option_string,
        option_int,
        MirCallee::definition(DefId(7)),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Place(MirPlace::local(MirLocalId(2))),
        ],
    );
    program.functions[0].locals.push(MirLocal {
        id: MirLocalId(2),
        ty: MirType::semantic(string),
        name: None,
        mutable: false,
        span: Span::default(),
    });
    let mut context = MirValidationContext::new(&types);
    context.functions.insert(
        DefId(7),
        MirFunctionSignature {
            params: vec![
                MirParamSignature {
                    ty: MirType::semantic(string),
                    optional: false,
                },
                MirParamSignature {
                    ty: MirType::semantic(ref_string),
                    optional: false,
                },
            ],
            return_ty: MirType::semantic(int),
            error_ty: None,
        },
    );
    context.method_defs.insert(DefId(7));

    let errors = validate_with(&program, &context);
    assert!(
        errors.is_empty(),
        "the MIR call ABI carries immutable access in the parameter mode and accepts the payload place, got: {errors:?}"
    );
}

/// Build a caller passing one size-generic class argument to a callee whose
/// formal is `formal_base` applied to `formal_size`. The caller's argument is
/// the same-shaped application over `actual_size`.
fn applied_class_call_program(
    types: &mut TypeTable,
    formal_base: DefId,
    formal_size: IndexId,
    actual_size: IndexId,
) -> MirProgram {
    let nominal = types.intern(Type::Struct(DefId(10)));
    let formal_nominal = types.intern(Type::Struct(formal_base));
    let applied = |types: &mut TypeTable, nominal: TypeId, size: IndexId| {
        MirType::semantic(types.intern(Type::Applied(nominal, vec![AppliedArg::Size(size)])))
    };
    let actual = actual_size;
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let caller = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: Vec::new(),
        locals: vec![MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: applied(types, nominal, actual),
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
    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(0),
            name: None,
            ty: applied(types, formal_nominal, formal_size),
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
    MirProgram {
        functions: vec![caller, callee],
    }
}

#[test]
fn applied_field_axis_formal_bridges_the_aggregate_argument() {
    let field_axis = |types: &mut TypeTable, parameter: u32| {
        types.intern_index(IndexExpr::Runtime(
            RuntimeExtentId::FunctionParameterFieldAxis {
                parameter,
                fields: vec![Symbol(9)],
                axis: 1,
            },
        ))
    };
    let runtime_size = |types: &mut TypeTable| {
        types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
            700,
        ))))
    };

    // The formal's applied size names this argument's own field axis: the
    // callee resolves the size from the aggregate it receives, so a runtime
    // caller index is accepted without static equality.
    let mut types = TypeTable::new();
    let formal = field_axis(&mut types, 0);
    let actual = runtime_size(&mut types);
    let program = applied_class_call_program(&mut types, DefId(10), formal, actual);
    assert_eq!(validate(&program, &types).len(), 0);

    // A statically sized aggregate is bridged the same way.
    let mut types = TypeTable::new();
    let formal = field_axis(&mut types, 0);
    let literal = types.intern_index(IndexExpr::Literal(4));
    let program = applied_class_call_program(&mut types, DefId(10), formal, literal);
    assert_eq!(validate(&program, &types).len(), 0);

    // A field axis of another parameter has no by-construction bridge.
    let mut types = TypeTable::new();
    let formal = field_axis(&mut types, 1);
    let actual = runtime_size(&mut types);
    let program = applied_class_call_program(&mut types, DefId(10), formal, actual);
    assert!(
        validate(&program, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch"))
    );

    // A non-field-axis formal size stays with the ordinary equality check.
    let mut types = TypeTable::new();
    let formal = types.intern_index(IndexExpr::Runtime(RuntimeExtentId::ScalarBinding(DefId(
        701,
    ))));
    let actual = runtime_size(&mut types);
    let program = applied_class_call_program(&mut types, DefId(10), formal, actual);
    assert!(
        validate(&program, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch"))
    );

    // A different class base never bridges, field axis or not.
    let mut types = TypeTable::new();
    let formal = field_axis(&mut types, 0);
    let actual = runtime_size(&mut types);
    let program = applied_class_call_program(&mut types, DefId(11), formal, actual);
    assert!(
        validate(&program, &types)
            .iter()
            .any(|message| message.contains("call argument type mismatch"))
    );
}
