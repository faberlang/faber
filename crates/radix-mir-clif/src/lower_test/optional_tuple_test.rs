use super::*;

/// A rank-`r` arg reduction returns `tuple<i32, i32> ∪ none`; printing that optional shows
/// `none` or the runtime's tagged payload rendering through the optional display symbol.
#[test]
fn optional_tuple_sink_uses_optional_text_renderer() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let template = interner.intern("§\n");
    let number = ty(&types, Primitive::Int);
    let tuple = types.intern(Type::Tuple(vec![
        number.semantic_id(),
        number.semantic_id(),
    ]));
    let optional_tuple = MirType::semantic(types.option(tuple));
    let vacuum = ty(&types, Primitive::Void);
    let text = ty(&types, Primitive::String);
    let handle = conversation_handle(&mut types);
    let route = interner.intern("consolum:dic");
    let view = directional_view(&mut types, radix_hir::DefId(902));
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![
            local(0, optional_tuple),
            local(1, view),
            local(2, text),
            local(3, handle),
        ],
        temps: Vec::new(),
        statements: [
            console_sink_open(route, handle, view, 3, 1),
            vec![
                runtime_call(
                    MirIntrinsic::FormatString { template },
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                    Some(MirPlace::local(MirLocalId(2))),
                    text,
                ),
                runtime_call(
                    MirIntrinsic::Channel(MirSermoOp::Send),
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                    ],
                    None,
                    vacuum,
                ),
            ],
        ]
        .concat(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };

    let bytes = lower_program(&input).expect("optional tuple display lowers");
    assert!(
        bytes
            .windows(crate::abi::SERMO_SEND.name.len())
            .any(|window| window == crate::abi::SERMO_SEND.name.as_bytes())
    );
    assert!(
        bytes
            .windows(crate::abi::TEXT_FROM_OPT.name.len())
            .any(|window| window == crate::abi::TEXT_FROM_OPT.name.as_bytes()),
        "optional tuple display should import {}",
        crate::abi::TEXT_FROM_OPT.name
    );
}

/// The rank-two arg case's host shape: a plain call returns `tuple<i32, i32> ∪ none`, the
/// entry coalesces it against a tuple fallback, and the plain tuple prints with its own
/// element-typed rendering — the optional display symbol stays out, and the payload read
/// goes through the optional bits bridge.
#[test]
fn host_optional_tuple_result_coalesces_against_a_tuple_fallback() {
    let mut types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let tuple = types.intern(Type::Tuple(vec![
        number.semantic_id(),
        number.semantic_id(),
    ]));
    let plain_tuple = MirType::semantic(tuple);
    let optional_tuple = MirType::semantic(types.option(tuple));
    let vacuum = ty(&types, Primitive::Void);
    let text = ty(&types, Primitive::String);
    let handle = conversation_handle(&mut types);
    let view = directional_view(&mut types, radix_hir::DefId(902));
    let mut interner = Interner::new();
    let route = interner.intern("consolum:dic");
    let template = interner.intern("§\n");

    // The callee answers `none` at the optional-tuple type, as an empty-source arg fold does.
    let mut callee_program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, optional_tuple)],
        temps: Vec::new(),
        statements: vec![MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(0)),
                value: MirValue {
                    id: MirValueId(0),
                    kind: MirValueKind::Option(MirOptionOp::None),
                    ty: optional_tuple,
                    span: sample_span(),
                },
            },
            span: sample_span(),
        }],
        terminator: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
            MirLocalId(0),
        )))),
        return_ty: optional_tuple,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    let mut callee = callee_program.functions.remove(0);
    callee.id = MirFunctionId(1);

    let mut program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![
            local(0, optional_tuple),
            local(1, plain_tuple),
            local(2, view),
            local(3, text),
            local(4, handle),
        ],
        temps: Vec::new(),
        statements: [
            console_sink_open(route, handle, view, 4, 2),
            vec![
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: Some(MirPlace::local(MirLocalId(0))),
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: Vec::new(),
                    },
                    span: sample_span(),
                },
                MirStatement {
                    kind: MirStatementKind::Construct {
                        destination: MirPlace::local(MirLocalId(1)),
                        aggregate: MirAggregate {
                            kind: MirAggregateKind::Tuple,
                            ty: plain_tuple,
                            fields: MirAggregateFields::Ordered(vec![
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    9,
                                ))),
                                MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(
                                    9,
                                ))),
                            ]),
                        },
                    },
                    span: sample_span(),
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Option(MirOptionOp::Coalesce {
                                value: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                fallback: MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            }),
                            ty: plain_tuple,
                            span: sample_span(),
                        },
                    },
                    span: sample_span(),
                },
                runtime_call(
                    MirIntrinsic::FormatString { template },
                    vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                    Some(MirPlace::local(MirLocalId(3))),
                    text,
                ),
                runtime_call(
                    MirIntrinsic::Channel(MirSermoOp::Send),
                    vec![
                        MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        MirOperand::Place(MirPlace::local(MirLocalId(3))),
                    ],
                    None,
                    vacuum,
                ),
            ],
        ]
        .concat(),
        terminator: MirTerminatorKind::Return(None),
        return_ty: vacuum,
        error_ty: None,
        is_async: false,
        is_generator: false,
    });
    program.functions.push(callee);
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &interner,
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };

    let bytes = lower_program(&input)
        .expect("an optional tuple call result coalesces and prints as a plain tuple");
    assert!(
        bytes
            .windows(crate::abi::SERMO_SEND.name.len())
            .any(|window| window == crate::abi::SERMO_SEND.name.as_bytes())
    );
    assert!(
        bytes
            .windows(crate::abi::OPT_BITS_OR.name.len())
            .any(|window| window == crate::abi::OPT_BITS_OR.name.as_bytes()),
        "tuple coalesce should read the optional payload through {}",
        crate::abi::OPT_BITS_OR.name
    );
    assert!(
        !bytes
            .windows(crate::abi::TEXT_FROM_OPT.name.len())
            .any(|window| window == crate::abi::TEXT_FROM_OPT.name.as_bytes()),
        "a coalesced plain tuple prints with element-typed rendering, not {}",
        crate::abi::TEXT_FROM_OPT.name
    );
}

/// The option is transparent for the nested-tuple display guard only: a tuple behind a list,
/// or an optional tuple behind a list, still refuses by name.
#[test]
fn tuple_display_still_refuses_nested_in_a_collection() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let template = interner.intern("§\n");
    let number = ty(&types, Primitive::Int);
    let tuple = types.intern(Type::Tuple(vec![
        number.semantic_id(),
        number.semantic_id(),
    ]));
    let optional_tuple = types.option(tuple);
    let tuple_list = MirType::semantic(types.array(tuple));
    let optional_tuple_list = MirType::semantic(types.array(optional_tuple));
    let vacuum = ty(&types, Primitive::Void);
    let text = ty(&types, Primitive::String);
    let handle = conversation_handle(&mut types);
    let route = interner.intern("consolum:dic");
    let view = directional_view(&mut types, radix_hir::DefId(902));
    for (operand_ty, carrier) in [
        (tuple_list, "tuple list"),
        (optional_tuple_list, "optional tuple list"),
    ] {
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![
                local(0, operand_ty),
                local(1, view),
                local(2, text),
                local(3, handle),
            ],
            temps: Vec::new(),
            statements: [
                console_sink_open(route, handle, view, 3, 1),
                vec![
                    runtime_call(
                        MirIntrinsic::FormatString { template },
                        vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                        Some(MirPlace::local(MirLocalId(2))),
                        text,
                    ),
                    runtime_call(
                        MirIntrinsic::Channel(MirSermoOp::Send),
                        vec![
                            MirOperand::Place(MirPlace::local(MirLocalId(1))),
                            MirOperand::Place(MirPlace::local(MirLocalId(2))),
                        ],
                        None,
                        vacuum,
                    ),
                ],
            ]
            .concat(),
            terminator: MirTerminatorKind::Return(None),
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
        });
        let input = ProgramInput {
            structs: &StructMeta::default(),
            program: &program,
            types: &types,
            interner: &interner,
            entry: Some(MirFunctionId(0)),
            tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
            cli_help: None,
            device: None,
        };
        let error = lower_program(&input).expect_err(&format!("{carrier} display declines"));
        assert_eq!(error.shape, "display of a nested tuple");
        assert_eq!(error.slug, Some("clif_display_of_a_nested_tuple_not_yet"));
    }
}

#[test]
fn device_call_optional_tuple_result_crosses_the_bridge_as_a_boxed_tuple() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let tuple = types.intern(Type::Tuple(vec![integer, integer]));
    let optional_tuple = MirType::semantic(types.option(tuple));
    let program = device_call_program(&types, optional_tuple, optional_tuple);
    let mut route = crate::capability::DeviceRoute::default();
    route.dispatch_targets.insert(MirFunctionId(0));

    let object = lower_device_call(&program, &types, &route)
        .expect("an optional tuple result crosses the bridge as a boxed tuple cell");
    assert!(names(&object, crate::abi::device::DEVICE_CALL.name));
    assert!(names(&object, crate::abi::OPT_SOME.name));
}

#[test]
fn device_call_optional_rank_three_tuple_result_crosses_the_bridge() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let tuple = types.intern(Type::Tuple(vec![integer, integer, integer]));
    let optional_tuple = MirType::semantic(types.option(tuple));
    let program = device_call_program(&types, optional_tuple, optional_tuple);
    let mut route = crate::capability::DeviceRoute::default();
    route.dispatch_targets.insert(MirFunctionId(0));

    let object = lower_device_call(&program, &types, &route)
        .expect("an optional rank-three tuple result crosses the bridge as a boxed tuple cell");
    assert!(names(&object, crate::abi::device::DEVICE_CALL.name));
    assert!(names(&object, crate::abi::OPT_SOME.name));
}

/// The rank-two arg case's host fold shape (`p_hi`/`p_lo`): a plain function's
/// loop carries the `tuple<i32, i32> ∪ none` accumulator across a back edge —
/// `none` at the entry, one `some` wrap of the tuple payload in the body — and
/// returns the optional tuple, as the portable arg fold does.
#[test]
fn loop_carried_optional_tuple_returns_from_a_plain_function() {
    let mut types = TypeTable::new();
    let number = ty(&types, Primitive::Int);
    let boolean = ty(&types, Primitive::Bool);
    let tuple = types.intern(Type::Tuple(vec![
        number.semantic_id(),
        number.semantic_id(),
    ]));
    let plain_tuple = MirType::semantic(tuple);
    let optional_tuple = MirType::semantic(types.option(tuple));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: vec![
                local(0, optional_tuple),
                local(1, plain_tuple),
                local(2, number),
            ],
            temps: vec![MirTemp {
                id: MirTempId(0),
                ty: boolean,
                span: sample_span(),
            }],
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::local(MirLocalId(0)),
                                value: MirValue {
                                    id: MirValueId(0),
                                    kind: MirValueKind::Option(MirOptionOp::None),
                                    ty: optional_tuple,
                                    span: sample_span(),
                                },
                            },
                            span: sample_span(),
                        },
                        MirStatement {
                            kind: MirStatementKind::Construct {
                                destination: MirPlace::local(MirLocalId(1)),
                                aggregate: MirAggregate {
                                    kind: MirAggregateKind::Tuple,
                                    ty: plain_tuple,
                                    fields: MirAggregateFields::Ordered(vec![
                                        MirAggregateItem::Operand(MirOperand::Constant(
                                            MirConstant::Int(0),
                                        )),
                                        MirAggregateItem::Operand(MirOperand::Constant(
                                            MirConstant::Int(0),
                                        )),
                                    ]),
                                },
                            },
                            span: sample_span(),
                        },
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::local(MirLocalId(2)),
                                value: MirValue {
                                    id: MirValueId(1),
                                    kind: MirValueKind::Operand(MirOperand::Constant(
                                        MirConstant::Int(0),
                                    )),
                                    ty: number,
                                    span: sample_span(),
                                },
                            },
                            span: sample_span(),
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(1)),
                        span: sample_span(),
                    },
                    span: sample_span(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(MirTempId(0)),
                            value: MirValue {
                                id: MirValueId(2),
                                kind: MirValueKind::Binary {
                                    op: MirBinOp::Lt,
                                    lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                    rhs: MirOperand::Constant(MirConstant::Int(1)),
                                },
                                ty: boolean,
                                span: sample_span(),
                            },
                        },
                        span: sample_span(),
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Branch {
                            condition: MirOperand::Temp(MirTempId(0)),
                            then_block: MirBlockId(2),
                            else_block: MirBlockId(3),
                        },
                        span: sample_span(),
                    },
                    span: sample_span(),
                },
                MirBlock {
                    id: MirBlockId(2),
                    statements: vec![
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::local(MirLocalId(0)),
                                value: MirValue {
                                    id: MirValueId(3),
                                    kind: MirValueKind::Option(MirOptionOp::Some(
                                        MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                    )),
                                    ty: optional_tuple,
                                    span: sample_span(),
                                },
                            },
                            span: sample_span(),
                        },
                        MirStatement {
                            kind: MirStatementKind::Assign {
                                place: MirPlace::local(MirLocalId(2)),
                                value: MirValue {
                                    id: MirValueId(4),
                                    kind: MirValueKind::Binary {
                                        op: MirBinOp::Add,
                                        lhs: MirOperand::Place(MirPlace::local(MirLocalId(2))),
                                        rhs: MirOperand::Constant(MirConstant::Int(1)),
                                    },
                                    ty: number,
                                    span: sample_span(),
                                },
                            },
                            span: sample_span(),
                        },
                    ],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(1)),
                        span: sample_span(),
                    },
                    span: sample_span(),
                },
                MirBlock {
                    id: MirBlockId(3),
                    statements: Vec::new(),
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Place(MirPlace::local(
                            MirLocalId(0),
                        )))),
                        span: sample_span(),
                    },
                    span: sample_span(),
                },
            ],
            return_ty: optional_tuple,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: sample_span(),
        }],
    };
    let input = ProgramInput {
        structs: &StructMeta::default(),
        program: &program,
        types: &types,
        interner: &Interner::new(),
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };

    let bytes = lower_program(&input)
        .expect("a loop-carried optional tuple accumulator returns like the host arg fold");
    assert!(
        bytes
            .windows(crate::abi::OPT_SOME.name.len())
            .any(|window| window == crate::abi::OPT_SOME.name.as_bytes()),
        "the loop body should wrap its tuple payload through {}",
        crate::abi::OPT_SOME.name
    );
}
