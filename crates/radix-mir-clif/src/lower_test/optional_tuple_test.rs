use super::*;

/// A rank-`r` arg reduction returns `tuple<i32, i32> ∪ none`; printing that optional shows
/// `none` or the runtime's tagged payload rendering through the optional display symbol.
#[test]
fn optional_tuple_print_lowers_through_print_opt() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let number = ty(&types, Primitive::Int);
    let tuple = types.intern(Type::Tuple(vec![
        number.semantic_id(),
        number.semantic_id(),
    ]));
    let optional_tuple = MirType::semantic(types.option(tuple));
    let vacuum = ty(&types, Primitive::Void);
    let program = single_function(FunctionShape {
        params: Vec::new(),
        locals: vec![local(0, optional_tuple)],
        temps: Vec::new(),
        statements: vec![runtime_call(
            MirIntrinsic::Diagnostic(MirDiagnosticKind::Print),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            None,
            vacuum,
        )],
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
            .windows(crate::abi::PRINT_OPT.name.len())
            .any(|window| window == crate::abi::PRINT_OPT.name.as_bytes()),
        "optional tuple display should import {}",
        crate::abi::PRINT_OPT.name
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
        locals: vec![local(0, optional_tuple), local(1, plain_tuple)],
        temps: Vec::new(),
        statements: vec![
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
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(9))),
                            MirAggregateItem::Operand(MirOperand::Constant(MirConstant::Int(9))),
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
                MirIntrinsic::Diagnostic(MirDiagnosticKind::Print),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
                None,
                vacuum,
            ),
        ],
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
        interner: &Interner::new(),
        entry: Some(MirFunctionId(0)),
        tokens: ["true", "false", "none", "tuple"].map(str::to_owned),
        cli_help: None,
        device: None,
    };

    let bytes = lower_program(&input)
        .expect("an optional tuple call result coalesces and prints as a plain tuple");
    assert!(
        bytes
            .windows(crate::abi::OPT_BITS_OR.name.len())
            .any(|window| window == crate::abi::OPT_BITS_OR.name.as_bytes()),
        "tuple coalesce should read the optional payload through {}",
        crate::abi::OPT_BITS_OR.name
    );
    assert!(
        !bytes
            .windows(crate::abi::PRINT_OPT.name.len())
            .any(|window| window == crate::abi::PRINT_OPT.name.as_bytes()),
        "a coalesced plain tuple prints with element-typed rendering, not {}",
        crate::abi::PRINT_OPT.name
    );
}

/// The option is transparent for the nested-tuple display guard only: a tuple behind a list,
/// or an optional tuple behind a list, still refuses by name.
#[test]
fn tuple_display_still_refuses_nested_in_a_collection() {
    let mut types = TypeTable::new();
    let interner = Interner::new();
    let number = ty(&types, Primitive::Int);
    let tuple = types.intern(Type::Tuple(vec![
        number.semantic_id(),
        number.semantic_id(),
    ]));
    let optional_tuple = types.option(tuple);
    let tuple_list = MirType::semantic(types.array(tuple));
    let optional_tuple_list = MirType::semantic(types.array(optional_tuple));
    let vacuum = ty(&types, Primitive::Void);
    for (operand_ty, carrier) in [
        (tuple_list, "tuple list"),
        (optional_tuple_list, "optional tuple list"),
    ] {
        let program = single_function(FunctionShape {
            params: Vec::new(),
            locals: vec![local(0, operand_ty)],
            temps: Vec::new(),
            statements: vec![runtime_call(
                MirIntrinsic::Diagnostic(MirDiagnosticKind::Print),
                vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                None,
                vacuum,
            )],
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
