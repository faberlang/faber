use super::*;

fn local(id: u32) -> MirOperand {
    MirOperand::Place(MirPlace::local(MirLocalId(id)))
}

fn assignment(id: u32, kind: MirValueKind, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(id)),
            value: MirValue {
                id: MirValueId(id),
                kind,
                ty,
                span: test_span(),
            },
        },
        span: test_span(),
    }
}

fn constant(id: u32, value: i64, ty: MirType) -> MirStatement {
    assignment(
        id,
        MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(value))),
        ty,
    )
}

/// A loop-carried matmul, plus a recipe before and after the loop. A runtime branch must never
/// silently become one iteration, and repeated writes must not reuse an iteration's buffer ID.
fn range_function(
    types: &mut TypeTable,
    start: i64,
    end: i64,
    step: i64,
    inclusive: bool,
) -> MirFunction {
    let tensor = rank2_tensor_ty(types, [2, 2]);
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    let init = vec![
        collection_statement(MirCollectionOp::TensorMatMul, &[0, 1], 2, tensor),
        constant(3, start, integer),
    ];
    let condition = assignment(
        4,
        MirValueKind::Binary {
            op: if step > 0 {
                if inclusive {
                    MirBinOp::LtEq
                } else {
                    MirBinOp::Lt
                }
            } else if inclusive {
                MirBinOp::GtEq
            } else {
                MirBinOp::Gt
            },
            lhs: local(3),
            rhs: MirOperand::Constant(MirConstant::Int(end)),
        },
        boolean,
    );
    let body = vec![
        collection_statement(MirCollectionOp::TensorMatMul, &[2, 1], 2, tensor),
        assignment(
            3,
            MirValueKind::Binary {
                op: MirBinOp::Add,
                lhs: local(3),
                rhs: MirOperand::Constant(MirConstant::Int(step)),
            },
            integer,
        ),
    ];
    let tail = vec![collection_statement(
        MirCollectionOp::TensorTranspose,
        &[2],
        5,
        tensor,
    )];
    let mut all = init.clone();
    all.push(condition.clone());
    all.extend(body.clone());
    all.extend(tail.clone());
    let mut function = device_function(&[(0, tensor), (1, tensor)], all, Some(5), tensor);
    let span = test_span();
    function.blocks = vec![
        MirBlock {
            id: MirBlockId(0),
            statements: init,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Goto(MirBlockId(1)),
                span,
            },
            span,
        },
        MirBlock {
            id: MirBlockId(1),
            statements: vec![condition],
            terminator: MirTerminator {
                kind: MirTerminatorKind::Branch {
                    condition: local(4),
                    then_block: MirBlockId(2),
                    else_block: MirBlockId(3),
                },
                span,
            },
            span,
        },
        MirBlock {
            id: MirBlockId(2),
            statements: body,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Goto(MirBlockId(1)),
                span,
            },
            span,
        },
        MirBlock {
            id: MirBlockId(3),
            statements: tail,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(Some(local(5))),
                span,
            },
            span,
        },
    ];
    function
}

#[test]
fn device_function_range_control_flow_decomposes() {
    for (start, end, step, inclusive, trips) in [
        (0, 3, 1, false, 3),
        (3, 0, -1, false, 3),
        (0, 2, 1, true, 3),
        (0, 0, 1, false, 0),
        (0, 0, 1, true, 1),
    ] {
        let mut types = TypeTable::new();
        let function = range_function(&mut types, start, end, step, inclusive);
        let decomposition =
            decompose_kernel_function(&function, &MirValidationContext::new(&types))
                .expect("bounded recipe loop decomposes");
        assert_eq!(decomposition.subchains.len(), trips + 2);
        let expanded = decomposition.source_function(&function);
        assert_eq!(expanded.blocks.len(), 1);
        let mut outputs = BTreeSet::new();
        for (index, subchain) in decomposition.subchains.iter().enumerate() {
            assert_eq!(
                subchain.consumes,
                if index == 0 { vec![] } else { vec![index - 1] }
            );
            assert!(
                outputs.insert(
                    subchain
                        .produced
                        .expect("each recipe has a distinct output")
                )
            );
            let synthetic = decomposition.subchain_function(&function, index, &types);
            assert_eq!(synthetic.blocks.len(), 1);
            if index > 0 {
                assert!(synthetic.params.iter().any(|param| {
                    Some(param.local) == decomposition.subchains[index - 1].produced
                }));
            }
        }
        assert_eq!(function.blocks.len(), 4, "the source is not mutated");
    }
}

fn assert_range_refusal(error: &PlanMappingError, reason: &str) {
    assert!(
        error.args.iter().any(|(key, value)| {
            *key == "issue" && value == "kernel_range_control_flow_unsupported"
        }),
        "{error:?}"
    );
    assert!(
        error
            .args
            .iter()
            .any(|(key, value)| { *key == "reason" && value == reason }),
        "{error:?}"
    );
}

#[test]
fn device_function_range_control_flow_runtime_condition_is_refused() {
    let mut types = TypeTable::new();
    let mut function = range_function(&mut types, 0, 3, 1, false);
    let boolean = MirType::semantic(types.primitive(Primitive::Bool));
    function.params.push(MirParam {
        local: MirLocalId(6),
        name: None,
        ty: boolean,
        mode: MirParamMode::Owned,
        span: test_span(),
    });
    let MirTerminatorKind::Branch { condition, .. } = &mut function.blocks[1].terminator.kind
    else {
        unreachable!()
    };
    *condition = local(6);
    let error =
        decompose_kernel_function(&function, &MirValidationContext::new(&types)).unwrap_err();
    assert_range_refusal(&error, "runtime_condition");
}

#[test]
fn device_function_range_control_flow_expansion_is_bounded() {
    let mut types = TypeTable::new();
    let function = range_function(&mut types, 0, 10000, 1, false);
    let error =
        decompose_kernel_function(&function, &MirValidationContext::new(&types)).unwrap_err();
    assert_range_refusal(&error, "expansion_limit");
    assert!(
        error
            .args
            .iter()
            .any(|(key, value)| { *key == "limit" && value == "4096" }),
        "{error:?}"
    );
}

#[test]
fn device_function_range_control_flow_promotes_recipe_temps() {
    let mut types = TypeTable::new();
    let mut function = range_function(&mut types, 0, 3, 1, false);
    let tensor = function.return_ty;
    function.temps.push(MirTemp {
        id: MirTempId(0),
        ty: tensor,
        span: test_span(),
    });
    let MirStatementKind::RuntimeCall { destination, .. } =
        &mut function.blocks[2].statements[0].kind
    else {
        unreachable!()
    };
    *destination = Some(MirPlace::temp(MirTempId(0)));
    function.blocks[2].statements.insert(
        1,
        assignment(
            2,
            MirValueKind::Operand(MirOperand::Temp(MirTempId(0))),
            tensor,
        ),
    );
    let validation = MirValidationContext::new(&types);
    let decomposition =
        decompose_kernel_function(&function, &validation).expect("temp-backed recipes expand");
    assert_eq!(decomposition.subchains.len(), 5);
    let expanded = decomposition.source_function(&function);
    assert_eq!(expanded.temps.len(), 0);
    for statement in &expanded.blocks[0].statements {
        assert!(radix_mir::read_analysis::statement_destination(statement).is_some());
    }
    ValidatedMir::new(
        MirProgram {
            functions: vec![expanded.clone()],
        },
        validation,
    )
    .expect("the expanded snapshot is well-formed MIR");
}

#[test]
fn device_function_range_control_flow_zero_trip_returns_input() {
    let mut types = TypeTable::new();
    let mut function = range_function(&mut types, 0, 0, 1, false);
    function.blocks[0].statements.remove(0);
    function.blocks[3].statements.clear();
    function.blocks[3].terminator.kind = MirTerminatorKind::Return(Some(local(0)));
    let decomposition = decompose_kernel_function(&function, &MirValidationContext::new(&types))
        .expect("a zero-trip loop still returns the input value");
    assert_eq!(decomposition.subchains.len(), 1);
    assert!(matches!(
        decomposition.subchains[0].plan,
        CollectionKernelPlan::Elementwise
    ));
    let synthetic = decomposition.subchain_function(&function, 0, &types);
    assert_eq!(synthetic.params.len(), 1);
    assert_eq!(synthetic.params[0].local, MirLocalId(0));
    assert!(
        !synthetic.blocks[0].statements.is_empty(),
        "the copy is materialized"
    );
}

#[test]
fn device_function_range_control_flow_parameter_mutation_is_refused() {
    let mut types = TypeTable::new();
    let mut function = range_function(&mut types, 0, 3, 1, false);
    let MirStatementKind::RuntimeCall { destination, .. } =
        &mut function.blocks[2].statements[0].kind
    else {
        unreachable!()
    };
    *destination = Some(MirPlace::local(MirLocalId(0)));
    let error =
        decompose_kernel_function(&function, &MirValidationContext::new(&types)).unwrap_err();
    assert_range_refusal(&error, "parameter_or_projected_mutation");
}

#[test]
fn device_function_range_control_flow_composes_permutations() {
    let mut types = TypeTable::new();
    let mut function = range_function(&mut types, 0, 2, 1, false);
    let MirStatementKind::RuntimeCall { call, .. } = &mut function.blocks[2].statements[0].kind
    else {
        unreachable!()
    };
    call.intrinsic =
        MirIntrinsic::TensorPermute(radix_mir::MirTensorPermute::from_usizes(&[1, 0]).unwrap());
    call.args = vec![local(2)];
    let validation = MirValidationContext::new(&types);
    let decomposition = decompose_kernel_function(&function, &validation).unwrap();
    let expanded = decomposition.source_function(&function);
    ValidatedMir::new(
        MirProgram {
            functions: vec![expanded.clone()],
        },
        validation,
    )
    .unwrap();
    let plans: Vec<_> = decomposition
        .subchains
        .iter()
        .filter_map(|subchain| match &subchain.plan {
            CollectionKernelPlan::Permute(plan) => Some(plan),
            _ => None,
        })
        .collect();
    assert_eq!(plans.len(), 1);
    assert_eq!(plans[0].dims, [2, 2]);
    assert_eq!(plans[0].map, [0, 1]);
}
