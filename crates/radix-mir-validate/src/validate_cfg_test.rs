use super::*;

// -----------------------------------------------------------------------
// validation step 1 — CFG reachability + termination invariants (PRP-021)
// -----------------------------------------------------------------------

#[test]
fn rejects_function_with_no_blocks() {
    let types = TypeTable::new();
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![], // empty — no entry block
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
        errors.iter().any(|e| e.contains("no entry block")),
        "expected 'no entry block' error, got: {errors:?}"
    );
}

#[test]
fn rejects_orphan_block_not_reachable_from_entry() {
    let types = TypeTable::new();
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                // Block 1 is dead code — no terminator references it, so
                // it is not flagged as unreachable (the lowerer creates
                // dead blocks during lowering).
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(2)),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                // Block 2 is referenced by block 1 but not reachable from
                // entry block 0 — a genuine orphan.
                MirBlock {
                    id: MirBlockId(2),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
            ],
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
            .any(|e| e.contains("not reachable from entry")),
        "expected 'not reachable from entry' error, got: {errors:?}"
    );
}

#[test]
fn accepts_explicit_conversion_recovery_cfg_edge() {
    let types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![
                crate::MirTemp {
                    id: crate::MirTempId(0),
                    ty: int_ty,
                    span: Span::default(),
                },
                crate::MirTemp {
                    id: crate::MirTempId(1),
                    ty: int_ty,
                    span: Span::default(),
                },
            ],
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: Some(MirPlace::temp(crate::MirTempId(0))),
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(crate::MirConversion {
                                    store: None,
                                    flavor: crate::MirConversionFlavor::Runtime,
                                    source_ty: int_ty,
                                    target_ty: int_ty,
                                    params: vec![],
                                    recovery: Some(MirOperand::Temp(crate::MirTempId(1))),
                                    recovery_block: Some(MirBlockId(1)),
                                    struct_defaults: vec![],
                                }),
                                args: vec![MirOperand::Constant(MirConstant::Int(42))],
                                return_ty: int_ty,
                            },
                        },
                        span: Span::default(),
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(2)),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::temp(crate::MirTempId(1)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Operand(MirOperand::Constant(
                                    MirConstant::Int(7),
                                )),
                                ty: int_ty,
                                span: Span::default(),
                            },
                        },
                        span: Span::default(),
                    }],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(2)),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(2),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(Some(MirOperand::Temp(crate::MirTempId(
                            0,
                        )))),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
            ],
            return_ty: int_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };

    assert_eq!(
        crate::visit::block_successors(&program.functions[0].blocks[0]),
        vec![MirBlockId(1), MirBlockId(2)],
        "the conversion failure successor is an explicit block edge"
    );
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "expected valid recovery CFG edge, got: {errors:?}"
    );

    let mut invalid = program;
    let MirStatementKind::RuntimeCall { call, .. } =
        &mut invalid.functions[0].blocks[0].statements[0].kind
    else {
        unreachable!();
    };
    let MirIntrinsic::Convert(conversion) = &mut call.intrinsic else {
        unreachable!();
    };
    conversion.recovery_block = Some(MirBlockId(99));
    let errors = validate(&invalid, &types);
    assert!(
        errors
            .iter()
            .any(|error| error.contains("block bb99 does not exist")),
        "a missing failure successor must be rejected, got: {errors:?}"
    );
}

/// Build a runtime `convert` lowering a flat `list<f64>` to
/// `tensor<f64, [2, 8]>`, with an optional `⊥` recovery operand.
fn list_to_tensor_convert_program(recovery: Option<MirOperand>) -> (TypeTable, MirProgram) {
    let mut types = TypeTable::new();
    let f64_id = types.primitive(Primitive::Float);
    let list_ty = MirType::semantic(types.array(f64_id));
    let vacuum_ty = MirType::semantic(types.primitive(Primitive::Void));
    let tensor_ty = MirType::semantic(tensor_type(&mut types, Primitive::Float, &[2, 8]));

    let mut temps = vec![
        crate::MirTemp {
            id: crate::MirTempId(0),
            ty: tensor_ty,
            span: Span::default(),
        },
        crate::MirTemp {
            id: crate::MirTempId(1),
            ty: list_ty,
            span: Span::default(),
        },
    ];
    if recovery.is_some() {
        temps.push(crate::MirTemp {
            id: crate::MirTempId(2),
            ty: tensor_ty,
            span: Span::default(),
        });
    }

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps,
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace::temp(crate::MirTempId(0))),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Convert(crate::MirConversion {
                                store: None,
                                flavor: crate::MirConversionFlavor::Runtime,
                                source_ty: list_ty,
                                target_ty: tensor_ty,
                                params: vec![],
                                recovery,
                                recovery_block: None,
                                struct_defaults: vec![],
                            }),
                            args: vec![MirOperand::Temp(crate::MirTempId(1))],
                            return_ty: tensor_ty,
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
            return_ty: vacuum_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    (types, program)
}

#[test]
fn recovered_list_to_tensor_conversion_validates() {
    let (types, program) =
        list_to_tensor_convert_program(Some(MirOperand::Temp(crate::MirTempId(2))));
    let errors = validate(&program, &types);
    assert!(
        errors.is_empty(),
        "a recovered lista ↦ tensor conversio may ride the runtime convert — \
         tensor_from_flat has no failure channel, got: {errors:?}"
    );
}

#[test]
fn unrecovered_list_to_tensor_conversion_rejected() {
    let (types, program) = list_to_tensor_convert_program(None);
    let errors = validate(&program, &types);
    assert!(
        errors
            .iter()
            .any(|e| e.contains("must lower to tensor_from_flat")),
        "expected the recovery-free lista ↦ tensor route rejection, got: {errors:?}"
    );
}

#[test]
fn rejects_function_with_only_goto_cycle() {
    let types = TypeTable::new();
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(1)),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Goto(MirBlockId(0)),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
            ],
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
            .any(|e| e.contains("does not reach a terminator")),
        "expected 'does not reach a terminator' error, got: {errors:?}"
    );
}

// -----------------------------------------------------------------------
// F-080 – switch cases untyped (empty / duplicate unchecked)
// -----------------------------------------------------------------------

/// Switch with an empty cases vector must be rejected.
#[test]
fn switch_empty_cases_rejected() {
    let types = TypeTable::new();
    let bivalens_mty = MirType::semantic(types.primitive(Primitive::Bool));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));

    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![MirLocal {
                id: MirLocalId(0),
                ty: bivalens_mty,
                name: None,
                mutable: false,
                span: Span::default(),
            }],
            temps: vec![],
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Switch {
                            value: MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![],
                            }),
                            cases: vec![], // empty — must be rejected
                            default: MirBlockId(1),
                        },
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
            ],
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
            .any(|e| e.contains("switch") && e.contains("no cases")),
        "expected switch empty cases error, got: {errors:?}"
    );
}

/// Switch with duplicate case constant values must be rejected.
#[test]
fn switch_duplicate_cases_rejected() {
    let types = TypeTable::new();
    let number_mty = MirType::semantic(types.primitive(Primitive::Int));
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
            blocks: vec![
                MirBlock {
                    id: MirBlockId(0),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Switch {
                            value: MirOperand::Place(MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: vec![],
                            }),
                            cases: vec![
                                MirSwitchCase {
                                    value: MirConstant::Int(1),
                                    target: MirBlockId(1),
                                },
                                MirSwitchCase {
                                    value: MirConstant::Int(1), // duplicate!
                                    target: MirBlockId(2),
                                },
                            ],
                            default: MirBlockId(3),
                        },
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(1),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(2),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
                MirBlock {
                    id: MirBlockId(3),
                    statements: vec![],
                    terminator: MirTerminator {
                        kind: MirTerminatorKind::Return(None),
                        span: Span::default(),
                    },
                    span: Span::default(),
                },
            ],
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
            .any(|e| e.contains("duplicate") && e.contains("switch case")),
        "expected duplicate switch case error, got: {errors:?}"
    );
}

// -----------------------------------------------------------------------
// F-081 – cede on non-Promissum identity-accepts
// -----------------------------------------------------------------------

/// Cede on a non-Promissum type must be rejected.
#[test]
fn cede_non_promissum_rejected() {
    let types = TypeTable::new();
    let number_mty = MirType::semantic(types.primitive(Primitive::Int));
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
                    ty: number_mty,
                    name: None,
                    mutable: false,
                    span: Span::default(),
                },
                MirLocal {
                    id: MirLocalId(1),
                    ty: number_mty,
                    name: None,
                    mutable: true,
                    span: Span::default(),
                },
            ],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: Some(MirPlace {
                            base: MirPlaceBase::Local(MirLocalId(1)),
                            projections: vec![],
                        }),
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::Suspend,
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
        errors
            .iter()
            .any(|e| e.contains("cede") && e.contains("promissum")),
        "expected cede promissum error, got: {errors:?}"
    );
}
