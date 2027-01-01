use super::*;
use crate::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirClosureCallee, MirClosureEnvironmentId, MirClosureValue, MirConversion, MirConversionFlavor,
    MirCursorStream, MirFunction, MirHostLaneCaptureMode, MirHostLaneLaunch, MirLocal, MirLocalId,
    MirNamedOperand, MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement,
    MirStatementKind, MirStructFieldDefaults, MirSwitchCase, MirTemp, MirTempId, MirTerminator,
    MirTerminatorKind, MirType, MirTypeCheckOp, MirValue, MirValueId, MirValueKind,
};
use radix_lexer::Span;
use radix_types::{IndexId, TypeId};
use std::collections::BTreeSet;

fn fn_with_source(
    id: u32,
    source: Option<u32>,
    statements: Vec<MirStatement>,
    terminator: MirTerminatorKind,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source: source.map(DefId),
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: terminator,
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: MirType::semantic(TypeId(0)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}

fn call_stmt(callee: MirCallee) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee,
            args: Vec::new(),
        },
        span: Span::default(),
    }
}

fn fn_const_assign(target: u32) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(0)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Function(
                    MirFunctionId(target),
                ))),
                ty: MirType::semantic(TypeId(0)),
                span: Span::default(),
            },
        },
        span: Span::default(),
    }
}

#[test]
fn direct_transitive_calls_and_uncalled_private_helper() {
    let program = MirProgram {
        functions: vec![
            fn_with_source(
                0,
                None,
                vec![call_stmt(MirCallee::Function(MirFunctionId(1)))],
                MirTerminatorKind::Return(None),
            ),
            fn_with_source(
                1,
                Some(10),
                vec![call_stmt(MirCallee::Function(MirFunctionId(2)))],
                MirTerminatorKind::Return(None),
            ),
            fn_with_source(2, Some(11), Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(3, Some(12), Vec::new(), MirTerminatorKind::Return(None)),
        ],
    };

    let reached = program_reachability(&program, &ArtifactRoots::executable([MirFunctionId(0)]));
    assert_eq!(
        reached.reachable_ids().collect::<Vec<_>>(),
        vec![MirFunctionId(0), MirFunctionId(1), MirFunctionId(2)]
    );
    assert!(!reached.is_reachable(MirFunctionId(3)));
    assert_eq!(reached.reason(MirFunctionId(3)), None);
    assert_eq!(
        reached.reason_chain(MirFunctionId(2)),
        vec![
            (
                MirFunctionId(0),
                ReachabilityReason::Root(ArtifactRootKind::ExecutableEntry),
            ),
            (
                MirFunctionId(1),
                ReachabilityReason::DirectCall {
                    caller: MirFunctionId(0),
                },
            ),
            (
                MirFunctionId(2),
                ReachabilityReason::DirectCall {
                    caller: MirFunctionId(1),
                },
            ),
        ]
    );
}

#[test]
fn handles_self_and_mutual_recursion_cycles_without_infinite_loop() {
    // 0 -> 1 -> 2 -> 1 (mutual cycle) and 1 -> 1 (self-cycle)
    // 3 <-> 4 (disconnected unreachable cycle)
    let program = MirProgram {
        functions: vec![
            fn_with_source(
                0,
                None,
                vec![call_stmt(MirCallee::Function(MirFunctionId(1)))],
                MirTerminatorKind::Return(None),
            ),
            fn_with_source(
                1,
                Some(10),
                vec![
                    call_stmt(MirCallee::Function(MirFunctionId(1))),
                    call_stmt(MirCallee::Function(MirFunctionId(2))),
                ],
                MirTerminatorKind::Return(None),
            ),
            fn_with_source(
                2,
                Some(11),
                vec![call_stmt(MirCallee::Function(MirFunctionId(1)))],
                MirTerminatorKind::Return(None),
            ),
            fn_with_source(
                3,
                Some(12),
                vec![call_stmt(MirCallee::Function(MirFunctionId(4)))],
                MirTerminatorKind::Return(None),
            ),
            fn_with_source(
                4,
                Some(13),
                vec![call_stmt(MirCallee::Function(MirFunctionId(3)))],
                MirTerminatorKind::Return(None),
            ),
        ],
    };

    let reached = program_reachability(&program, &ArtifactRoots::executable([MirFunctionId(0)]));
    assert_eq!(
        reached.reachable_ids().collect::<Vec<_>>(),
        vec![MirFunctionId(0), MirFunctionId(1), MirFunctionId(2)]
    );
    assert_eq!(
        reached.reason(MirFunctionId(1)),
        Some(ReachabilityReason::DirectCall {
            caller: MirFunctionId(0),
        })
    );
    assert_eq!(
        reached.reason(MirFunctionId(2)),
        Some(ReachabilityReason::DirectCall {
            caller: MirFunctionId(1),
        })
    );
    assert!(!reached.is_reachable(MirFunctionId(3)));
    assert!(!reached.is_reachable(MirFunctionId(4)));
}

#[test]
fn multiple_executable_and_selected_test_entries() {
    let program = MirProgram {
        functions: vec![
            // Test A (0) -> shared helper (3), test-A helper (4)
            fn_with_source(
                0,
                Some(100),
                vec![
                    call_stmt(MirCallee::Function(MirFunctionId(3))),
                    call_stmt(MirCallee::Function(MirFunctionId(4))),
                ],
                MirTerminatorKind::Return(None),
            ),
            // Test B (1) -> shared helper (3), test-B helper (5)
            fn_with_source(
                1,
                Some(101),
                vec![
                    call_stmt(MirCallee::Function(MirFunctionId(3))),
                    call_stmt(MirCallee::Function(MirFunctionId(5))),
                ],
                MirTerminatorKind::Return(None),
            ),
            // Unselected test C (2) -> private helper (6)
            fn_with_source(
                2,
                Some(102),
                vec![call_stmt(MirCallee::Function(MirFunctionId(6)))],
                MirTerminatorKind::Return(None),
            ),
            fn_with_source(3, Some(103), Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(4, Some(104), Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(5, Some(105), Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(6, Some(106), Vec::new(), MirTerminatorKind::Return(None)),
        ],
    };

    let selected = program_reachability(
        &program,
        &ArtifactRoots::selected_tests([MirFunctionId(1), MirFunctionId(0)]),
    );
    assert_eq!(
        selected.reachable_ids().collect::<Vec<_>>(),
        vec![
            MirFunctionId(0),
            MirFunctionId(1),
            MirFunctionId(3),
            MirFunctionId(4),
            MirFunctionId(5),
        ]
    );
    assert_eq!(
        selected.reason(MirFunctionId(0)),
        Some(ReachabilityReason::Root(ArtifactRootKind::SelectedTest))
    );
    // Ascending root order means 0 is dequeued before 1, so shared helper 3 records caller 0.
    assert_eq!(
        selected.reason(MirFunctionId(3)),
        Some(ReachabilityReason::DirectCall {
            caller: MirFunctionId(0),
        })
    );
    assert!(!selected.is_reachable(MirFunctionId(2)));
    assert!(!selected.is_reachable(MirFunctionId(6)));

    let exec = program_reachability(
        &program,
        &ArtifactRoots::executable([MirFunctionId(0), MirFunctionId(2)]),
    );
    assert_eq!(
        exec.reachable_ids().collect::<Vec<_>>(),
        vec![
            MirFunctionId(0),
            MirFunctionId(2),
            MirFunctionId(3),
            MirFunctionId(4),
            MirFunctionId(6),
        ]
    );
    assert_eq!(
        exec.reason(MirFunctionId(2)),
        Some(ReachabilityReason::Root(ArtifactRootKind::ExecutableEntry))
    );
    assert!(!exec.is_reachable(MirFunctionId(1)));
    assert!(!exec.is_reachable(MirFunctionId(5)));
}

#[test]
fn library_export_retains_transitive_callees_and_omits_unrelated_private_helpers() {
    let program = MirProgram {
        functions: vec![
            // Exported API (0, DefId 50) -> private helper (1) -> transitive private (2)
            fn_with_source(
                0,
                Some(50),
                vec![call_stmt(MirCallee::Function(MirFunctionId(1)))],
                MirTerminatorKind::Return(None),
            ),
            fn_with_source(
                1,
                Some(51),
                vec![call_stmt(MirCallee::Definition {
                    source: DefId(52),
                    type_args: Vec::new(),
                })],
                MirTerminatorKind::Return(None),
            ),
            fn_with_source(2, Some(52), Vec::new(), MirTerminatorKind::Return(None)),
            // Unrelated private helper (3) and unexported sibling (4)
            fn_with_source(3, Some(53), Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(
                4,
                Some(54),
                vec![call_stmt(MirCallee::Function(MirFunctionId(3)))],
                MirTerminatorKind::Return(None),
            ),
        ],
    };

    let by_id = program_reachability(
        &program,
        &ArtifactRoots::library_exports([MirFunctionId(0)]),
    );
    let by_def = program_reachability(
        &program,
        &ArtifactRoots::library_exports_for_defs(&program, [DefId(50)]),
    );
    assert_eq!(by_id, by_def);
    assert_eq!(
        by_id.reachable_ids().collect::<Vec<_>>(),
        vec![MirFunctionId(0), MirFunctionId(1), MirFunctionId(2)]
    );
    assert_eq!(
        by_id.reason(MirFunctionId(0)),
        Some(ReachabilityReason::Root(ArtifactRootKind::LibraryExport))
    );
    assert_eq!(
        by_id.reason(MirFunctionId(2)),
        Some(ReachabilityReason::DefinitionCall {
            caller: MirFunctionId(1),
            source: DefId(52),
        })
    );
    assert!(!by_id.is_reachable(MirFunctionId(3)));
    assert!(!by_id.is_reachable(MirFunctionId(4)));
}

#[test]
fn deterministic_reasons_across_repeated_runs_and_function_reordering() {
    let mut base_functions = vec![
        fn_with_source(
            0,
            None,
            vec![
                call_stmt(MirCallee::Function(MirFunctionId(2))),
                call_stmt(MirCallee::Definition {
                    source: DefId(77),
                    type_args: Vec::new(),
                }),
                fn_const_assign(5),
            ],
            MirTerminatorKind::Return(None),
        ),
        fn_with_source(
            2,
            Some(20),
            vec![call_stmt(MirCallee::Function(MirFunctionId(4)))],
            MirTerminatorKind::Return(None),
        ),
        // Two specializations sharing DefId(77): both must be kept in ascending MirFunctionId order.
        fn_with_source(3, Some(77), Vec::new(), MirTerminatorKind::Return(None)),
        fn_with_source(4, Some(77), Vec::new(), MirTerminatorKind::Return(None)),
        fn_with_source(5, Some(50), Vec::new(), MirTerminatorKind::Return(None)),
        fn_with_source(6, Some(60), Vec::new(), MirTerminatorKind::Return(None)),
    ];

    let forward_roots = ArtifactRoots::executable([MirFunctionId(0)]);
    let first = program_reachability(
        &MirProgram {
            functions: base_functions.clone(),
        },
        &forward_roots,
    );

    base_functions.reverse();
    let second = program_reachability(
        &MirProgram {
            functions: base_functions,
        },
        &forward_roots,
    );

    assert_eq!(first, second);
    assert_eq!(
        first.discovery_order(),
        &[
            MirFunctionId(0),
            MirFunctionId(2),
            MirFunctionId(3),
            MirFunctionId(4),
            MirFunctionId(5),
        ]
    );
    // Function 4 is reached via DefId(77) directly from root 0 before 2 -> 4 is popped from queue.
    assert_eq!(
        first.reason(MirFunctionId(4)),
        Some(ReachabilityReason::DefinitionCall {
            caller: MirFunctionId(0),
            source: DefId(77),
        })
    );
}

#[test]
fn follows_closures_intrinsics_switch_constants_and_conversion_recovery() {
    let span = Span::default();
    let program = MirProgram {
        functions: vec![
            fn_with_source(
                0,
                None,
                vec![
                    // Closure value -> 1
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace::local(MirLocalId(0)),
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Closure(MirClosureValue {
                                    function: MirFunctionId(1),
                                    environment: MirOperand::Constant(MirConstant::Unit),
                                    environment_id: MirClosureEnvironmentId(0),
                                }),
                                ty: MirType::semantic(TypeId(0)),
                                span,
                            },
                        },
                        span,
                    },
                    // Closure call -> 2
                    call_stmt(MirCallee::Closure(MirClosureCallee {
                        function: MirFunctionId(2),
                        environment: MirOperand::Constant(MirConstant::Unit),
                        environment_id: MirClosureEnvironmentId(1),
                    })),
                    // HostLaneLaunch -> 3
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
                                    body: MirFunctionId(3),
                                    captures: vec![MirHostLaneCaptureMode::Owned],
                                    min_parallel_lanes: 1,
                                }),
                                args: vec![MirOperand::Constant(MirConstant::Int(1))],
                                return_ty: MirType::semantic(TypeId(0)),
                            },
                        },
                        span,
                    },
                    // TensorEdgePolicy::Custom -> 4 (remap) & 5 (transform)
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Custom {
                                    policy_def: DefId(900),
                                    remap: MirFunctionId(4),
                                    transform: Some(MirFunctionId(5)),
                                }),
                                args: Vec::new(),
                                return_ty: MirType::semantic(TypeId(0)),
                            },
                        },
                        span,
                    },
                    // CursorStream -> DefId(700) -> 6
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::CursorStream(MirCursorStream {
                                    callee: DefId(700),
                                    stepped: false,
                                }),
                                args: Vec::new(),
                                return_ty: MirType::semantic(TypeId(0)),
                            },
                        },
                        span,
                    },
                    // Conversion recovery operand -> 7
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Convert(MirConversion {
                                    store: None,
                                    flavor: MirConversionFlavor::Runtime,
                                    source_ty: MirType::semantic(TypeId(0)),
                                    target_ty: MirType::semantic(TypeId(0)),
                                    params: Vec::new(),
                                    recovery: Some(MirOperand::Constant(MirConstant::Function(
                                        MirFunctionId(7),
                                    ))),
                                    recovery_block: None,
                                    struct_defaults: Vec::new(),
                                }),
                                args: Vec::new(),
                                return_ty: MirType::semantic(TypeId(0)),
                            },
                        },
                        span,
                    },
                    // Aggregate containing function constant -> 8
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(1)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Array,
                                ty: MirType::semantic(TypeId(0)),
                                fields: MirAggregateFields::Ordered(vec![
                                    MirAggregateItem::Operand(MirOperand::Constant(
                                        MirConstant::Function(MirFunctionId(8)),
                                    )),
                                ]),
                            },
                        },
                        span,
                    },
                ],
                // Switch case constant -> 9
                MirTerminatorKind::Switch {
                    value: MirOperand::Constant(MirConstant::Int(0)),
                    cases: vec![MirSwitchCase {
                        value: MirConstant::Function(MirFunctionId(9)),
                        target: MirBlockId(0),
                    }],
                    default: MirBlockId(0),
                },
            ),
            fn_with_source(1, None, Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(2, None, Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(3, None, Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(4, None, Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(5, None, Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(6, Some(700), Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(7, None, Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(8, None, Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(9, None, Vec::new(), MirTerminatorKind::Return(None)),
            // Unreachable function 10
            fn_with_source(10, None, Vec::new(), MirTerminatorKind::Return(None)),
        ],
    };

    let reached = program_reachability(&program, &ArtifactRoots::executable([MirFunctionId(0)]));
    let expected_ids: BTreeSet<MirFunctionId> = (0..=9).map(MirFunctionId).collect();
    assert_eq!(
        reached.reachable_ids().collect::<BTreeSet<_>>(),
        expected_ids
    );
    assert!(!reached.is_reachable(MirFunctionId(10)));
    assert_eq!(
        reached.reason(MirFunctionId(1)),
        Some(ReachabilityReason::ClosureBody {
            caller: MirFunctionId(0),
        })
    );
    assert_eq!(
        reached.reason(MirFunctionId(2)),
        Some(ReachabilityReason::ClosureBody {
            caller: MirFunctionId(0),
        })
    );
    assert_eq!(
        reached.reason(MirFunctionId(3)),
        Some(ReachabilityReason::HostLaneLaunch {
            caller: MirFunctionId(0),
        })
    );
    assert_eq!(
        reached.reason(MirFunctionId(4)),
        Some(ReachabilityReason::EdgePolicyCallback {
            caller: MirFunctionId(0),
        })
    );
    assert_eq!(
        reached.reason(MirFunctionId(5)),
        Some(ReachabilityReason::EdgePolicyCallback {
            caller: MirFunctionId(0),
        })
    );
    assert_eq!(
        reached.reason(MirFunctionId(6)),
        Some(ReachabilityReason::CursorStream {
            caller: MirFunctionId(0),
            callee: DefId(700),
        })
    );
    assert_eq!(
        reached.reason(MirFunctionId(7)),
        Some(ReachabilityReason::FunctionConstant {
            caller: MirFunctionId(0),
        })
    );
    assert_eq!(
        reached.reason(MirFunctionId(8)),
        Some(ReachabilityReason::FunctionConstant {
            caller: MirFunctionId(0),
        })
    );
    assert_eq!(
        reached.reason(MirFunctionId(9)),
        Some(ReachabilityReason::FunctionConstant {
            caller: MirFunctionId(0),
        })
    );
}

#[test]
fn empty_roots_and_missing_root_id_are_handled_cleanly() {
    let program = MirProgram {
        functions: vec![fn_with_source(
            0,
            None,
            Vec::new(),
            MirTerminatorKind::Return(None),
        )],
    };

    let empty = program_reachability(
        &program,
        &ArtifactRoots::executable(std::iter::empty::<MirFunctionId>()),
    );
    assert!(empty.is_empty());
    assert_eq!(empty.len(), 0);
    assert!(empty.reason_chain(MirFunctionId(0)).is_empty());

    let missing = program_reachability(
        &program,
        &ArtifactRoots::library_exports([MirFunctionId(999)]),
    );
    assert_eq!(missing.len(), 1);
    assert_eq!(
        missing.reason(MirFunctionId(999)),
        Some(ReachabilityReason::Root(ArtifactRootKind::LibraryExport))
    );
    assert!(!missing.is_reachable(MirFunctionId(0)));
}

// --- Observable dependency classification (tree-shaking T04) ---

fn dep(
    owner: u32,
    class: DependencyClass,
    site: DependencySite,
    target: DependencyTarget,
) -> ReachabilityDependency {
    ReachabilityDependency {
        owner: MirFunctionId(owner),
        class,
        site,
        target,
    }
}

fn runtime_call_stmt(call: MirRuntimeCall) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call,
        },
        span: Span::default(),
    }
}

fn conversion(
    recovery: Option<MirOperand>,
    struct_defaults: Vec<MirStructFieldDefaults>,
) -> MirConversion {
    MirConversion {
        store: None,
        flavor: MirConversionFlavor::Runtime,
        source_ty: MirType::semantic(TypeId(0)),
        target_ty: MirType::semantic(TypeId(0)),
        params: Vec::new(),
        recovery,
        recovery_block: None,
        struct_defaults,
    }
}

fn assign_constant(local: u32, value: MirConstant, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(local)),
            value: MirValue {
                id: MirValueId(local),
                kind: MirValueKind::Operand(MirOperand::Constant(value)),
                ty,
                span: Span::default(),
            },
        },
        span: Span::default(),
    }
}

fn function_default(field_value: MirOperand) -> MirStructFieldDefaults {
    MirStructFieldDefaults {
        def_id: DefId(600),
        fields: vec![MirNamedOperand {
            name: radix_lexer::Symbol(0),
            value: field_value,
        }],
    }
}

#[test]
fn observable_effect_root_retains_initialization_effects() {
    let program = MirProgram {
        functions: vec![
            // 0: source-less synthetic initializer seeded only for its observable effect.
            fn_with_source(
                0,
                None,
                vec![call_stmt(MirCallee::Function(MirFunctionId(1)))],
                MirTerminatorKind::Return(None),
            ),
            fn_with_source(
                1,
                None,
                vec![call_stmt(MirCallee::Definition {
                    source: DefId(900),
                    type_args: Vec::new(),
                })],
                MirTerminatorKind::Return(None),
            ),
            fn_with_source(2, Some(900), Vec::new(), MirTerminatorKind::Return(None)),
            // 3: unrelated callable the effect root never references.
            fn_with_source(3, Some(901), Vec::new(), MirTerminatorKind::Return(None)),
        ],
    };

    let reached = program_reachability(
        &program,
        &ArtifactRoots::observable_effects([MirFunctionId(0)]),
    );
    assert_eq!(reached.roots().kind(), ArtifactRootKind::ObservableEffect);
    assert_eq!(
        reached.reachable_ids().collect::<Vec<_>>(),
        vec![MirFunctionId(0), MirFunctionId(1), MirFunctionId(2)]
    );
    assert_eq!(
        reached.reason(MirFunctionId(0)),
        Some(ReachabilityReason::Root(ArtifactRootKind::ObservableEffect))
    );
    assert_eq!(reached.reason(MirFunctionId(3)), None);
    assert!(reached.dependencies().contains(&dep(
        0,
        DependencyClass::Effect,
        DependencySite::Call,
        DependencyTarget::Function(MirFunctionId(1)),
    )));
    assert!(reached.dependencies().contains(&dep(
        1,
        DependencyClass::Effect,
        DependencySite::Call,
        DependencyTarget::Definition(DefId(900)),
    )));
    // The dropped callable contributes no dependency fact at all.
    assert_eq!(reached.dependencies_of(MirFunctionId(3)).count(), 0);
}

#[test]
fn live_literal_is_materialized_and_dropped_body_literal_is_not() {
    let program = MirProgram {
        functions: vec![
            fn_with_source(
                0,
                None,
                vec![
                    assign_constant(0, MirConstant::Int(7), MirType::semantic(TypeId(0))),
                    assign_constant(
                        1,
                        MirConstant::ShapeSize {
                            shape: IndexId(4),
                            axis: None,
                        },
                        MirType::semantic(TypeId(1)),
                    ),
                ],
                MirTerminatorKind::Return(None),
            ),
            // 1: dropped body carrying its own literal; nothing may be materialized from it.
            fn_with_source(
                1,
                Some(40),
                vec![assign_constant(
                    0,
                    MirConstant::Int(9),
                    MirType::semantic(TypeId(0)),
                )],
                MirTerminatorKind::Return(None),
            ),
        ],
    };

    let reached = program_reachability(&program, &ArtifactRoots::executable([MirFunctionId(0)]));
    assert!(!reached.is_reachable(MirFunctionId(1)));
    assert_eq!(reached.dependencies_of(MirFunctionId(1)).count(), 0);
    let materialized: Vec<ReachabilityDependency> = reached.materialized().copied().collect();
    assert!(materialized.contains(&dep(
        0,
        DependencyClass::Data,
        DependencySite::Literal,
        DependencyTarget::Payload,
    )));
    assert!(materialized.contains(&dep(
        0,
        DependencyClass::Data,
        DependencySite::ShapeSize,
        DependencyTarget::Payload,
    )));
    assert!(
        materialized
            .iter()
            .all(|dependency| dependency.owner == MirFunctionId(0))
    );
}

#[test]
fn type_only_reference_retains_nothing() {
    let mut root = fn_with_source(
        0,
        None,
        vec![
            // A definition call naming only a compile-time instantiation argument.
            call_stmt(MirCallee::Definition {
                source: DefId(4100),
                type_args: vec![MirType::semantic(TypeId(5))],
            }),
            // A runtime variant-tag check names a type, never a body to retain.
            runtime_call_stmt(MirRuntimeCall {
                intrinsic: MirIntrinsic::TypeCheck(MirTypeCheckOp {
                    positive: true,
                    ty: MirType::semantic(TypeId(6)),
                }),
                args: vec![MirOperand::Constant(MirConstant::Unit)],
                return_ty: MirType::semantic(TypeId(7)),
            }),
        ],
        MirTerminatorKind::Return(None),
    );
    root.locals = vec![MirLocal {
        id: MirLocalId(0),
        name: None,
        ty: MirType::semantic(TypeId(3)),
        mutable: true,
        span: Span::default(),
    }];
    root.temps = vec![MirTemp {
        id: MirTempId(0),
        ty: MirType::semantic(TypeId(4)),
        span: Span::default(),
    }];

    let program = MirProgram {
        functions: vec![
            root,
            // 1: has no body reference from the root; a type argument alone never retains it.
            fn_with_source(1, Some(4101), Vec::new(), MirTerminatorKind::Return(None)),
        ],
    };

    let reached = program_reachability(&program, &ArtifactRoots::executable([MirFunctionId(0)]));
    assert_eq!(
        reached.reachable_ids().collect::<Vec<_>>(),
        vec![MirFunctionId(0)]
    );
    assert!(!reached.is_reachable(MirFunctionId(1)));
    for type_id in [0, 3, 4, 5, 6, 7] {
        assert!(reached.type_only().any(|dependency| {
            dependency.owner == MirFunctionId(0)
                && dependency.site == DependencySite::Type
                && dependency.target == DependencyTarget::Type(TypeId(type_id))
        }));
    }
    // Type-only facts retain no code and materialize no data: the call's unit argument is the
    // only payload the retained body carries.
    assert_eq!(
        reached.materialized().copied().collect::<Vec<_>>(),
        vec![dep(
            0,
            DependencyClass::Data,
            DependencySite::Literal,
            DependencyTarget::Payload,
        )]
    );
}

#[test]
fn layout_and_implicit_default_required_by_live_value_are_materialized() {
    let program = MirProgram {
        functions: vec![
            fn_with_source(
                0,
                None,
                vec![
                    // A live value whose type selects a physical layout.
                    assign_constant(
                        0,
                        MirConstant::Int(1),
                        MirType::with_layout(TypeId(2), MirLayoutId(7)),
                    ),
                    // A conversion whose struct default names function 1 and whose recovery
                    // handler names function 2; neither call appears in source syntax.
                    runtime_call_stmt(MirRuntimeCall {
                        intrinsic: MirIntrinsic::Convert(conversion(
                            Some(MirOperand::Constant(MirConstant::Function(MirFunctionId(
                                2,
                            )))),
                            vec![function_default(MirOperand::Constant(
                                MirConstant::Function(MirFunctionId(1)),
                            ))],
                        )),
                        args: vec![MirOperand::Constant(MirConstant::Int(5))],
                        return_ty: MirType::semantic(TypeId(0)),
                    }),
                ],
                MirTerminatorKind::Return(None),
            ),
            fn_with_source(1, None, Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(2, None, Vec::new(), MirTerminatorKind::Return(None)),
            // 3: dropped body with its own layout selection.
            fn_with_source(
                3,
                Some(71),
                vec![assign_constant(
                    0,
                    MirConstant::Int(1),
                    MirType::with_layout(TypeId(2), MirLayoutId(9)),
                )],
                MirTerminatorKind::Return(None),
            ),
        ],
    };

    let reached = program_reachability(&program, &ArtifactRoots::executable([MirFunctionId(0)]));
    assert_eq!(
        reached.reachable_ids().collect::<Vec<_>>(),
        vec![MirFunctionId(0), MirFunctionId(1), MirFunctionId(2)]
    );
    // The layout of a live value is data the artifact must materialize; the dropped body's
    // layout selection is not.
    assert!(reached.dependencies().contains(&dep(
        0,
        DependencyClass::Data,
        DependencySite::Type,
        DependencyTarget::Layout(MirLayoutId(7)),
    )));
    assert!(
        !reached
            .dependencies()
            .iter()
            .any(|dependency| dependency.target == DependencyTarget::Layout(MirLayoutId(9)))
    );
    // The implicit default and the failure-only recovery handler are both retained with the
    // deterministic identity reason that pre-existing edge kinds use, and classified as effects.
    assert_eq!(
        reached.reason(MirFunctionId(1)),
        Some(ReachabilityReason::FunctionConstant {
            caller: MirFunctionId(0),
        })
    );
    assert!(reached.dependencies().contains(&dep(
        0,
        DependencyClass::Effect,
        DependencySite::ImplicitDefault,
        DependencyTarget::Function(MirFunctionId(1)),
    )));
    assert!(reached.dependencies().contains(&dep(
        0,
        DependencyClass::Effect,
        DependencySite::Failure,
        DependencyTarget::Function(MirFunctionId(2)),
    )));
}

#[test]
fn failure_path_is_the_sole_user_of_a_dependency() {
    let mut root = fn_with_source(
        0,
        None,
        vec![runtime_call_stmt(MirRuntimeCall {
            intrinsic: MirIntrinsic::Convert(conversion(
                Some(MirOperand::Constant(MirConstant::Function(MirFunctionId(
                    1,
                )))),
                Vec::new(),
            )),
            args: Vec::new(),
            return_ty: MirType::semantic(TypeId(0)),
        })],
        MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::Function(MirFunctionId(
            2,
        )))),
    );
    root.error_ty = Some(MirType::semantic(TypeId(0)));

    let program = MirProgram {
        functions: vec![
            root,
            fn_with_source(1, None, Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(2, None, Vec::new(), MirTerminatorKind::Return(None)),
        ],
    };

    let reached = program_reachability(&program, &ArtifactRoots::executable([MirFunctionId(0)]));
    assert_eq!(
        reached.reachable_ids().collect::<Vec<_>>(),
        vec![MirFunctionId(0), MirFunctionId(1), MirFunctionId(2)]
    );
    for id in [1, 2] {
        let records: Vec<ReachabilityDependency> = reached
            .dependencies()
            .iter()
            .copied()
            .filter(|dependency| dependency.target == DependencyTarget::Function(MirFunctionId(id)))
            .collect();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].class, DependencyClass::Effect);
        // Nothing in ordinary flow reaches these targets: the failure path is the only user.
        assert_eq!(records[0].site, DependencySite::Failure);
        assert_eq!(
            reached.reason(MirFunctionId(id)),
            Some(ReachabilityReason::FunctionConstant {
                caller: MirFunctionId(0),
            })
        );
    }
}

#[test]
fn lowered_synthetic_effect_keeps_the_identity_a_source_call_would_retain() {
    // Before lowering, the source body calls function 1 directly.
    let source_program = MirProgram {
        functions: vec![
            fn_with_source(
                0,
                None,
                vec![call_stmt(MirCallee::Function(MirFunctionId(1)))],
                MirTerminatorKind::Return(None),
            ),
            fn_with_source(1, None, Vec::new(), MirTerminatorKind::Return(None)),
        ],
    };
    // After lowering, the same dependency is an implicit conversion struct default with no
    // source syntax naming function 1.
    let lowered_program = MirProgram {
        functions: vec![
            fn_with_source(
                0,
                None,
                vec![runtime_call_stmt(MirRuntimeCall {
                    intrinsic: MirIntrinsic::Convert(conversion(
                        None,
                        vec![function_default(MirOperand::Constant(
                            MirConstant::Function(MirFunctionId(1)),
                        ))],
                    )),
                    args: Vec::new(),
                    return_ty: MirType::semantic(TypeId(0)),
                })],
                MirTerminatorKind::Return(None),
            ),
            fn_with_source(1, None, Vec::new(), MirTerminatorKind::Return(None)),
        ],
    };

    let before = program_reachability(
        &source_program,
        &ArtifactRoots::executable([MirFunctionId(0)]),
    );
    let after = program_reachability(
        &lowered_program,
        &ArtifactRoots::executable([MirFunctionId(0)]),
    );

    // Retained identities are unchanged by the lowering step.
    assert_eq!(
        before.reachable_ids().collect::<Vec<_>>(),
        after.reachable_ids().collect::<Vec<_>>()
    );
    assert_eq!(before.discovery_order(), after.discovery_order());
    assert!(after.is_reachable(MirFunctionId(1)));
    // Both reasons name the same caller; the classified site records that lowering, not source
    // syntax, produced the lowered edge.
    assert_eq!(
        before.reason(MirFunctionId(1)),
        Some(ReachabilityReason::DirectCall {
            caller: MirFunctionId(0),
        })
    );
    assert_eq!(
        after.reason(MirFunctionId(1)),
        Some(ReachabilityReason::FunctionConstant {
            caller: MirFunctionId(0),
        })
    );
    let before_sites: Vec<DependencySite> = before
        .dependencies()
        .iter()
        .filter(|dependency| dependency.target == DependencyTarget::Function(MirFunctionId(1)))
        .map(|dependency| dependency.site)
        .collect();
    let after_sites: Vec<DependencySite> = after
        .dependencies()
        .iter()
        .filter(|dependency| dependency.target == DependencyTarget::Function(MirFunctionId(1)))
        .map(|dependency| dependency.site)
        .collect();
    assert_eq!(before_sites, vec![DependencySite::Call]);
    assert_eq!(after_sites, vec![DependencySite::ImplicitDefault]);
}

#[test]
fn unknown_effect_sites_are_recorded_and_match_full_retention() {
    let mut root = fn_with_source(
        0,
        None,
        vec![
            // The callee identity is materialized as a constant earlier in the body.
            fn_const_assign(1),
            // An indirect call through a temporary cannot be resolved at the call site.
            call_stmt(MirCallee::Value(MirOperand::Temp(MirTempId(0)))),
            // An indirect call whose operand is a function constant still names its target.
            call_stmt(MirCallee::Value(MirOperand::Constant(
                MirConstant::Function(MirFunctionId(2)),
            ))),
        ],
        MirTerminatorKind::Return(None),
    );
    root.temps = vec![MirTemp {
        id: MirTempId(0),
        ty: MirType::semantic(TypeId(0)),
        span: Span::default(),
    }];

    let program = MirProgram {
        functions: vec![
            root,
            fn_with_source(1, None, Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(2, None, Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(3, Some(9), Vec::new(), MirTerminatorKind::Return(None)),
        ],
    };

    let reached = program_reachability(&program, &ArtifactRoots::executable([MirFunctionId(0)]));
    // An indirect call never silently drops the identity its body materialized.
    assert!(reached.is_reachable(MirFunctionId(1)));
    assert!(reached.is_reachable(MirFunctionId(2)));
    assert!(!reached.is_reachable(MirFunctionId(3)));
    let unresolved: Vec<ReachabilityDependency> = reached.unresolved_effects().copied().collect();
    assert_eq!(
        unresolved,
        vec![dep(
            0,
            DependencyClass::Effect,
            DependencySite::Unknown,
            DependencyTarget::Payload,
        )]
    );
    assert!(reached.dependencies().contains(&dep(
        0,
        DependencyClass::Effect,
        DependencySite::Call,
        DependencyTarget::Function(MirFunctionId(2)),
    )));

    // Compare against full retention: retaining every function must reproduce each classified
    // dependency of the retained bodies unchanged, and every effect it names must stay retained.
    let all_ids: Vec<MirFunctionId> = program
        .functions
        .iter()
        .map(|function| function.id)
        .collect();
    let full = program_reachability(&program, &ArtifactRoots::executable(all_ids));
    for dependency in reached.dependencies() {
        assert!(
            full.dependencies().contains(dependency),
            "full retention must reproduce every classified dependency: {dependency:?}"
        );
    }
    assert_eq!(
        reached.unresolved_effects().collect::<Vec<_>>(),
        full.unresolved_effects().collect::<Vec<_>>()
    );
    for dependency in reached.dependencies() {
        if dependency.class != DependencyClass::Effect {
            continue;
        }
        if let DependencyTarget::Function(target) = dependency.target {
            assert!(reached.is_reachable(target));
        }
    }
}

#[test]
fn dependencies_stay_deterministic_across_function_reordering() {
    let functions = vec![
        fn_with_source(
            0,
            None,
            vec![
                call_stmt(MirCallee::Function(MirFunctionId(1))),
                assign_constant(0, MirConstant::Int(3), MirType::semantic(TypeId(0))),
            ],
            MirTerminatorKind::Return(None),
        ),
        fn_with_source(
            1,
            Some(20),
            vec![runtime_call_stmt(MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(conversion(
                    None,
                    vec![function_default(MirOperand::Constant(
                        MirConstant::Function(MirFunctionId(2)),
                    ))],
                )),
                args: Vec::new(),
                return_ty: MirType::semantic(TypeId(0)),
            })],
            MirTerminatorKind::Return(None),
        ),
        fn_with_source(2, Some(21), Vec::new(), MirTerminatorKind::Return(None)),
    ];

    let roots = ArtifactRoots::executable([MirFunctionId(0)]);
    let forward = program_reachability(
        &MirProgram {
            functions: functions.clone(),
        },
        &roots,
    );
    let mut reversed_functions = functions;
    reversed_functions.reverse();
    let reversed = program_reachability(
        &MirProgram {
            functions: reversed_functions,
        },
        &roots,
    );

    assert_eq!(forward, reversed);
    assert_eq!(forward.dependencies(), reversed.dependencies());
    assert!(!forward.dependencies().is_empty());
}

#[test]
fn channel_open_literal_route_retains_only_resolved_handler() {
    let mut interner = Interner::new();
    let sym = interner.intern("demo.alpha");
    let open = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ChannelOpen,
                args: vec![MirOperand::Constant(MirConstant::String(sym))],
                return_ty: MirType::semantic(TypeId(0)),
            },
        },
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![
            fn_with_source(0, Some(10), vec![open], MirTerminatorKind::Return(None)),
            fn_with_source(1, Some(11), Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(2, Some(12), Vec::new(), MirTerminatorKind::Return(None)),
        ],
    };
    let mut ad_routes = FxHashMap::default();
    ad_routes.insert("demo.alpha".to_owned(), DefId(11));
    ad_routes.insert("demo.beta".to_owned(), DefId(12));
    let routes = ReachabilityRoutes {
        ad_routes: &ad_routes,
        interner: &interner,
    };
    let roots = ArtifactRoots::executable([MirFunctionId(0)]);

    // Without route evidence, ChannelOpen does not dispatch handlers.
    let without_evidence = program_reachability(&program, &roots);
    assert_eq!(
        without_evidence.reachable_ids().collect::<Vec<_>>(),
        vec![MirFunctionId(0)]
    );
    assert!(without_evidence.route_diagnostics().is_empty());

    // With route evidence, only the matching handler is retained.
    let with_evidence = program_reachability_with_routes(&program, &roots, Some(&routes));
    assert_eq!(
        with_evidence.reachable_ids().collect::<Vec<_>>(),
        vec![MirFunctionId(0), MirFunctionId(1)]
    );
    assert_eq!(
        with_evidence.reason(MirFunctionId(1)),
        Some(ReachabilityReason::ChannelOpenHandler {
            caller: MirFunctionId(0),
            dynamic: false,
        })
    );
    assert!(with_evidence.route_diagnostics().is_empty());
    assert!(with_evidence.dependencies().iter().any(|dep| {
        dep.class == DependencyClass::Effect
            && dep.site == DependencySite::Call
            && dep.target == DependencyTarget::Definition(DefId(11))
    }));
}

#[test]
fn channel_open_dynamic_route_retains_all_handlers_fail_closed() {
    let interner = Interner::new();
    let open = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ChannelOpen,
                args: vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
                return_ty: MirType::semantic(TypeId(0)),
            },
        },
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![
            fn_with_source(0, Some(10), vec![open], MirTerminatorKind::Return(None)),
            fn_with_source(1, Some(11), Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(2, Some(12), Vec::new(), MirTerminatorKind::Return(None)),
            fn_with_source(3, Some(13), Vec::new(), MirTerminatorKind::Return(None)),
        ],
    };
    let mut ad_routes = FxHashMap::default();
    ad_routes.insert("demo.beta".to_owned(), DefId(12));
    ad_routes.insert("demo.alpha".to_owned(), DefId(11));
    let routes = ReachabilityRoutes {
        ad_routes: &ad_routes,
        interner: &interner,
    };

    let reached = program_reachability_with_routes(
        &program,
        &ArtifactRoots::executable([MirFunctionId(0)]),
        Some(&routes),
    );
    assert_eq!(
        reached.reachable_ids().collect::<Vec<_>>(),
        vec![MirFunctionId(0), MirFunctionId(1), MirFunctionId(2)]
    );
    assert!(!reached.is_reachable(MirFunctionId(3)));
    for id in [MirFunctionId(1), MirFunctionId(2)] {
        assert_eq!(
            reached.reason(id),
            Some(ReachabilityReason::ChannelOpenHandler {
                caller: MirFunctionId(0),
                dynamic: true,
            })
        );
    }
    assert_eq!(
        reached.route_diagnostics(),
        &[ReachabilityRouteDiagnostic::DynamicRoute {
            caller: MirFunctionId(0),
        }]
    );
    assert!(reached.unresolved_effects().next().is_some());
}

#[test]
fn channel_open_unresolved_route_records_diagnostic() {
    let mut interner = Interner::new();
    let missing_sym = interner.intern("demo.missing");
    let dangling_sym = interner.intern("demo.dangling");
    let open = |sym| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ChannelOpen,
                args: vec![MirOperand::Constant(MirConstant::String(sym))],
                return_ty: MirType::semantic(TypeId(0)),
            },
        },
        span: Span::default(),
    };
    let program = MirProgram {
        functions: vec![
            fn_with_source(
                0,
                Some(10),
                vec![open(missing_sym), open(dangling_sym)],
                MirTerminatorKind::Return(None),
            ),
            fn_with_source(1, Some(11), Vec::new(), MirTerminatorKind::Return(None)),
        ],
    };
    let mut ad_routes = FxHashMap::default();
    ad_routes.insert("demo.live".to_owned(), DefId(11));
    ad_routes.insert("demo.dangling".to_owned(), DefId(99));
    let routes = ReachabilityRoutes {
        ad_routes: &ad_routes,
        interner: &interner,
    };

    let reached = program_reachability_with_routes(
        &program,
        &ArtifactRoots::executable([MirFunctionId(0)]),
        Some(&routes),
    );
    assert_eq!(
        reached.reachable_ids().collect::<Vec<_>>(),
        vec![MirFunctionId(0)]
    );
    assert_eq!(
        reached.route_diagnostics(),
        &[
            ReachabilityRouteDiagnostic::UnresolvedRoute {
                caller: MirFunctionId(0),
                route: "demo.missing".to_owned(),
            },
            ReachabilityRouteDiagnostic::UnresolvedRoute {
                caller: MirFunctionId(0),
                route: "demo.dangling".to_owned(),
            },
        ]
    );
}
