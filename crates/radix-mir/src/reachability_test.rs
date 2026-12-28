use super::*;
use crate::{
    MirAggregate, MirAggregateFields, MirAggregateItem, MirAggregateKind, MirBlock, MirBlockId,
    MirClosureCallee, MirClosureEnvironmentId, MirClosureValue, MirConversion, MirConversionFlavor,
    MirCursorStream, MirFunction, MirHostLaneCaptureMode, MirHostLaneLaunch, MirLocalId,
    MirOperand, MirPlace, MirProgram, MirRuntimeCall, MirStatement, MirStatementKind,
    MirSwitchCase, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
};
use radix_lexer::Span;
use radix_types::TypeId;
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
