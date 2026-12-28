use super::*;
use radix_lexer::{Interner, Span};
use radix_mir::{
    ArtifactRoots, MirBlock, MirCallee, MirClosureValue, MirConstant, MirCursorStream,
    MirEdgePolicy, MirFilumForm, MirFilumReduceOp, MirFunction, MirFunctionId,
    MirHostLaneCaptureMode, MirHostLaneLaunch, MirIntrinsic, MirLocalId, MirOperand, MirPlace,
    MirPlaceBase, MirProgram, MirReduceOp, MirRuntimeCall, MirStatement, MirStatementKind,
    MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
    ReachabilityReason, program_reachability,
};
use std::collections::{BTreeSet, HashMap};

fn make_fn(id: u32, source: Option<u32>, statements: Vec<MirStatement>) -> MirFunction {
    let span = Span::default();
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
                kind: MirTerminatorKind::Return(None),
                span,
            },
            span,
        }],
        return_ty: MirType::semantic(TypeId(0)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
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

#[test]
fn shared_reachability_matches_lir_pruning_on_equivalent_inputs() {
    let span = Span::default();
    let program = MirProgram {
        functions: vec![
            // Explicit main (0) -> direct 1 -> 2 -> 1 (cycle), Definition 200 -> (3, 4),
            // closure 5, HostLaneLaunch 6, fn constant 7, CursorStream 201 -> 8; uncalled 9.
            make_fn(
                0,
                None,
                vec![
                    call_stmt(MirCallee::Function(MirFunctionId(1))),
                    call_stmt(MirCallee::Definition {
                        source: DefId(200),
                        type_args: Vec::new(),
                    }),
                    MirStatement {
                        kind: MirStatementKind::Assign {
                            place: MirPlace {
                                base: MirPlaceBase::Local(MirLocalId(0)),
                                projections: Vec::new(),
                            },
                            value: MirValue {
                                id: MirValueId(0),
                                kind: MirValueKind::Closure(MirClosureValue {
                                    function: MirFunctionId(5),
                                    environment: MirOperand::Constant(MirConstant::Unit),
                                    environment_id: MirClosureEnvironmentId(0),
                                }),
                                ty: MirType::semantic(TypeId(0)),
                                span,
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
                                    body: MirFunctionId(6),
                                    captures: vec![MirHostLaneCaptureMode::Owned],
                                    min_parallel_lanes: 1,
                                }),
                                args: vec![MirOperand::Constant(MirConstant::Function(
                                    MirFunctionId(7),
                                ))],
                                return_ty: MirType::semantic(TypeId(0)),
                            },
                        },
                        span,
                    },
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::CursorStream(MirCursorStream {
                                    callee: DefId(201),
                                    stepped: false,
                                }),
                                args: Vec::new(),
                                return_ty: MirType::semantic(TypeId(0)),
                            },
                        },
                        span,
                    },
                ],
            ),
            make_fn(
                1,
                Some(10),
                vec![call_stmt(MirCallee::Function(MirFunctionId(2)))],
            ),
            make_fn(
                2,
                Some(11),
                vec![call_stmt(MirCallee::Function(MirFunctionId(1)))],
            ),
            make_fn(3, Some(200), Vec::new()),
            make_fn(4, Some(200), Vec::new()),
            make_fn(5, Some(50), Vec::new()),
            make_fn(6, Some(60), Vec::new()),
            make_fn(7, Some(70), Vec::new()),
            make_fn(8, Some(201), Vec::new()),
            make_fn(9, Some(90), Vec::new()), // uncalled private helper
        ],
    };

    let mut def_index: HashMap<DefId, Vec<MirFunctionId>> = HashMap::new();
    for func in &program.functions {
        if let Some(source) = func.source {
            def_index.entry(source).or_default().push(func.id);
        }
    }
    let lir_set: BTreeSet<MirFunctionId> = compute_reachable_functions(
        &program,
        MirFunctionId(0),
        std::iter::empty(),
        &def_index,
        &HashMap::new(),
        None,
    )
    .into_iter()
    .collect();

    let shared = program_reachability(&program, &ArtifactRoots::executable([MirFunctionId(0)]));
    let shared_set: BTreeSet<MirFunctionId> = shared.reachable_ids().collect();

    assert_eq!(shared_set, lir_set);
    assert!(!shared.is_reachable(MirFunctionId(9)));
    assert_eq!(
        shared.reason(MirFunctionId(3)),
        Some(ReachabilityReason::DefinitionCall {
            caller: MirFunctionId(0),
            source: DefId(200),
        })
    );
    assert_eq!(
        shared.reason(MirFunctionId(4)),
        Some(ReachabilityReason::DefinitionCall {
            caller: MirFunctionId(0),
            source: DefId(200),
        })
    );

    // Conservative difference 1: shared query retains custom edge-policy callbacks that
    // LIR's ReachableEdges does not inspect.
    let mut with_policy = program.clone();
    with_policy
        .functions
        .push(make_fn(10, Some(91), Vec::new()));
    with_policy.functions[0].blocks[0]
        .statements
        .push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Custom {
                        policy_def: DefId(91),
                        remap: MirFunctionId(10),
                        transform: None,
                    }),
                    args: Vec::new(),
                    return_ty: MirType::semantic(TypeId(0)),
                },
            },
            span,
        });
    let lir_policy_set: BTreeSet<MirFunctionId> = compute_reachable_functions(
        &with_policy,
        MirFunctionId(0),
        std::iter::empty(),
        &def_index,
        &HashMap::new(),
        None,
    )
    .into_iter()
    .collect();
    let shared_policy_set: BTreeSet<MirFunctionId> =
        program_reachability(&with_policy, &ArtifactRoots::executable([MirFunctionId(0)]))
            .reachable_ids()
            .collect();
    assert!(lir_policy_set.is_subset(&shared_policy_set));
    assert!(!lir_policy_set.contains(&MirFunctionId(10)));
    assert!(shared_policy_set.contains(&MirFunctionId(10)));

    // Conservative difference 2: LIR pruning additionally resolves ChannelOpen literal route
    // strings against ad_routes handler_targets when an Interner is supplied.
    let mut interner = Interner::new();
    let route_sym = interner.intern("demo.route");
    let mut with_channel = program;
    with_channel
        .functions
        .push(make_fn(11, Some(92), Vec::new()));
    with_channel.functions[0].blocks[0]
        .statements
        .push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::ChannelOpen,
                    args: vec![MirOperand::Constant(MirConstant::String(route_sym))],
                    return_ty: MirType::semantic(TypeId(0)),
                },
            },
            span,
        });
    assert!(
        with_channel
            .functions
            .iter()
            .any(|func| func.id == MirFunctionId(11))
    );
    let handler_targets = HashMap::from([("demo.route".to_owned(), MirFunctionId(11))]);
    let lir_channel_no_routes_set: BTreeSet<MirFunctionId> = compute_reachable_functions(
        &with_channel,
        MirFunctionId(0),
        std::iter::empty(),
        &def_index,
        &HashMap::new(),
        None,
    )
    .into_iter()
    .collect();
    let lir_channel_set: BTreeSet<MirFunctionId> = compute_reachable_functions(
        &with_channel,
        MirFunctionId(0),
        std::iter::empty(),
        &def_index,
        &handler_targets,
        Some(&interner),
    )
    .into_iter()
    .collect();
    let shared_channel = program_reachability(
        &with_channel,
        &ArtifactRoots::executable([MirFunctionId(0)]),
    );
    let shared_channel_set: BTreeSet<MirFunctionId> = shared_channel.reachable_ids().collect();
    assert_eq!(shared_channel_set, lir_channel_no_routes_set);
    assert!(!lir_channel_no_routes_set.contains(&MirFunctionId(11)));
    assert!(!shared_channel.is_reachable(MirFunctionId(11)));
    assert!(lir_channel_set.contains(&MirFunctionId(11)));
    assert!(shared_channel_set.is_subset(&lir_channel_set));
}

#[test]
fn shared_reachability_retains_thread_reduce_term_body_edge_omitted_by_lir() {
    let span = Span::default();
    let program = MirProgram {
        functions: vec![
            make_fn(
                0,
                None,
                vec![MirStatement {
                    kind: MirStatementKind::RuntimeCall {
                        destination: None,
                        call: MirRuntimeCall {
                            intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                                virtual_domain: None,
                                ordered: false,
                                op: MirReduceOp::Sum,
                                form: MirFilumForm::Declared,
                                filum_binder: None,
                                term_binder: MirLocalId(0),
                                term_binder_name: None,
                                coordinates: Vec::new(),
                                lane_width: 1,
                                term_body: vec![call_stmt(MirCallee::Function(MirFunctionId(1)))],
                                term_captures: None,
                                term_result: MirLocalId(0),
                                term_ty: MirType::semantic(TypeId(0)),
                                group: None,
                            }),
                            args: Vec::new(),
                            return_ty: MirType::semantic(TypeId(0)),
                        },
                    },
                    span,
                }],
            ),
            make_fn(1, Some(10), Vec::new()),
        ],
    };

    let def_index = HashMap::from([(DefId(10), vec![MirFunctionId(1)])]);
    let lir_set: BTreeSet<MirFunctionId> = compute_reachable_functions(
        &program,
        MirFunctionId(0),
        std::iter::empty(),
        &def_index,
        &HashMap::new(),
        None,
    )
    .into_iter()
    .collect();
    let shared = program_reachability(&program, &ArtifactRoots::executable([MirFunctionId(0)]));
    let shared_set: BTreeSet<MirFunctionId> = shared.reachable_ids().collect();

    assert!(lir_set.is_subset(&shared_set));
    assert!(!lir_set.contains(&MirFunctionId(1)));
    assert!(shared.is_reachable(MirFunctionId(1)));
    assert_eq!(
        shared.reason(MirFunctionId(1)),
        Some(ReachabilityReason::DirectCall {
            caller: MirFunctionId(0),
        })
    );
}
