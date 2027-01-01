use super::*;

fn reachability_function(id: u32, source: u32, statements: Vec<MirStatement>) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source: Some(DefId(source)),
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: radix_module::lexer::Span::default(),
            },
            span: radix_module::lexer::Span::default(),
        }],
        return_ty: MirType::semantic(TypeId(0)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span: radix_module::lexer::Span::default(),
    }
}

fn reachability_call(callee: MirCallee) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee,
            args: Vec::new(),
        },
        span: radix_module::lexer::Span::default(),
    }
}

fn reachability_library(
    functions: Vec<MirFunction>,
    templates: Vec<MirFunction>,
) -> LibraryMirParts {
    LibraryMirParts {
        program: MirProgram { functions },
        environments: Vec::new(),
        templates,
        generic_params: Vec::new(),
        tensor_edge_policy_metadata: MirTensorEdgePolicyMetadata::default(),
        device_function_metadata: MirDeviceFunctionMetadataMap::default(),
        display_tokens: radix_mir::MirDisplayTokens::default(),
        monomorphizations: Vec::new(),
        carried_ranges: Vec::new(),
        proven_int_ranges: handroll::FxHashMap::default(),
    }
}

#[test]
fn library_pruning_follows_calls_templates_and_compacts_live_references() {
    use radix_mir::{MirClosureValue, MirConstant, MirLocalId, MirPlaceBase, MirValueId};
    use radix_module::lexer::Span;

    let span = Span::default();
    let closure = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(0)),
                projections: Vec::new(),
            },
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Closure(MirClosureValue {
                    function: MirFunctionId(3),
                    environment: MirOperand::Value(MirValueId(1)),
                    environment_id: MirClosureEnvironmentId(7),
                }),
                ty: MirType::semantic(TypeId(0)),
                span,
            },
        },
        span,
    };
    let function_value = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(0)),
                projections: Vec::new(),
            },
            value: MirValue {
                id: MirValueId(2),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Function(
                    MirFunctionId(4),
                ))),
                ty: MirType::semantic(TypeId(0)),
                span,
            },
        },
        span,
    };
    let entry = reachability_function(
        0,
        100,
        vec![
            reachability_call(MirCallee::Function(MirFunctionId(2))),
            reachability_call(MirCallee::Definition {
                source: DefId(200),
                type_args: Vec::new(),
            }),
            closure,
            function_value,
        ],
    );
    let template = reachability_function(
        20,
        100,
        vec![reachability_call(MirCallee::Definition {
            source: DefId(204),
            type_args: Vec::new(),
        })],
    );

    let mut first = reachability_library(
        vec![
            entry,
            reachability_function(1, 101, Vec::new()),
            reachability_function(2, 102, Vec::new()),
            reachability_function(3, 103, Vec::new()),
            reachability_function(4, 104, Vec::new()),
        ],
        vec![template],
    );
    first.environments.push(MirClosureEnvironment {
        id: MirClosureEnvironmentId(7),
        function: MirFunctionId(3),
        value_ty: MirType::semantic(TypeId(0)),
        environment_local: MirLocalId(0),
        captures: Vec::new(),
    });
    let second = reachability_library(
        vec![
            reachability_function(
                0,
                200,
                vec![reachability_call(MirCallee::Definition {
                    source: DefId(202),
                    type_args: Vec::new(),
                })],
            ),
            reachability_function(
                1,
                202,
                vec![reachability_call(MirCallee::Definition {
                    source: DefId(203),
                    type_args: Vec::new(),
                })],
            ),
        ],
        Vec::new(),
    );
    let third = reachability_library(vec![reachability_function(0, 203, Vec::new())], Vec::new());
    let fourth = reachability_library(vec![reachability_function(0, 204, Vec::new())], Vec::new());
    let mut libraries = vec![first, second, third, fourth];
    let mut seeds = HashSet::from([DefId(100)]);

    prune_unreachable_library_functions(&mut libraries, &mut seeds);

    let kept_sources: Vec<Vec<DefId>> = libraries
        .iter()
        .map(|library| {
            library
                .program
                .functions
                .iter()
                .map(|function| function.source.unwrap())
                .collect()
        })
        .collect();
    assert_eq!(
        kept_sources,
        vec![
            vec![DefId(100), DefId(102), DefId(103), DefId(104)],
            vec![DefId(200), DefId(202)],
            vec![DefId(203)],
            vec![DefId(204)],
        ]
    );
    let kept_entry = &libraries[0].program.functions[0];
    assert!(matches!(
        kept_entry.blocks[0].statements[0].kind,
        MirStatementKind::Call {
            callee: MirCallee::Function(MirFunctionId(1)),
            ..
        }
    ));
    assert!(matches!(
        kept_entry.blocks[0].statements[2].kind,
        MirStatementKind::Assign {
            value: MirValue {
                kind: MirValueKind::Closure(MirClosureValue {
                    function: MirFunctionId(2),
                    ..
                }),
                ..
            },
            ..
        }
    ));
    assert!(matches!(
        kept_entry.blocks[0].statements[3].kind,
        MirStatementKind::Assign {
            value: MirValue {
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Function(
                    MirFunctionId(3)
                ))),
                ..
            },
            ..
        }
    ));
    assert_eq!(libraries[0].environments[0].function, MirFunctionId(2));
    assert!(seeds.contains(&DefId(203)) && seeds.contains(&DefId(204)));
}

#[test]
fn function_id_remap_moves_option_chain_calls_and_switch_cases() {
    let remap: HashMap<MirFunctionId, MirFunctionId> = [
        (MirFunctionId(1), MirFunctionId(21)),
        (MirFunctionId(2), MirFunctionId(22)),
    ]
    .into();

    let mut case = MirSwitchCase {
        value: MirConstant::Function(MirFunctionId(2)),
        target: MirBlockId(0),
    };
    remap_switch_case_function_ids(&mut case, &remap);
    assert_eq!(case.value, MirConstant::Function(MirFunctionId(22)));
    // An id outside the remap is kept.
    let mut case = MirSwitchCase {
        value: MirConstant::Function(MirFunctionId(9)),
        target: MirBlockId(0),
    };
    remap_switch_case_function_ids(&mut case, &remap);
    assert_eq!(case.value, MirConstant::Function(MirFunctionId(9)));

    let mut op = MirOptionOp::Chain {
        base: fn_const(1),
        link: MirOptionChainLink::Call {
            callee: MirCallee::Closure(closure_callee(2, 0, 9)),
            args: vec![fn_const(1)],
        },
    };
    remap_option_function_ids(&mut op, &remap);
    match &op {
        MirOptionOp::Chain {
            base,
            link: MirOptionChainLink::Call { callee, args },
        } => {
            assert_eq!(*base, fn_const(21));
            assert_eq!(*args, vec![fn_const(21)]);
            // The closure function follows the remap; its captured operand is a
            // separate value and is not part of this remap.
            assert!(matches!(callee, MirCallee::Closure(c) if c.function == MirFunctionId(22)));
        }
        other => panic!("expected a call chain, got {other:?}"),
    }

    let mut link = MirOptionChainLink::Index(fn_const(2));
    remap_option_chain_link_function_ids(&mut link, &remap);
    assert_eq!(link, MirOptionChainLink::Index(fn_const(22)));

    let mut op = MirOptionOp::Coalesce {
        value: fn_const(1),
        fallback: fn_const(2),
    };
    remap_option_function_ids(&mut op, &remap);
    assert_eq!(
        op,
        MirOptionOp::Coalesce {
            value: fn_const(21),
            fallback: fn_const(22)
        }
    );
}

#[test]
fn reference_scan_collects_option_chain_call_targets() {
    let mut scan = MirReferenceScan::default();
    let op = MirOptionOp::Chain {
        base: fn_const(1),
        link: MirOptionChainLink::Call {
            callee: MirCallee::Closure(closure_callee(2, 5, 3)),
            args: vec![fn_const(4)],
        },
    };
    scan_option_references(&op, &mut scan);
    scan.functions.sort();
    assert_eq!(
        scan.functions,
        vec![
            MirFunctionId(1),
            MirFunctionId(2),
            MirFunctionId(3),
            MirFunctionId(4)
        ]
    );
    assert_eq!(scan.environments, vec![MirClosureEnvironmentId(5)]);

    let mut scan = MirReferenceScan::default();
    let link = MirOptionChainLink::Call {
        callee: MirCallee::Definition {
            source: DefId(77),
            type_args: Vec::new(),
        },
        args: Vec::new(),
    };
    scan_option_chain_references(&link, &mut scan);
    assert_eq!(scan.definitions, vec![DefId(77)]);
    assert!(scan.functions.is_empty());
}

#[test]
fn norma_crypto_policy_library_templates_prune_before_mir_lowering() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../corpus/norma/pure/crypto-hmac");
    crate::with_interpreted_lowered_package_mir(
        &radix_module::driver::Config::default()
            .with_target(radix_module::codegen::Target::MirClif),
        &dir.join("src/main.fab"),
        &crate::test_support::test_mir_seams(),
        |lowered| {
            let names: Vec<String> = lowered
                .validated
                .program()
                .functions
                .iter()
                .filter_map(|f| f.name.map(|name| lowered.interner.resolve(name).to_owned()))
                .collect();
            for expected in [
                "hmac__sha256",
                "hmac__sha384",
                "hmac__sha512",
                "digest__sha256",
                "digest__sha384",
                "digest__sha512",
            ] {
                assert!(
                    names.iter().any(|name| name == expected),
                    "missing specialized {expected}: {names:?}"
                );
            }
        },
    )
    .expect("norma:crypto library policy templates prune cleanly before MIR lowering");
}

#[test]
fn host_lane_launch_retains_and_compacts_body_and_function_capture() {
    use radix_mir::{MirConstant, MirHostLaneCaptureMode, MirHostLaneLaunch};
    let span = radix_module::lexer::Span::default();
    let call = MirRuntimeCall {
        intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
            body: MirFunctionId(3),
            captures: vec![MirHostLaneCaptureMode::Owned],
            min_parallel_lanes: 4,
        }),
        args: vec![
            MirOperand::Constant(MirConstant::Int(2)),
            MirOperand::Constant(MirConstant::Function(MirFunctionId(4))),
        ],
        return_ty: MirType::semantic(TypeId(0)),
    };
    let statement = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call,
        },
        span,
    };
    let mut libraries = vec![reachability_library(
        vec![
            reachability_function(0, 100, vec![statement]),
            reachability_function(1, 101, vec![]),
            reachability_function(2, 102, vec![]),
            reachability_function(3, 103, vec![]),
            reachability_function(4, 104, vec![]),
        ],
        vec![],
    )];
    prune_unreachable_library_functions(&mut libraries, &mut HashSet::from([DefId(100)]));
    let program = &libraries[0].program;
    assert_eq!(program.functions.len(), 3);
    let MirStatementKind::RuntimeCall { call, .. } =
        &program.functions[0].blocks[0].statements[0].kind
    else {
        panic!("missing launch")
    };
    let MirIntrinsic::HostLaneLaunch(launch) = &call.intrinsic else {
        panic!("missing descriptor")
    };
    assert_eq!(launch.body, MirFunctionId(1));
    assert_eq!(
        call.args[1],
        MirOperand::Constant(MirConstant::Function(MirFunctionId(2)))
    );
}

#[test]
fn library_pruning_drops_dead_and_reindexes_live_proven_int_ranges() {
    use radix_mir::{MirFunctionIntRanges, MirIntRange, MirLocalId, MirTempId};

    let mut lib = reachability_library(
        vec![
            reachability_function(0, 100, vec![]),
            reachability_function(1, 101, vec![]),
            reachability_function(2, 102, vec![]),
        ],
        vec![],
    );
    let mut dead_ranges = MirFunctionIntRanges::default();
    dead_ranges
        .locals
        .insert(MirLocalId(0), MirIntRange { min: 1, max: 2 });
    let mut live_ranges = MirFunctionIntRanges::default();
    live_ranges
        .temps
        .insert(MirTempId(3), MirIntRange { min: 10, max: 20 });
    lib.proven_int_ranges.insert(MirFunctionId(1), dead_ranges);
    lib.proven_int_ranges.insert(MirFunctionId(2), live_ranges);

    let mut libraries = vec![lib];
    prune_unreachable_library_functions(&mut libraries, &mut HashSet::from([DefId(102)]));
    let pruned = &libraries[0];
    assert_eq!(pruned.program.functions.len(), 1);
    assert_eq!(pruned.proven_int_ranges.len(), 1);
    assert_eq!(
        pruned
            .proven_int_ranges
            .get(&MirFunctionId(0))
            .and_then(|r| r.temps.get(&MirTempId(3))),
        Some(&MirIntRange { min: 10, max: 20 })
    );
}

#[test]
fn shared_reachability_matches_package_library_prune_on_equivalent_inputs() {
    use radix_mir::{
        ArtifactRootKind, ArtifactRoots, MirClosureValue, MirConstant, MirCursorStream,
        MirEdgePolicy, MirHostLaneCaptureMode, MirHostLaneLaunch, MirLocalId, MirPlaceBase,
        MirValueId, ReachabilityReason, program_reachability,
    };
    use radix_module::lexer::Span;
    use std::collections::BTreeSet;

    let span = Span::default();
    let closure = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace {
                base: MirPlaceBase::Local(MirLocalId(0)),
                projections: Vec::new(),
            },
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Closure(MirClosureValue {
                    function: MirFunctionId(4),
                    environment: MirOperand::Constant(MirConstant::Unit),
                    environment_id: MirClosureEnvironmentId(0),
                }),
                ty: MirType::semantic(TypeId(0)),
                span,
            },
        },
        span,
    };
    let launch = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
                    body: MirFunctionId(5),
                    captures: vec![MirHostLaneCaptureMode::Owned],
                    min_parallel_lanes: 1,
                }),
                args: vec![MirOperand::Constant(MirConstant::Function(MirFunctionId(
                    6,
                )))],
                return_ty: MirType::semantic(TypeId(0)),
            },
        },
        span,
    };
    let edge_policy = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::TensorEdgePolicy(MirEdgePolicy::Custom {
                    policy_def: DefId(800),
                    remap: MirFunctionId(7),
                    transform: None,
                }),
                args: Vec::new(),
                return_ty: MirType::semantic(TypeId(0)),
            },
        },
        span,
    };

    // Exported library fn 0 (DefId 100) -> 1 -> 2 -> 1 (cycle), intra-lib DefId(103) -> 3,
    // closure 4, HostLaneLaunch 5, fn const 6, custom edge policy 7; uncalled helper 8 (DefId 108).
    let program = MirProgram {
        functions: vec![
            reachability_function(
                0,
                100,
                vec![
                    reachability_call(MirCallee::Function(MirFunctionId(1))),
                    reachability_call(MirCallee::Definition {
                        source: DefId(103),
                        type_args: Vec::new(),
                    }),
                    closure,
                    launch,
                    edge_policy,
                ],
            ),
            reachability_function(
                1,
                101,
                vec![reachability_call(MirCallee::Function(MirFunctionId(2)))],
            ),
            reachability_function(
                2,
                102,
                vec![reachability_call(MirCallee::Function(MirFunctionId(1)))],
            ),
            reachability_function(3, 103, Vec::new()),
            reachability_function(4, 104, Vec::new()),
            reachability_function(5, 105, Vec::new()),
            reachability_function(6, 106, Vec::new()),
            reachability_function(7, 107, Vec::new()),
            reachability_function(8, 108, Vec::new()), // uncalled private helper
        ],
    };

    let mut libraries = vec![reachability_library(program.functions.clone(), Vec::new())];
    let mut seed = HashSet::from([DefId(100)]);
    prune_unreachable_library_functions(&mut libraries, &mut seed);
    let pkg_sources: BTreeSet<u32> = libraries[0]
        .program
        .functions
        .iter()
        .filter_map(|function| function.source.map(|source| source.0))
        .collect();

    let shared = program_reachability(
        &program,
        &ArtifactRoots::library_exports_for_defs(&program, [DefId(100)]),
    );
    let shared_sources: BTreeSet<u32> = shared
        .reachable_ids()
        .filter_map(|id| {
            program
                .functions
                .iter()
                .find(|function| function.id == id)
                .and_then(|function| function.source.map(|source| source.0))
        })
        .collect();

    assert_eq!(shared_sources, pkg_sources);
    assert!(!shared.is_reachable(MirFunctionId(8)));
    assert_eq!(
        shared.reason(MirFunctionId(0)),
        Some(ReachabilityReason::Root(ArtifactRootKind::LibraryExport))
    );
    assert_eq!(
        shared.reason(MirFunctionId(7)),
        Some(ReachabilityReason::EdgePolicyCallback {
            caller: MirFunctionId(0),
        })
    );

    // Package pruning aligns with program_reachability on CursorStream producers.
    let mut with_cursor = program;
    with_cursor
        .functions
        .push(reachability_function(9, 109, Vec::new()));
    with_cursor.functions[0].blocks[0]
        .statements
        .push(MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::CursorStream(MirCursorStream {
                        callee: DefId(109),
                        stepped: false,
                    }),
                    args: Vec::new(),
                    return_ty: MirType::semantic(TypeId(0)),
                },
            },
            span,
        });
    let mut cursor_libraries = vec![reachability_library(
        with_cursor.functions.clone(),
        Vec::new(),
    )];
    let mut cursor_seed = HashSet::from([DefId(100)]);
    prune_unreachable_library_functions(&mut cursor_libraries, &mut cursor_seed);
    let pkg_cursor_sources: BTreeSet<u32> = cursor_libraries[0]
        .program
        .functions
        .iter()
        .filter_map(|function| function.source.map(|source| source.0))
        .collect();
    let shared_cursor_sources: BTreeSet<u32> = program_reachability(
        &with_cursor,
        &ArtifactRoots::library_exports_for_defs(&with_cursor, [DefId(100)]),
    )
    .reachable_ids()
    .filter_map(|id| {
        with_cursor
            .functions
            .iter()
            .find(|function| function.id == id)
            .and_then(|function| function.source.map(|source| source.0))
    })
    .collect();
    assert_eq!(pkg_cursor_sources, shared_cursor_sources);
    assert!(pkg_cursor_sources.contains(&109));
}

#[test]
fn package_prune_keeps_conversion_default_and_recovery_dependencies() {
    use radix_mir::{
        ArtifactRoots, DependencyClass, DependencySite, DependencyTarget, MirConversion,
        MirConversionFlavor, MirIntrinsic, MirNamedOperand, MirRuntimeCall, MirStructFieldDefaults,
        program_reachability,
    };
    use radix_module::lexer::{Span, Symbol};
    use std::collections::BTreeSet;

    let span = Span::default();
    let conversion = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(MirConversion {
                    store: None,
                    flavor: MirConversionFlavor::Runtime,
                    source_ty: MirType::semantic(TypeId(0)),
                    target_ty: MirType::semantic(TypeId(0)),
                    params: Vec::new(),
                    // Failure-only recovery handler: function 3.
                    recovery: Some(MirOperand::Constant(MirConstant::Function(MirFunctionId(
                        3,
                    )))),
                    recovery_block: None,
                    // Implicit struct default: function 2, which no source syntax names.
                    struct_defaults: vec![MirStructFieldDefaults {
                        def_id: DefId(602),
                        fields: vec![MirNamedOperand {
                            name: Symbol(0),
                            value: MirOperand::Constant(MirConstant::Function(MirFunctionId(2))),
                        }],
                    }],
                }),
                args: Vec::new(),
                return_ty: MirType::semantic(TypeId(0)),
            },
        },
        span,
    };

    // Exported fn 0 (DefId 600) reaches only its conversion default (2) and recovery (3);
    // helper 1 is unrelated and dropped. Dropping a lower ID forces `reindex_function_ids` to
    // compact the kept IDs (0, 2, 3 -> 0, 1, 2) instead of hitting its contiguous early return.
    let program = MirProgram {
        functions: vec![
            reachability_function(0, 600, vec![conversion]),
            reachability_function(1, 601, Vec::new()),
            reachability_function(2, 602, Vec::new()),
            reachability_function(3, 603, Vec::new()),
        ],
    };

    let mut libraries = vec![reachability_library(program.functions.clone(), Vec::new())];
    let mut seed = HashSet::from([DefId(600)]);
    prune_unreachable_library_functions(&mut libraries, &mut seed);
    let pkg_sources: BTreeSet<u32> = libraries[0]
        .program
        .functions
        .iter()
        .filter_map(|function| function.source.map(|source| source.0))
        .collect();
    assert_eq!(pkg_sources, BTreeSet::from([600, 602, 603]));
    let kept_ids: Vec<u32> = libraries[0]
        .program
        .functions
        .iter()
        .map(|function| function.id.0)
        .collect();
    assert_eq!(kept_ids, vec![0, 1, 2]);
    let kept_conversion = &libraries[0].program.functions[0].blocks[0].statements[0];
    let MirStatementKind::RuntimeCall { call, .. } = &kept_conversion.kind else {
        panic!("missing kept conversion statement");
    };
    let MirIntrinsic::Convert(conversion) = &call.intrinsic else {
        panic!("missing kept conversion intrinsic");
    };
    assert_eq!(
        conversion.recovery,
        Some(MirOperand::Constant(MirConstant::Function(MirFunctionId(
            2
        ))))
    );
    assert_eq!(
        conversion.struct_defaults[0].fields[0].value,
        MirOperand::Constant(MirConstant::Function(MirFunctionId(1)))
    );

    let shared = program_reachability(
        &program,
        &ArtifactRoots::library_exports_for_defs(&program, [DefId(600)]),
    );
    let shared_sources: BTreeSet<u32> = shared
        .reachable_ids()
        .filter_map(|id| {
            program
                .functions
                .iter()
                .find(|function| function.id == id)
                .and_then(|function| function.source.map(|source| source.0))
        })
        .collect();
    assert_eq!(shared_sources, pkg_sources);
    // Both scanners classify the same dependency sites, so neither drops the default or the
    // failure-only recovery handler.
    assert!(shared.dependencies().iter().any(|dependency| {
        dependency.class == DependencyClass::Effect
            && dependency.site == DependencySite::ImplicitDefault
            && dependency.target == DependencyTarget::Function(MirFunctionId(2))
    }));
    assert!(shared.dependencies().iter().any(|dependency| {
        dependency.class == DependencyClass::Effect
            && dependency.site == DependencySite::Failure
            && dependency.target == DependencyTarget::Function(MirFunctionId(3))
    }));
}

#[test]
fn package_prune_matches_shared_reachability_for_term_body_and_place_projections() {
    use radix_mir::{
        ArtifactRoots, MirBlockId, MirConstant, MirCursorStream, MirFilumForm, MirFilumReduceOp,
        MirIntrinsic, MirLocalId, MirPlaceBase, MirProjection, MirReduceOp, MirRuntimeCall,
        MirTerminator, MirTerminatorKind, MirValueId, program_reachability,
    };
    use radix_module::lexer::Span;
    use std::collections::BTreeSet;

    let span = Span::default();
    let ty = MirType::semantic(TypeId(0));
    let indexed_place = |fn_id: u32| MirPlace {
        base: MirPlaceBase::Local(MirLocalId(0)),
        projections: vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Function(MirFunctionId(fn_id)),
        ))],
    };

    // Exported fn 0 (DefId 700) references:
    // - fn 2 (DefId 702) via CursorStream
    // - fn 3 (DefId 703) via ThreadReduce::term_body
    // - fn 4 (DefId 704) via statement destination place index projection
    // - fn 5 (DefId 705) via TryCall destination place index projection
    // - fn 6 (DefId 706) via TryCall error_place index projection
    // Unrelated fn 1 (DefId 701) is dropped, forcing ID compaction on every kept reference.
    let term_stmt = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(1)),
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Function(
                    MirFunctionId(3),
                ))),
                ty,
                span,
            },
        },
        span,
    };
    let cursor_stmt = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::CursorStream(MirCursorStream {
                    callee: DefId(702),
                    stepped: false,
                }),
                args: Vec::new(),
                return_ty: ty,
            },
        },
        span,
    };
    let reduce_stmt = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::ThreadReduce(MirFilumReduceOp {
                    virtual_domain: None,
                    ordered: false,
                    op: MirReduceOp::Sum,
                    form: MirFilumForm::Declared,
                    filum_binder: None,
                    term_ty: ty,
                    group: None,
                    term_binder: MirLocalId(0),
                    term_binder_name: None,
                    coordinates: Vec::new(),
                    lane_width: 1,
                    term_body: vec![term_stmt],
                    term_captures: None,
                    term_result: MirLocalId(1),
                }),
                args: Vec::new(),
                return_ty: ty,
            },
        },
        span,
    };
    let dest_proj_stmt = MirStatement {
        kind: MirStatementKind::Assign {
            place: indexed_place(4),
            value: MirValue {
                id: MirValueId(1),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(0))),
                ty,
                span,
            },
        },
        span,
    };
    let mut entry = reachability_function(0, 700, vec![cursor_stmt, reduce_stmt, dest_proj_stmt]);
    entry.blocks[0].terminator = MirTerminator {
        kind: MirTerminatorKind::TryCall {
            destination: Some(indexed_place(5)),
            callee: MirCallee::Function(MirFunctionId(0)),
            args: Vec::new(),
            ok_block: MirBlockId(0),
            error_block: MirBlockId(0),
            error_place: indexed_place(6),
        },
        span,
    };
    let program = MirProgram {
        functions: vec![
            entry,
            reachability_function(1, 701, Vec::new()),
            reachability_function(2, 702, Vec::new()),
            reachability_function(3, 703, Vec::new()),
            reachability_function(4, 704, Vec::new()),
            reachability_function(5, 705, Vec::new()),
            reachability_function(6, 706, Vec::new()),
        ],
    };

    let mut libraries = vec![reachability_library(program.functions.clone(), Vec::new())];
    let mut seed = HashSet::from([DefId(700)]);
    prune_unreachable_library_functions(&mut libraries, &mut seed);
    let pkg_sources: BTreeSet<u32> = libraries[0]
        .program
        .functions
        .iter()
        .filter_map(|function| function.source.map(|source| source.0))
        .collect();
    let shared_sources: BTreeSet<u32> = program_reachability(
        &program,
        &ArtifactRoots::library_exports_for_defs(&program, [DefId(700)]),
    )
    .reachable_ids()
    .filter_map(|id| {
        program
            .functions
            .iter()
            .find(|function| function.id == id)
            .and_then(|function| function.source.map(|source| source.0))
    })
    .collect();
    assert_eq!(pkg_sources, shared_sources);
    assert_eq!(pkg_sources, BTreeSet::from([700, 702, 703, 704, 705, 706]));

    // Verify compaction updated all remapped MirFunctionIds (2,3,4,5,6 -> 1,2,3,4,5).
    let kept_entry = &libraries[0].program.functions[0];
    let MirStatementKind::RuntimeCall { call, .. } = &kept_entry.blocks[0].statements[1].kind
    else {
        panic!("missing ThreadReduce statement");
    };
    let MirIntrinsic::ThreadReduce(reduce_op) = &call.intrinsic else {
        panic!("missing ThreadReduce intrinsic");
    };
    let MirStatementKind::Assign { value, .. } = &reduce_op.term_body[0].kind else {
        panic!("missing term_body assign");
    };
    assert_eq!(
        value.kind,
        MirValueKind::Operand(MirOperand::Constant(MirConstant::Function(MirFunctionId(
            2
        ))))
    );
    let MirStatementKind::Assign { place, .. } = &kept_entry.blocks[0].statements[2].kind else {
        panic!("missing destination-projection assign");
    };
    assert_eq!(
        place.projections,
        vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Function(MirFunctionId(3))
        ))]
    );
    let MirTerminatorKind::TryCall {
        destination,
        error_place,
        ..
    } = &kept_entry.blocks[0].terminator.kind
    else {
        panic!("missing TryCall terminator");
    };
    assert_eq!(
        destination.as_ref().map(|p| &p.projections),
        Some(&vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Function(MirFunctionId(4))
        ))])
    );
    assert_eq!(
        error_place.projections,
        vec![MirProjection::Index(MirOperand::Constant(
            MirConstant::Function(MirFunctionId(5))
        ))]
    );
}
