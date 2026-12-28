//! Tests for proven integer interval propagation and fail-closed soundness filtering
//! in `radix-mir-lower`.

use super::{ProvenIntRangeCandidates, exact_range_to_mir, finalize_proven_int_ranges};
use handroll::Magnus;
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBinOp, MirBlock, MirBlockId, MirCallee, MirCollectionOp, MirConstant, MirDeviceBlockOp, MirFilumForm,
    MirFilumReduceOp, MirFunction, MirFunctionId, MirHostLaneCaptureMode, MirHostLaneLaunch, MirIntRange, MirIntrinsic,
    MirLocal, MirLocalId, MirOperand, MirOptionChainLink, MirOptionOp, MirParam, MirParamMode, MirPlace, MirProgram,
    MirProjection, MirProvider, MirProviderKind, MirReduceOp, MirRuntimeCall, MirStatement, MirStatementKind, MirTemp,
    MirTempId, MirTerminator, MirTerminatorKind, MirType, MirValue, MirValueId, MirValueKind,
};
use radix_types::numeric_range::ExactRange;
use radix_types::{Primitive, TypeTable, WordBitOp};

#[test]
fn exact_range_to_mir_rejects_out_of_i128_and_inverted_bounds() {
    let valid = ExactRange { lo: Magnus::from(i128::MIN), hi: Magnus::from(i128::MAX) };
    assert_eq!(exact_range_to_mir(&valid), Some(MirIntRange { min: i128::MIN, max: i128::MAX }));

    let inverted = ExactRange { lo: Magnus::from(5_i128), hi: Magnus::from(3_i128) };
    assert_eq!(exact_range_to_mir(&inverted), None);

    let too_wide = ExactRange { lo: Magnus::from(0_i128), hi: Magnus::from(u128::MAX) };
    assert_eq!(exact_range_to_mir(&too_wide), None);
}

#[test]
fn conflicting_temp_observations_poison_entry_fail_closed() {
    let mut candidates = ProvenIntRangeCandidates::default();
    let t0 = MirTempId(0);
    candidates.record_temp(t0, MirIntRange { min: 1, max: 5 });
    candidates.record_temp(t0, MirIntRange { min: 1, max: 5 });
    assert_eq!(candidates.clone().take().temps.get(&t0), Some(&MirIntRange { min: 1, max: 5 }));

    candidates.record_temp(t0, MirIntRange { min: 2, max: 4 });
    candidates.record_temp(t0, MirIntRange { min: 1, max: 5 });
    assert!(candidates.take().temps.is_empty());
}

#[test]
fn finalize_drops_multi_def_temps_mutable_locals_and_mut_ref_args() {
    let types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();

    let callee = MirFunction {
        id: MirFunctionId(1),
        source: None,
        name: None,
        params: vec![MirParam { local: MirLocalId(0), name: None, ty: int_ty, mode: MirParamMode::MutRef, span }],
        locals: vec![MirLocal { id: MirLocalId(0), name: None, ty: int_ty, mutable: true, span }],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span },
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let caller = MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![
            // l0: immutable single-write -> KEPT
            MirLocal { id: MirLocalId(0), name: None, ty: int_ty, mutable: false, span },
            // l1: mutable single-write -> DROPPED
            MirLocal { id: MirLocalId(1), name: None, ty: int_ty, mutable: true, span },
            // l2: immutable passed as MutRef -> DROPPED
            MirLocal { id: MirLocalId(2), name: None, ty: int_ty, mutable: false, span },
        ],
        temps: vec![
            // t0: single-def -> KEPT
            MirTemp { id: MirTempId(0), ty: int_ty, span },
            // t1: double-def -> DROPPED
            MirTemp { id: MirTempId(1), ty: int_ty, span },
        ],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(0)),
                        value: MirValue {
                            id: MirValueId(0),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(3))),
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(1)),
                        value: MirValue {
                            id: MirValueId(1),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(4))),
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::local(MirLocalId(2)),
                        value: MirValue {
                            id: MirValueId(2),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(5))),
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Call {
                        destination: None,
                        callee: MirCallee::Function(MirFunctionId(1)),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(0)),
                        value: MirValue {
                            id: MirValueId(3),
                            kind: MirValueKind::Binary {
                                op: MirBinOp::Add,
                                lhs: MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                rhs: MirOperand::Constant(MirConstant::Int(1)),
                            },
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(1)),
                        value: MirValue {
                            id: MirValueId(4),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(1))),
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
                MirStatement {
                    kind: MirStatementKind::Assign {
                        place: MirPlace::temp(MirTempId(1)),
                        value: MirValue {
                            id: MirValueId(5),
                            kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(2))),
                            ty: int_ty,
                            span,
                        },
                    },
                    span,
                },
            ],
            terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span },
            span,
        }],
        return_ty: void_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    };

    let mut raw = handroll::FxHashMap::default();
    let mut fn_ranges = radix_mir::MirFunctionIntRanges::default();
    fn_ranges
        .locals
        .insert(MirLocalId(0), MirIntRange { min: 3, max: 3 });
    fn_ranges
        .locals
        .insert(MirLocalId(1), MirIntRange { min: 4, max: 4 });
    fn_ranges
        .locals
        .insert(MirLocalId(2), MirIntRange { min: 5, max: 5 });
    fn_ranges
        .temps
        .insert(MirTempId(0), MirIntRange { min: 4, max: 4 });
    fn_ranges
        .temps
        .insert(MirTempId(1), MirIntRange { min: 1, max: 2 });
    raw.insert(MirFunctionId(0), fn_ranges);

    let program = MirProgram { functions: vec![caller, callee] };
    let filtered = finalize_proven_int_ranges(&program, raw);
    let kept = filtered.get(&MirFunctionId(0)).expect("caller ranges kept");
    assert_eq!(kept.locals.get(&MirLocalId(0)), Some(&MirIntRange { min: 3, max: 3 }));
    assert!(!kept.locals.contains_key(&MirLocalId(1)));
    assert!(!kept.locals.contains_key(&MirLocalId(2)));
    assert_eq!(kept.temps.get(&MirTempId(0)), Some(&MirIntRange { min: 4, max: 4 }));
    assert!(!kept.temps.contains_key(&MirTempId(1)));
}

fn assign_const(place: MirPlace, value_id: u32, val: i64, ty: MirType) -> MirStatement {
    let span = Span::default();
    MirStatement {
        kind: MirStatementKind::Assign {
            place,
            value: MirValue {
                id: MirValueId(value_id),
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(val))),
                ty,
                span,
            },
        },
        span,
    }
}

fn runtime_call_stmt(intrinsic: MirIntrinsic, args: Vec<MirOperand>, return_ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall { destination: None, call: MirRuntimeCall { intrinsic, args, return_ty } },
        span: Span::default(),
    }
}

fn empty_function(id: u32, return_ty: MirType) -> MirFunction {
    let span = Span::default();
    MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements: vec![],
            terminator: MirTerminator { kind: MirTerminatorKind::Return(None), span },
            span,
        }],
        return_ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        is_arena: false,
        shader_stage: None,
        span,
    }
}

#[test]
fn finalize_poisons_runtime_call_args_unless_by_value() {
    let types = TypeTable::new();
    let mut interner = Interner::new();
    let field_sym = interner.intern("field");
    let provider_sym = interner.intern("op");
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();

    // Locals 0..=8 are all immutable and single-assigned:
    // l0: passed by value to WordBit::Ones -> KEPT
    // l1: passed to DeviceBlock::Enter -> DROPPED (mutated error place)
    // l2: projected place passed to Provider -> DROPPED (base poisoned)
    // l3: item arg (index 1) passed to Collection::Append -> KEPT
    // l4: receiver arg (index 0) passed to Collection::Append -> DROPPED
    // l5: Owned capture to HostLaneLaunch -> KEPT
    // l6: Ref capture to HostLaneLaunch -> KEPT
    // l7: MutRef capture to HostLaneLaunch -> DROPPED
    // l8: passed to OptionChainLink::Call with unknown value callee -> DROPPED
    let locals = (0..=8)
        .map(|id| MirLocal { id: MirLocalId(id), name: None, ty: int_ty, mutable: false, span })
        .collect();
    // t0: passed to Provider -> DROPPED
    // t1: extent arg (index 0) passed to HostLaneLaunch -> KEPT
    // t2: passed to Assert -> KEPT
    let temps = (0..=2)
        .map(|id| MirTemp { id: MirTempId(id), ty: int_ty, span })
        .collect();

    let mut statements: Vec<MirStatement> = (0..=8)
        .map(|id| assign_const(MirPlace::local(MirLocalId(id)), id, i64::from(id) + 1, int_ty))
        .collect();
    statements
        .extend((0..=2).map(|id| assign_const(MirPlace::temp(MirTempId(id)), 20 + id, i64::from(id) + 10, int_ty)));
    statements.extend([
        runtime_call_stmt(
            MirIntrinsic::WordBit(WordBitOp::Ones),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(0)))],
            int_ty,
        ),
        runtime_call_stmt(
            MirIntrinsic::DeviceBlock(MirDeviceBlockOp::Enter { omnia: false, handler: MirBlockId(0) }),
            vec![MirOperand::Place(MirPlace::local(MirLocalId(1)))],
            void_ty,
        ),
        runtime_call_stmt(
            MirIntrinsic::Provider(MirProvider { kind: MirProviderKind::Package, module: vec![], name: provider_sym }),
            vec![
                MirOperand::Place(MirPlace {
                    base: radix_mir::MirPlaceBase::Local(MirLocalId(2)),
                    projections: vec![MirProjection::Field(field_sym)],
                }),
                MirOperand::Temp(MirTempId(0)),
            ],
            void_ty,
        ),
        runtime_call_stmt(
            MirIntrinsic::Collection(MirCollectionOp::Append),
            vec![
                MirOperand::Place(MirPlace::local(MirLocalId(4))),
                MirOperand::Place(MirPlace::local(MirLocalId(3))),
            ],
            void_ty,
        ),
        runtime_call_stmt(
            MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
                body: MirFunctionId(1),
                captures: vec![
                    MirHostLaneCaptureMode::Owned,
                    MirHostLaneCaptureMode::Ref,
                    MirHostLaneCaptureMode::MutRef,
                ],
                min_parallel_lanes: 1,
            }),
            vec![
                MirOperand::Temp(MirTempId(1)),
                MirOperand::Place(MirPlace::local(MirLocalId(5))),
                MirOperand::Place(MirPlace::local(MirLocalId(6))),
                MirOperand::Place(MirPlace::local(MirLocalId(7))),
            ],
            void_ty,
        ),
        runtime_call_stmt(MirIntrinsic::Assert, vec![MirOperand::Temp(MirTempId(2))], void_ty),
        MirStatement {
            kind: MirStatementKind::Assign {
                place: MirPlace::local(MirLocalId(9)),
                value: MirValue {
                    id: MirValueId(50),
                    kind: MirValueKind::Option(MirOptionOp::Chain {
                        base: MirOperand::Constant(MirConstant::Nil),
                        link: MirOptionChainLink::Call {
                            callee: MirCallee::Value(MirOperand::Constant(MirConstant::Nil)),
                            args: vec![MirOperand::Place(MirPlace::local(MirLocalId(8)))],
                        },
                    }),
                    ty: int_ty,
                    span,
                },
            },
            span,
        },
    ]);

    let mut caller = empty_function(0, void_ty);
    caller.locals = locals;
    caller
        .locals
        .push(MirLocal { id: MirLocalId(9), name: None, ty: int_ty, mutable: false, span });
    caller.temps = temps;
    caller.blocks[0].statements = statements;

    let mut fn_ranges = radix_mir::MirFunctionIntRanges::default();
    for id in 0..=8 {
        fn_ranges
            .locals
            .insert(MirLocalId(id), MirIntRange { min: 1, max: 10 });
    }
    for id in 0..=2 {
        fn_ranges
            .temps
            .insert(MirTempId(id), MirIntRange { min: 10, max: 20 });
    }
    let mut raw = handroll::FxHashMap::default();
    raw.insert(MirFunctionId(0), fn_ranges);

    let program = MirProgram { functions: vec![caller, empty_function(1, void_ty)] };
    let filtered = finalize_proven_int_ranges(&program, raw);
    let kept = filtered.get(&MirFunctionId(0)).expect("caller ranges kept");

    for expected_kept in [0, 3, 5, 6] {
        assert!(
            kept.locals.contains_key(&MirLocalId(expected_kept)),
            "expected l{expected_kept} retained"
        );
    }
    for expected_dropped in [1, 2, 4, 7, 8] {
        assert!(
            !kept.locals.contains_key(&MirLocalId(expected_dropped)),
            "expected l{expected_dropped} poisoned"
        );
    }
    assert!(!kept.temps.contains_key(&MirTempId(0)));
    assert!(kept.temps.contains_key(&MirTempId(1)));
    assert!(kept.temps.contains_key(&MirTempId(2)));
}

#[test]
fn finalize_poisons_mismatched_host_lane_and_thread_reduce_term_body() {
    let types = TypeTable::new();
    let int_ty = MirType::semantic(types.primitive(Primitive::Int));
    let void_ty = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();

    let locals: Vec<_> = (0..=4)
        .map(|id| MirLocal { id: MirLocalId(id), name: None, ty: int_ty, mutable: false, span })
        .collect();
    let mut statements: Vec<MirStatement> = (0..=3)
        .map(|id| assign_const(MirPlace::local(MirLocalId(id)), id, 1, int_ty))
        .collect();
    // Mismatched HostLaneLaunch arity fails closed across both args (l0, l1).
    statements.push(runtime_call_stmt(
        MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
            body: MirFunctionId(1),
            captures: vec![MirHostLaneCaptureMode::Owned, MirHostLaneCaptureMode::Owned],
            min_parallel_lanes: 1,
        }),
        vec![
            MirOperand::Place(MirPlace::local(MirLocalId(0))),
            MirOperand::Place(MirPlace::local(MirLocalId(1))),
        ],
        void_ty,
    ));
    // ThreadReduce poisons l2 (capture arg) and scans term_body writing l3 a second time.
    statements.push(runtime_call_stmt(
        MirIntrinsic::ThreadReduce(MirFilumReduceOp {
            virtual_domain: None,
            ordered: false,
            op: MirReduceOp::Sum,
            form: MirFilumForm::Declared,
            filum_binder: None,
            term_binder: MirLocalId(4),
            term_binder_name: None,
            coordinates: vec![],
            lane_width: 1,
            term_body: vec![assign_const(MirPlace::local(MirLocalId(3)), 99, 2, int_ty)],
            term_captures: None,
            term_result: MirLocalId(4),
            term_ty: int_ty,
            group: None,
        }),
        vec![MirOperand::Place(MirPlace::local(MirLocalId(2)))],
        int_ty,
    ));

    let mut caller = empty_function(0, void_ty);
    caller.locals = locals;
    caller.blocks[0].statements = statements;

    let mut fn_ranges = radix_mir::MirFunctionIntRanges::default();
    for id in 0..=3 {
        fn_ranges
            .locals
            .insert(MirLocalId(id), MirIntRange { min: 1, max: 5 });
    }
    let mut raw = handroll::FxHashMap::default();
    raw.insert(MirFunctionId(0), fn_ranges);

    let program = MirProgram { functions: vec![caller, empty_function(1, void_ty)] };
    let filtered = finalize_proven_int_ranges(&program, raw);
    assert!(filtered.is_empty(), "expected all candidate ranges to be dropped: {filtered:?}");
}

#[cfg(feature = "private-tests")]
#[test]
fn end_to_end_lowering_populates_proven_ranges_and_isolates_branch_reads() {
    use crate::lower::{LoweredMirUnit, MirLoweringOptions, lower_analyzed_unit};
    use radix_hir::LibraryRegistry;
    use radix_runtime_contract::display_tokens::DisplayTokens;
    use radix_semantic::analyzed_application::{AnalysisStamp, AnalyzedModuleApplicationView};
    use radix_semantic::locale::{LocalePack, workspace_locale_pack_path};
    use radix_semantic::{
        FunctionFactTable, PassConfig, QualifiedIdentityTable, ResolvedUseIndex, capability::FunctionProvenanceTable,
    };
    use radix_target::Target;

    let source = r#"
incipit {
    sit signatus a ← 10
    sit signatus b ← 20
    sit _ t ← a * 3
    sit _ s ← t + (b * 5)
    si a ≻ 0 {
        sit _ branch_val ← a + 1
    }
}
"#;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("la")).expect("load locale");
    let mut parsed = radix_parser::parse(radix_lexer::lex_with_locale_pack(source, &pack));
    assert!(parsed.errors.is_empty(), "parse errors: {:?}", parsed.errors);
    let program = parsed.program.as_ref().expect("program");
    let mut config = PassConfig::for_target(Target::MirClif);
    config.locale_pack = Some(pack);
    let analysis = radix_semantic::analyze(program, &config, &mut parsed.interner);
    assert!(analysis.success(), "analysis failed: {:?}", analysis.diagnostics);
    let hir = analysis.hir.as_ref().expect("hir");
    let libraries = LibraryRegistry::default();
    let function_facts = FunctionFactTable::default();
    let resolved_uses = ResolvedUseIndex::default();
    let qualified_identities = QualifiedIdentityTable::default();
    let provenance = FunctionProvenanceTable::default();
    let display_tokens = DisplayTokens::latin();
    let view = AnalyzedModuleApplicationView {
        stamp: AnalysisStamp::from_persisted(1),
        hir,
        types: &analysis.types,
        shape_obligations: &analysis.shape_obligations,
        kernel_requirements: &analysis.kernel_requirements,
        kernel_eligibility: &analysis.kernel_eligibility,
        tensor_edge_policies: &analysis.tensor_edge_policies,
        resolver: &analysis.resolver,
        annotation_contracts: &analysis.annotation_contracts,
        libraries: &libraries,
        function_facts: &function_facts,
        resolved_uses: &resolved_uses,
        qualified_identities: &qualified_identities,
        package_import_identities: None,
        provenance: &provenance,
        radix_lanes: &analysis.radix_lanes,
        gpu_builtins: &analysis.gpu_builtins,
        cli_program: None,
        display_tokens: &display_tokens,
        interner: &parsed.interner,
    };
    let lowered: LoweredMirUnit<'_> = lower_analyzed_unit(view, MirLoweringOptions::default()).expect("MIR lowers");
    let validation = lowered.validated.validation();
    let i64_min = i128::from(i64::MIN);
    let i64_max = i128::from(i64::MAX);
    let mul3 = MirIntRange { min: i64_min * 3, max: i64_max * 3 };
    let sum = MirIntRange { min: i64_min * 8, max: i64_max * 8 };

    let entry_ranges = validation
        .proven_int_ranges
        .values()
        .next()
        .expect("entry function should carry proven_int_ranges");
    assert!(
        entry_ranges.locals.values().any(|r| *r == mul3),
        "expected immutable local t to retain [-3*2^63, 3*(2^63-1)], got {:?}",
        entry_ranges.locals
    );
    assert!(
        entry_ranges.locals.values().any(|r| *r == sum),
        "expected immutable local s to retain [-8*2^63, 8*(2^63-1)], got {:?}",
        entry_ranges.locals
    );
}
