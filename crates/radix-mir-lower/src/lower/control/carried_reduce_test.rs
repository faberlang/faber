//! MIR structure proofs for carried-state reduction lowering.
//!
//! Pins the lowered CFG and storage invariants directly: one mutable state slot initialized once,
//! `ReduceNext` assigning and continuing the innermost nest loop (even past an inner ordinary
//! loop), `ReduceStop` releasing inner resource scopes down to entry depth and jumping to the
//! reduction exit, and zero synthetic closure environments allocated.

use super::super::*;

fn int_lit(id: u32, value: u64, ty: TypeId) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(ty),
        span: Span::default(),
    }
}

#[test]
fn carried_reduce_lowers_inline_fold_without_closure_and_releases_on_stop() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let bivalens = types.primitive(Primitive::Bool);
    let resource_def = DefId(700);
    let resource_ty = types.intern(Type::Struct(resource_def));

    let carry_def = DefId(701);
    let item_def = DefId(702);
    let local_res_def = DefId(703);

    let mut builder = FunctionBuilder::new(&types);
    builder.context.frozen_mut().channels.sermo = Some(resource_def);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    builder.begin_resource_scope();
    let outer_temp = builder.push_temp(MirType::semantic(resource_ty), Span::default());

    let range = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_lit(11, 0, numerus)),
            end: Box::new(int_lit(12, 5, numerus)),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
        },
        ty: None,
        span: Span::default(),
    };

    // Body:
    //   let Resource r
    //   if item == 3 { stop }
    //   return carry + item
    let body = HirBlock::simple(
        vec![
            HirStatement {
                id: HirId(13),
                kind: HirStatementKind::Local(HirLocal {
                    def_id: local_res_def,
                    name: Symbol(13),
                    ty: Some(resource_ty),
                    init: None,
                    mutable: false,
                    is_await: false,
                    runtime_provided: false,
                    await_store: None,
                    size: radix_hir::HirLocalSize::None,
                }),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(14),
                kind: HirStatementKind::Expr(HirExpression {
                    id: HirId(15),
                    kind: HirExpressionKind::If {
                        cond: Box::new(HirExpression {
                            id: HirId(16),
                            kind: HirExpressionKind::Binary(
                                HirBinOp::Eq,
                                Box::new(HirExpression {
                                    id: HirId(17),
                                    kind: HirExpressionKind::Path(item_def),
                                    ty: Some(numerus),
                                    span: Span::default(),
                                }),
                                Box::new(int_lit(18, 3, numerus)),
                            ),
                            ty: Some(bivalens),
                            span: Span::default(),
                        }),
                        then_block: HirBlock::simple(
                            vec![HirStatement {
                                id: HirId(19),
                                kind: HirStatementKind::ReduceStop,
                                span: Span::default(),
                            }],
                            None,
                            Span::default(),
                        ),
                        then_catch: None,
                        else_block: None,
                    },
                    ty: Some(vacuum),
                    span: Span::default(),
                }),
                span: Span::default(),
            },
            HirStatement {
                id: HirId(20),
                kind: HirStatementKind::ReduceNext(HirExpression {
                    id: HirId(21),
                    kind: HirExpressionKind::Binary(
                        HirBinOp::Add,
                        Box::new(HirExpression {
                            id: HirId(22),
                            kind: HirExpressionKind::Path(carry_def),
                            ty: Some(numerus),
                            span: Span::default(),
                        }),
                        Box::new(HirExpression {
                            id: HirId(23),
                            kind: HirExpressionKind::Path(item_def),
                            ty: Some(numerus),
                            span: Span::default(),
                        }),
                    ),
                    ty: Some(numerus),
                    span: Span::default(),
                }),
                span: Span::default(),
            },
        ],
        None,
        Span::default(),
    );

    let nest = HirExpression {
        id: HirId(30),
        kind: HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates: Vec::new(),
            filum: None,
            binding: item_def,
            binding_name: Symbol(30),
            binding_ty: Some(numerus),
            mutable: false,
            iter: Box::new(range),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body,
        },
        ty: Some(vacuum),
        span: Span::default(),
    };

    let carried = HirExpression {
        id: HirId(40),
        kind: HirExpressionKind::CarriedReduce {
            init: Box::new(int_lit(41, 0, numerus)),
            carry: (carry_def, Symbol(40)),
            state_ty: Some(numerus),
            levels: 1,
            nest: Box::new(nest),
        },
        ty: Some(numerus),
        span: Span::default(),
    };

    let result = builder
        .lower_carried_reduce_expr(&carried)
        .expect("carried reduce lowers");
    assert!(builder.errors.is_empty(), "lowering errors: {:?}", builder.errors);
    assert!(
        builder.closures.environments.is_empty(),
        "carried reduce must not allocate a closure environment"
    );
    assert!(
        builder.synthetics.functions.is_empty(),
        "carried reduce must not synthesize a closure function"
    );

    // Result reads the carried state slot directly.
    let state_local = builder.bindings.get(&carry_def).expect("carry bound").local;
    assert_eq!(result, MirOperand::Place(MirPlace::local(state_local)));

    // Enclosing resource scope stays intact after the carried reduce finishes.
    assert_eq!(builder.scopes.resource_scopes.len(), 1);
    assert_eq!(builder.scopes.resource_scopes[0].temps, vec![outer_temp]);

    // At least one stop/next edge releases the body-local resource, and never releases `outer_temp`.
    let body_res_local = builder
        .bindings
        .get(&local_res_def)
        .expect("body local bound")
        .local;
    let released_operands: Vec<&MirOperand> =
        builder
            .blocks
            .iter()
            .flat_map(|block| block.statements.iter())
            .filter_map(|stmt| match &stmt.kind {
                MirStatementKind::RuntimeCall {
                    call:
                        MirRuntimeCall {
                            intrinsic: MirIntrinsic::Channel(radix_mir::MirSermoOp::ReleaseStorage), args, ..
                        },
                    ..
                } => args.first(),
                _ => None,
            })
            .collect();
    assert!(
        released_operands.contains(&&MirOperand::Place(MirPlace::local(body_res_local))),
        "expected body-local resource release on ReduceNext/ReduceStop edges: {released_operands:?}"
    );
    assert!(
        !released_operands.contains(&&MirOperand::Temp(outer_temp)),
        "carried reduce edges must not release outer resource scopes: {released_operands:?}"
    );
}

/// A carried fold checks unequal joined ranges before entering its body.
/// The bounds are dynamic parameters, so the walk preflights exact cardinalities
/// and traps on mismatch before any fold step runs.
#[test]
fn carried_reduce_joined_range_lockstep_head_checks_mismatch() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let interval = types.intervallum(numerus);
    let vacuum = types.primitive(Primitive::Void);

    let carry_def = DefId(801);
    let first_def = DefId(802);
    let second_def = DefId(803);
    let first_end = DefId(804);
    let second_end = DefId(805);

    let mut builder = FunctionBuilder::new(&types);
    builder.add_param(first_end, Symbol(804), numerus, HirParamMode::Owned, Span::default());
    builder.add_param(second_end, Symbol(805), numerus, HirParamMode::Owned, Span::default());
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    let source = |end: DefId, id: u32| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_lit(id + 10, 0, numerus)),
            end: Box::new(HirExpression {
                id: HirId(id + 11),
                kind: HirExpressionKind::Path(end),
                ty: Some(numerus),
                span: Span::default(),
            }),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: true,
        },
        ty: Some(interval),
        span: Span::default(),
    };
    let nest = HirExpression {
        id: HirId(830),
        kind: HirExpressionKind::ForLockstep {
            sources: vec![source(first_end, 831), source(second_end, 832)],
            coordinates: Vec::new(),
            bindings: vec![(first_def, Symbol(31)), (second_def, Symbol(32))],
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(Vec::new(), None, Span::default()),
            mutable: false,
            thread: None,
        },
        ty: Some(vacuum),
        span: Span::default(),
    };
    let carried = HirExpression {
        id: HirId(840),
        kind: HirExpressionKind::CarriedReduce {
            init: Box::new(int_lit(841, 0, numerus)),
            carry: (carry_def, Symbol(40)),
            state_ty: Some(numerus),
            levels: 1,
            nest: Box::new(nest),
        },
        ty: Some(numerus),
        span: Span::default(),
    };

    let result = builder.lower_carried_reduce_expr(&carried);
    assert!(result.is_some(), "the carried fold must lower");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    assert!(builder.bindings.contains_key(&carry_def), "carry state remains bound");
    assert!(
        builder
            .blocks
            .iter()
            .any(|block| block.statements.iter().any(|statement| matches!(
                &statement.kind,
                MirStatementKind::RuntimeCall { call: MirRuntimeCall { intrinsic: MirIntrinsic::Panic, .. }, .. }
            ))),
        "unequal ranges trap rather than walking a common prefix"
    );
}

/// A carried fold in a device body lowers through the same inline CFG as the host route.
/// The state slot is initialized once, `ReduceNext` stores to it, and the loop exits to the
/// reduction exit with the state read, so device admission is the real fold and not a refusal.
#[test]
fn carried_reduce_lowers_inline_fold_in_device_lowering() {
    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let carry_def = DefId(711);
    let range = HirExpression {
        id: HirId(712),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_lit(713, 0, numerus)),
            end: Box::new(int_lit(714, 3, numerus)),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
        },
        ty: None,
        span: Span::default(),
    };
    let nest = HirExpression {
        id: HirId(715),
        kind: HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates: Vec::new(),
            filum: None,
            binding: DefId(716),
            binding_name: Symbol(716),
            binding_ty: Some(numerus),
            mutable: false,
            iter: Box::new(range),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(
                vec![HirStatement {
                    id: HirId(717),
                    kind: HirStatementKind::ReduceNext(int_lit(718, 9, numerus)),
                    span: Span::default(),
                }],
                None,
                Span::default(),
            ),
        },
        ty: Some(vacuum),
        span: Span::default(),
    };
    let carried = HirExpression {
        id: HirId(719),
        kind: HirExpressionKind::CarriedReduce {
            init: Box::new(int_lit(720, 7, numerus)),
            carry: (carry_def, Symbol(720)),
            state_ty: Some(numerus),
            levels: 1,
            nest: Box::new(nest),
        },
        ty: Some(numerus),
        span: Span::default(),
    };
    let mut builder = FunctionBuilder::new(&types);
    builder.device.role = Some(MirDeviceRole::Kernel);
    builder.context.kernel_lowering = KernelLowering::Device;
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let result = builder.lower_carried_reduce_expr(&carried);
    assert!(result.is_some(), "device carried reduce must lower");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let state = builder.bindings.get(&carry_def).expect("carry bound").local;
    assert_eq!(result, Some(MirOperand::Place(MirPlace::local(state))));
    let stores = builder
        .blocks
        .iter()
        .flat_map(|block| &block.statements)
        .filter(|stmt| matches!(&stmt.kind, MirStatementKind::Assign { place, .. } if *place == MirPlace::local(state)))
        .count();
    assert_eq!(stores, 2, "the initial state and one next replacement");
    assert!(
        builder.blocks.iter().any(
            |block| matches!(&block.terminator, Some(term) if matches!(term.kind, MirTerminatorKind::Branch { .. }))
        ),
        "the fold must emit a loop condition"
    );
}

/// Exercise the device CFG builder without relaxing the device admission guard.
#[test]
fn carried_reduce_device_fold_builder_handles_range_and_stop() {
    for leg in 0..3 {
        let types = TypeTable::new();
        let numerus = types.primitive(Primitive::Int);
        let vacuum = types.primitive(Primitive::Void);
        let carry = DefId(801);
        let range = HirExpression {
            id: HirId(801),
            kind: HirExpressionKind::Range {
                descending: false,
                start: Box::new(int_lit(802, 0, numerus)),
                end: Box::new(int_lit(803, 3, numerus)),
                step: None,
                step_fact: radix_hir::HirRangeStepFact::Absent,
                kind: HirRangeKind::Exclusive,
                implied_start: false,
            },
            ty: None,
            span: Span::default(),
        };
        let nest = HirExpression {
            id: HirId(804),
            kind: HirExpressionKind::For {
                mode: HirForMode::Range,
                coordinates: Vec::new(),
                filum: None,
                binding: DefId(802),
                binding_name: Symbol(802),
                binding_ty: Some(numerus),
                mutable: false,
                iter: Box::new(range),
                guard_prelude_len: 0,
                guard: None,
                filter: None,
                body: HirBlock::simple(
                    if leg == 0 {
                        vec![]
                    } else {
                        vec![HirStatement {
                            id: HirId(805),
                            kind: if leg == 2 {
                                HirStatementKind::ReduceStop
                            } else {
                                HirStatementKind::ReduceNext(int_lit(808, 9, numerus))
                            },
                            span: Span::default(),
                        }]
                    },
                    None,
                    Span::default(),
                ),
            },
            ty: Some(vacuum),
            span: Span::default(),
        };
        let carried = HirExpression {
            id: HirId(806),
            kind: HirExpressionKind::CarriedReduce {
                init: Box::new(int_lit(807, 7, numerus)),
                carry: (carry, Symbol(801)),
                state_ty: Some(numerus),
                levels: 1,
                nest: Box::new(nest),
            },
            ty: Some(numerus),
            span: Span::default(),
        };
        let mut builder = FunctionBuilder::new(&types);
        builder.device.role = Some(MirDeviceRole::Kernel);
        builder.context.kernel_lowering = KernelLowering::Device;
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let result = builder
            .lower_carried_reduce_fold(&carried)
            .expect("device fold CFG");
        assert!(builder.errors.is_empty(), "{:?}", builder.errors);
        let state = builder.bindings.get(&carry).expect("carry bound").local;
        assert_eq!(result, MirOperand::Place(MirPlace::local(state)));
        assert!(builder.blocks.len() > 2, "fold must emit loop and exit blocks");
        let state_stores = builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .filter(
                |stmt| matches!(&stmt.kind, MirStatementKind::Assign { place, .. } if *place == MirPlace::local(state)),
            )
            .count();
        assert_eq!(
            state_stores,
            if leg == 1 { 2 } else { 1 },
            "only next replaces the initial state"
        );
        let exit = builder.storage.frontier.current().expect("exit block");
        if leg == 2 {
            assert!(
                builder
                    .blocks
                    .iter()
                    .filter(
                        |block| matches!(&block.terminator, Some(term) if term.kind == MirTerminatorKind::Goto(exit))
                    )
                    .count()
                    >= 2,
                "stop and normal completion must reach the exit"
            );
        }
    }
}

/// Lockstep fold construction must bind both tensor sources before lowering a state update.
/// The device form counts elements from axis extents and reads cells linearly, so no host
/// `Length` or `TensorFlatten` call may be emitted.
#[test]
fn carried_reduce_device_fold_builder_handles_lockstep() {
    check_device_lockstep(false);
    check_device_lockstep(true);
}

fn check_device_lockstep(dynamic: bool) {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let lit = types.intern_index(radix_types::IndexExpr::Literal(4));
    let dimensions = if dynamic {
        let extent = types.intern_index(radix_types::IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(
            DefId(999),
        )));
        vec![extent, lit]
    } else {
        vec![lit]
    };
    let shape = types.intern_index(radix_types::IndexExpr::Tuple(dimensions));
    let tensor = types.intern(Type::Tensor(numerus, shape));
    let mut builder = FunctionBuilder::new(&types);
    builder.device.role = Some(MirDeviceRole::Kernel);
    builder.context.kernel_lowering = KernelLowering::Device;
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let mut sources = Vec::new();
    for id in [901, 902] {
        let def = DefId(id);
        let local = builder.next_local_id();
        let ty = MirType::semantic(tensor);
        builder.storage.locals.push(MirLocalDecl {
            id: local,
            name: Some(Symbol(id)),
            ty,
            mutable: false,
            span: Span::default(),
        });
        builder.bindings.insert(def, LocalBinding { local, ty });
        sources.push(HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Path(def),
            ty: Some(tensor),
            span: Span::default(),
        });
    }
    let carry = DefId(903);
    let nest = HirExpression {
        id: HirId(904),
        kind: HirExpressionKind::ForLockstep {
            sources,
            coordinates: vec![],
            bindings: vec![(DefId(905), Symbol(905)), (DefId(906), Symbol(906))],
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(
                vec![HirStatement {
                    id: HirId(907),
                    kind: HirStatementKind::ReduceNext(HirExpression {
                        id: HirId(908),
                        kind: HirExpressionKind::Path(DefId(906)),
                        ty: Some(numerus),
                        span: Span::default(),
                    }),
                    span: Span::default(),
                }],
                None,
                Span::default(),
            ),
            mutable: false,
            thread: None,
        },
        ty: Some(vacuum),
        span: Span::default(),
    };
    let carried = HirExpression {
        id: HirId(909),
        kind: HirExpressionKind::CarriedReduce {
            init: Box::new(int_lit(910, 0, numerus)),
            carry: (carry, Symbol(903)),
            state_ty: Some(numerus),
            levels: 1,
            nest: Box::new(nest),
        },
        ty: Some(numerus),
        span: Span::default(),
    };
    let result = builder
        .lower_carried_reduce_fold(&carried)
        .expect("device lockstep fold CFG");
    assert!(builder.errors.is_empty(), "{:?}", builder.errors);
    let state = builder.bindings.get(&carry).expect("carry bound").local;
    assert_eq!(result, MirOperand::Place(MirPlace::local(state)));
    let mut indices = Vec::new();
    for (source, binder) in [(901, 905), (902, 906)] {
        let source_local = builder.bindings.get(&DefId(source)).unwrap().local;
        let binder_local = builder.bindings.get(&DefId(binder)).unwrap().local;
        let index = builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .find_map(|stmt| {
                let MirStatementKind::Assign { place, value } = &stmt.kind else {
                    return None;
                };
                if *place != MirPlace::local(binder_local) {
                    return None;
                }
                let radix_mir::MirValueKind::Operand(MirOperand::Place(source)) = &value.kind else {
                    return None;
                };
                if source.base != radix_mir::MirPlaceBase::Local(source_local) {
                    return None;
                }
                let [radix_mir::MirProjection::Index(index)] = source.projections.as_slice() else {
                    return None;
                };
                Some(index.clone())
            })
            .expect("binder must read its corresponding indexed source");
        indices.push(index);
    }
    assert_eq!(indices[0], indices[1], "both sources use the same iteration index");
    let second_binder = builder.bindings.get(&DefId(906)).unwrap().local;
    assert!(
        builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|stmt| {
                matches!(&stmt.kind, MirStatementKind::Assign { place, value }
            if *place == MirPlace::local(state)
                && value.kind == radix_mir::MirValueKind::Operand(MirOperand::Place(MirPlace::local(second_binder))))
            }),
        "the update must read the second source binder"
    );
    assert!(
        builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .all(|stmt| !matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(
                        call.intrinsic,
                        MirIntrinsic::Collection(MirCollectionOp::Length | MirCollectionOp::TensorFlatten)
                    )
            )),
        "the device lockstep form may not emit host Length or TensorFlatten calls"
    );
    assert!(
        builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .all(|stmt| !matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Panic)
            )),
        "a proven device lockstep must not emit a mismatch panic"
    );
    if dynamic {
        let statements: Vec<_> = builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .collect();
        for source in [901, 902] {
            let local = builder.bindings.get(&DefId(source)).unwrap().local;
            for axis in [0, 1] {
                assert!(statements.iter().any(|stmt| matches!(
                    &stmt.kind,
                    MirStatementKind::Assign { value: MirValue { kind: MirValueKind::TensorExtent { tensor: MirOperand::Place(place), axis: found }, .. }, .. }
                        if *place == MirPlace::local(local) && *found == axis
                )), "each source must read each dynamic axis");
            }
        }
        assert_eq!(
            statements
                .iter()
                .filter(|stmt| matches!(
                    &stmt.kind,
                    MirStatementKind::Assign {
                        value: MirValue { kind: MirValueKind::Binary { op: MirBinOp::Mul, .. }, .. },
                        ..
                    }
                ))
                .count(),
            2,
            "each rank-two source needs an extent product"
        );
        assert!(statements.iter().all(|stmt| !matches!(
            &stmt.kind,
            MirStatementKind::RuntimeCall { call, .. } if matches!(call.intrinsic, MirIntrinsic::Collection(MirCollectionOp::TensorShape))
        )), "dynamic extents must not use host tensor shape calls");
        return;
    }
    assert!(
        builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .any(|stmt| matches!(
                &stmt.kind,
                MirStatementKind::Assign {
                    value: MirValue {
                        kind: MirValueKind::Binary {
                            op: MirBinOp::Lt,
                            rhs: MirOperand::Constant(MirConstant::Int(4)),
                            ..
                        },
                        ..
                    },
                    ..
                }
            )),
        "the literal axis extent is the loop bound"
    );
}

/// A device lockstep source that is not a tensor keeps the host-only surface refused by name
/// instead of falling through to `Length`/`TensorFlatten`.
#[test]
fn carried_reduce_device_lockstep_refuses_non_tensor_sources() {
    let mut types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let array = types.intern(Type::Array(numerus));
    let mut builder = FunctionBuilder::new(&types);
    builder.device.role = Some(MirDeviceRole::Kernel);
    builder.context.kernel_lowering = KernelLowering::Device;
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    let mut sources = Vec::new();
    for id in [911, 912] {
        let def = DefId(id);
        let local = builder.next_local_id();
        let ty = MirType::semantic(array);
        builder.storage.locals.push(MirLocalDecl {
            id: local,
            name: Some(Symbol(id)),
            ty,
            mutable: false,
            span: Span::default(),
        });
        builder.bindings.insert(def, LocalBinding { local, ty });
        sources.push(HirExpression {
            id: HirId(id),
            kind: HirExpressionKind::Path(def),
            ty: Some(array),
            span: Span::default(),
        });
    }
    let nest = HirExpression {
        id: HirId(913),
        kind: HirExpressionKind::ForLockstep {
            sources,
            coordinates: vec![],
            bindings: vec![(DefId(914), Symbol(914)), (DefId(915), Symbol(915))],
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body: HirBlock::simple(vec![], None, Span::default()),
            mutable: false,
            thread: None,
        },
        ty: Some(vacuum),
        span: Span::default(),
    };
    let carried = HirExpression {
        id: HirId(916),
        kind: HirExpressionKind::CarriedReduce {
            init: Box::new(int_lit(917, 0, numerus)),
            carry: (DefId(918), Symbol(918)),
            state_ty: Some(numerus),
            levels: 1,
            nest: Box::new(nest),
        },
        ty: Some(numerus),
        span: Span::default(),
    };
    assert!(builder.lower_carried_reduce_fold(&carried).is_none());
    assert!(
        builder
            .errors
            .iter()
            .any(|error| error.issue == "unsupported_mir_lowering_device_lockstep_source_before_mir_lowering_not_yet"),
        "expected the named device lockstep refusal, got {:?}",
        builder.errors
    );
    assert!(
        builder
            .blocks
            .iter()
            .flat_map(|block| &block.statements)
            .all(|stmt| !matches!(
                &stmt.kind,
                MirStatementKind::RuntimeCall { call, .. }
                    if matches!(
                        call.intrinsic,
                        MirIntrinsic::Collection(MirCollectionOp::Length | MirCollectionOp::TensorFlatten)
                    )
            )),
        "the refusal must not fall through to host length or flatten calls"
    );
}

/// A device lockstep tensor with unknown or rank-zero shape is refused by name: neither has a
/// non-empty extent product or a linear cell read.
#[test]
fn carried_reduce_device_lockstep_refuses_unranked_tensor_sources() {
    for shape in [
        radix_types::IndexExpr::LengthRange { min: 1, max: None, inclusive: false },
        radix_types::IndexExpr::Tuple(vec![]),
    ] {
        let mut types = TypeTable::new();
        let numerus = types.primitive(Primitive::Int);
        let vacuum = types.primitive(Primitive::Void);
        let shape = types.intern_index(shape);
        let tensor = types.intern(Type::Tensor(numerus, shape));
        let mut builder = FunctionBuilder::new(&types);
        builder.device.role = Some(MirDeviceRole::Kernel);
        builder.context.kernel_lowering = KernelLowering::Device;
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let mut sources = Vec::new();
        for id in [921, 922] {
            let def = DefId(id);
            let local = builder.next_local_id();
            let ty = MirType::semantic(tensor);
            builder.storage.locals.push(MirLocalDecl {
                id: local,
                name: Some(Symbol(id)),
                ty,
                mutable: false,
                span: Span::default(),
            });
            builder.bindings.insert(def, LocalBinding { local, ty });
            sources.push(HirExpression {
                id: HirId(id),
                kind: HirExpressionKind::Path(def),
                ty: Some(tensor),
                span: Span::default(),
            });
        }
        let nest = HirExpression {
            id: HirId(923),
            kind: HirExpressionKind::ForLockstep {
                sources,
                coordinates: vec![],
                bindings: vec![(DefId(924), Symbol(924)), (DefId(925), Symbol(925))],
                guard_prelude_len: 0,
                guard: None,
                filter: None,
                body: HirBlock::simple(vec![], None, Span::default()),
                mutable: false,
                thread: None,
            },
            ty: Some(vacuum),
            span: Span::default(),
        };
        let carried = HirExpression {
            id: HirId(926),
            kind: HirExpressionKind::CarriedReduce {
                init: Box::new(int_lit(927, 0, numerus)),
                carry: (DefId(928), Symbol(928)),
                state_ty: Some(numerus),
                levels: 1,
                nest: Box::new(nest),
            },
            ty: Some(numerus),
            span: Span::default(),
        };
        assert!(builder.lower_carried_reduce_fold(&carried).is_none());
        assert!(
            builder.errors.iter().any(|error| error.issue
                == "unsupported_mir_lowering_device_lockstep_tensor_rank_before_mir_lowering_not_yet"),
            "expected the named device rank refusal, got {:?}",
            builder.errors
        );
    }
}

/// Malformed nests must fail before allocating a carried-state slot, even on the
/// device CFG construction path.
#[test]
fn carried_reduce_device_fold_builder_rejects_missing_nest() {
    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let carried = HirExpression {
        id: HirId(950),
        kind: HirExpressionKind::CarriedReduce {
            init: Box::new(int_lit(951, 7, numerus)),
            carry: (DefId(950), Symbol(950)),
            state_ty: Some(numerus),
            levels: 1,
            nest: Box::new(int_lit(952, 0, numerus)),
        },
        ty: Some(numerus),
        span: Span::default(),
    };
    let mut builder = FunctionBuilder::new(&types);
    builder.device.role = Some(MirDeviceRole::Kernel);
    builder.context.kernel_lowering = KernelLowering::Device;
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);

    assert!(builder.lower_carried_reduce_fold(&carried).is_none());
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        MirError::validation(Span::default(), "carried reduction nest has no innermost loop").issue
    );
    assert!(builder.storage.locals.is_empty(), "no state slot may be allocated");
    assert!(
        builder
            .blocks
            .iter()
            .all(|block| block.statements.is_empty())
    );
}

/// An earlier loop expression is not the nested loop when another statement follows it.
#[test]
fn carried_reduce_device_fold_builder_rejects_nonfinal_nested_loop() {
    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let vacuum = types.primitive(Primitive::Void);
    let range = || HirExpression {
        id: HirId(960),
        kind: HirExpressionKind::Range {
            descending: false,
            start: Box::new(int_lit(961, 0, numerus)),
            end: Box::new(int_lit(962, 2, numerus)),
            step: None,
            step_fact: radix_hir::HirRangeStepFact::Absent,
            kind: HirRangeKind::Exclusive,
            implied_start: false,
        },
        ty: None,
        span: Span::default(),
    };
    let make_loop = |id, body| HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::For {
            mode: HirForMode::Range,
            coordinates: vec![],
            filum: None,
            binding: DefId(id),
            binding_name: Symbol(id),
            binding_ty: Some(numerus),
            mutable: false,
            iter: Box::new(range()),
            guard_prelude_len: 0,
            guard: None,
            filter: None,
            body,
        },
        ty: Some(vacuum),
        span: Span::default(),
    };
    let inner = make_loop(963, HirBlock::simple(vec![], None, Span::default()));
    let outer = make_loop(
        964,
        HirBlock::simple(
            vec![
                HirStatement { id: HirId(965), kind: HirStatementKind::Expr(inner), span: Span::default() },
                HirStatement { id: HirId(966), kind: HirStatementKind::Pass, span: Span::default() },
            ],
            None,
            Span::default(),
        ),
    );
    let carried = HirExpression {
        id: HirId(967),
        kind: HirExpressionKind::CarriedReduce {
            init: Box::new(int_lit(968, 0, numerus)),
            carry: (DefId(967), Symbol(967)),
            state_ty: Some(numerus),
            levels: 2,
            nest: Box::new(outer),
        },
        ty: Some(numerus),
        span: Span::default(),
    };
    let mut builder = FunctionBuilder::new(&types);
    builder.device.role = Some(MirDeviceRole::Kernel);
    builder.context.kernel_lowering = KernelLowering::Device;
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    assert!(builder.lower_carried_reduce_fold(&carried).is_none());
    assert_eq!(builder.errors.len(), 1);
    assert_eq!(
        builder.errors[0].issue,
        MirError::validation(Span::default(), "carried reduction nest has no innermost loop").issue
    );
    assert!(builder.storage.locals.is_empty());
}

#[test]
fn carried_reduce_nested_loop_lookup_accepts_final_expression_after_prelude() {
    let types = TypeTable::new();
    let numerus = types.primitive(Primitive::Int);
    let block = HirBlock::simple(
        vec![
            HirStatement { id: HirId(970), kind: HirStatementKind::Pass, span: Span::default() },
            HirStatement {
                id: HirId(971),
                kind: HirStatementKind::Expr(int_lit(972, 1, numerus)),
                span: Span::default(),
            },
        ],
        None,
        Span::default(),
    );
    assert_eq!(super::last_expr_stmt(&block).map(|expr| expr.id), Some(HirId(972)));
}

#[test]
fn source_shaped_carried_stop_is_refused_by_name() {
    use radix_hir::visit::HirVisitor;

    let types = TypeTable::new();
    let mut builder = FunctionBuilder::new(&types);
    let entry = builder.fresh_block(Span::default());
    builder.switch_to(entry);
    builder.visit_stmt(&HirStatement {
        id: HirId(1),
        kind: HirStatementKind::UnsupportedReduceStop,
        span: Span::default(),
    });
    assert!(
        builder
            .errors
            .iter()
            .any(|error| { error.issue == "unsupported_mir_lowering_carried_stop_source_shape_not_lowered" }),
        "expected the source-shaped stop refusal, got {:?}",
        builder.errors
    );
}

#[test]
fn carried_reduce_device_lockstep_refuses_unproven_equal_lengths() {
    for dynamic in [false, true] {
        let mut types = TypeTable::new();
        let int = types.primitive(Primitive::Int);
        let vacuum = types.primitive(Primitive::Void);
        let shapes = if dynamic {
            [901, 902].map(|id| {
                types.intern_index(radix_types::IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarBinding(
                    DefId(id),
                )))
            })
        } else {
            [4, 5].map(|n| types.intern_index(radix_types::IndexExpr::Literal(n)))
        };
        let tensors = shapes.map(|shape| types.intern(Type::Tensor(int, shape)));
        let mut builder = FunctionBuilder::new(&types);
        builder.device.role = Some(MirDeviceRole::Kernel);
        builder.context.kernel_lowering = KernelLowering::Device;
        let entry = builder.fresh_block(Span::default());
        builder.switch_to(entry);
        let sources: Vec<_> = tensors
            .into_iter()
            .enumerate()
            .map(|(i, ty)| HirExpression {
                id: HirId(900 + i as u32),
                kind: HirExpressionKind::Path(DefId(900 + i as u32)),
                ty: Some(ty),
                span: Span::default(),
            })
            .collect();
        let expr = HirExpression {
            id: HirId(910),
            kind: HirExpressionKind::Path(DefId(910)),
            ty: Some(vacuum),
            span: Span::default(),
        };
        let body = HirBlock::simple(vec![], None, Span::default());
        assert!(
            builder
                .lower_itera_lockstep_expr(
                    &sources,
                    &[],
                    &[(DefId(911), Symbol(911)), (DefId(912), Symbol(912))],
                    &body,
                    &expr
                )
                .is_none()
        );
        assert!(
            builder.errors.iter().any(|error| error.issue
                == "unsupported_mir_lowering_device_lockstep_equal_lengths_before_mir_lowering_not_yet"),
            "{:?}",
            builder.errors
        );
        assert!(
            builder
                .blocks
                .iter()
                .all(|block| block.statements.is_empty()),
            "refusal must precede source evaluation"
        );
    }
}
