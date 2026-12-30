use super::continuation_plan::plan;
use super::{Rep, Slot};
use radix_lexer::Span;
use radix_mir::*;
use radix_types::{BitsWidth, Primitive, TypeTable};

fn block(id: u32, statements: Vec<MirStatement>, kind: MirTerminatorKind) -> MirBlock {
    MirBlock {
        id: MirBlockId(id),
        statements,
        terminator: MirTerminator {
            kind,
            span: Span::default(),
        },
        span: Span::default(),
    }
}
fn yield_stmt(ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Suspend,
                args: vec![MirOperand::Constant(MirConstant::Int(1))],
                return_ty: ty,
            },
        },
        span: Span::default(),
    }
}
fn function(ty: MirType) -> MirFunction {
    MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![MirParam {
            local: MirLocalId(3),
            name: None,
            ty,
            mode: MirParamMode::Owned,
            span: Span::default(),
        }],
        locals: vec![MirLocal {
            id: MirLocalId(3),
            name: None,
            ty,
            mutable: false,
            span: Span::default(),
        }],
        temps: vec![MirTemp {
            id: MirTempId(1),
            ty,
            span: Span::default(),
        }],
        blocks: vec![],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_generator: true,
        is_arena: false,
        shader_stage: None,
        span: Span::default(),
    }
}
#[test]
fn continuation_reachable_branch_loop_and_multiple_yields_are_stable() {
    let types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Int));
    let mut f = function(ty);
    f.blocks = vec![
        block(
            0,
            vec![],
            MirTerminatorKind::Branch {
                condition: MirOperand::Constant(MirConstant::Bool(true)),
                then_block: MirBlockId(4),
                else_block: MirBlockId(1),
            },
        ),
        block(
            4,
            vec![yield_stmt(ty)],
            MirTerminatorKind::Goto(MirBlockId(1)),
        ),
        block(9, vec![yield_stmt(ty)], MirTerminatorKind::Return(None)),
        block(
            1,
            vec![yield_stmt(ty), yield_stmt(ty)],
            MirTerminatorKind::Goto(MirBlockId(4)),
        ),
    ];
    let p = plan(&f, &types, 33).unwrap();
    assert_eq!(
        p.points
            .iter()
            .map(|x| (x.pc, x.block.0, x.statement))
            .collect::<Vec<_>>(),
        vec![(1, 1, 0), (2, 1, 1), (3, 4, 0)]
    );
    assert_eq!(p.pc_offset, 48);
    assert_eq!(p.size, 96);
    assert_eq!(
        p.slots
            .iter()
            .map(|s| (s.slot, s.offset))
            .collect::<Vec<_>>(),
        vec![
            (Slot::Local(MirLocalId(3)), 64),
            (Slot::Temp(MirTempId(1)), 80)
        ]
    );
    assert!(p.slots.iter().all(|s| s.rep == Rep::Int && s.ty == ty));
}
#[test]
fn continuation_typed_slots_and_checked_frame() {
    let mut types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Int));
    let bits = MirType::semantic(types.bits(BitsWidth::B8));
    let mut f = function(ty);
    f.temps[0].ty = bits;
    f.blocks = vec![block(
        0,
        vec![yield_stmt(ty)],
        MirTerminatorKind::Return(None),
    )];
    let p = plan(&f, &types, 0).unwrap();
    assert!(matches!(p.slots[1].rep, Rep::Bits(BitsWidth::B8)));
    assert!(plan(&f, &types, u32::MAX).is_err());
    assert!(plan(&f, &types, i32::MAX as u32 - 15).is_err());
}
#[test]
fn continuation_declines_unsupported_state_and_missing_edges() {
    let mut types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Int));
    let mut f = function(ty);
    f.blocks = vec![block(0, vec![], MirTerminatorKind::Goto(MirBlockId(3)))];
    assert!(plan(&f, &types, 0).is_err());
    f.blocks = vec![block(
        0,
        vec![yield_stmt(ty)],
        MirTerminatorKind::Return(None),
    )];
    f.is_arena = true;
    assert!(plan(&f, &types, 0).is_err());
    f.is_arena = false;
    f.params[0].mode = MirParamMode::Ref;
    assert!(plan(&f, &types, 0).is_err());
    f.params[0].mode = MirParamMode::Owned;
    f.temps[0].ty = MirType::semantic(types.bits(BitsWidth::Width(128)));
    f.blocks[0].terminator.kind = MirTerminatorKind::Return(Some(MirOperand::Temp(MirTempId(1))));
    assert!(plan(&f, &types, 0).is_err());
}

#[test]
fn continuation_wide_temp_liveness_follows_loop_and_branch() {
    let mut types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let wide = MirType::semantic(
        types.sized_numeric(Primitive::Int, radix_types::NumericWidth::SignedBits(128)),
    );
    let mut f = function(number);
    f.temps.push(MirTemp {
        id: MirTempId(2),
        ty: wide,
        span: Span::default(),
    });
    let write = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(2)),
            value: MirValue {
                id: MirValueId(7),
                ty: wide,
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(4))),
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let consume = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(1)),
            value: MirValue {
                id: MirValueId(8),
                ty: number,
                kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(2))),
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    f.blocks = vec![
        block(0, vec![], MirTerminatorKind::Goto(MirBlockId(1))),
        block(
            1,
            vec![write.clone(), consume.clone(), yield_stmt(number)],
            MirTerminatorKind::Branch {
                condition: MirOperand::Constant(MirConstant::Bool(true)),
                then_block: MirBlockId(1),
                else_block: MirBlockId(2),
            },
        ),
        block(2, vec![], MirTerminatorKind::Return(None)),
    ];
    let p = plan(&f, &types, 33).unwrap();
    assert_eq!(p.size, 96);
    assert!(
        p.slots
            .iter()
            .all(|slot| slot.slot != Slot::Temp(MirTempId(2)))
    );
    f.blocks[2].statements.push(consume);
    assert_eq!(
        plan(&f, &types, 33).unwrap_err().shape,
        "continuation live wide temporary"
    );
}
#[test]
fn continuation_declines_value_used_after_yield() {
    let types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Int));
    let mut f = function(ty);
    let assignment = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(1)),
            value: MirValue {
                id: MirValueId(5),
                ty,
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(7))),
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    f.blocks = vec![block(
        0,
        vec![assignment, yield_stmt(ty)],
        MirTerminatorKind::Return(Some(MirOperand::Value(MirValueId(5)))),
    )];
    assert!(plan(&f, &types, 0).is_err());
}

#[test]
fn continuation_declines_cross_block_values() {
    let types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Int));
    let mut f = function(ty);
    let assignment = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(1)),
            value: MirValue {
                id: MirValueId(5),
                ty,
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(7))),
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    f.blocks = vec![
        block(
            0,
            vec![assignment, yield_stmt(ty)],
            MirTerminatorKind::Goto(MirBlockId(1)),
        ),
        block(
            1,
            vec![],
            MirTerminatorKind::Return(Some(MirOperand::Value(MirValueId(5)))),
        ),
    ];
    assert!(plan(&f, &types, 0).is_err());
}

#[test]
fn continuation_void_return_yields_integer_in_loop() {
    let types = TypeTable::new();
    let number = MirType::semantic(types.primitive(Primitive::Int));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let mut f = function(number);
    f.return_ty = void;
    f.blocks = vec![
        block(0, vec![], MirTerminatorKind::Goto(MirBlockId(1))),
        block(
            1,
            vec![yield_stmt(number)],
            MirTerminatorKind::Branch {
                condition: MirOperand::Constant(MirConstant::Bool(true)),
                then_block: MirBlockId(1),
                else_block: MirBlockId(2),
            },
        ),
        block(2, vec![], MirTerminatorKind::Return(None)),
    ];
    let p = plan(&f, &types, 0).unwrap();
    assert_eq!(
        (p.points[0].block, p.points[0].statement),
        (MirBlockId(1), 0)
    );
    let MirStatementKind::RuntimeCall { call, .. } = &mut f.blocks[1].statements[0].kind else {
        unreachable!()
    };
    call.return_ty = void;
    assert!(plan(&f, &types, 0).is_err());
    let MirStatementKind::RuntimeCall { call, destination } = &mut f.blocks[1].statements[0].kind
    else {
        unreachable!()
    };
    call.return_ty = number;
    destination
        .as_mut()
        .unwrap()
        .projections
        .push(MirProjection::SharedCell);
    assert!(plan(&f, &types, 0).is_err());
}

#[test]
fn continuation_failable_edges_reach_both_yields() {
    let types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Int));
    let mut f = function(ty);
    f.error_ty = Some(ty);
    f.blocks = vec![
        block(
            0,
            vec![],
            MirTerminatorKind::TryCall {
                destination: Some(MirPlace::temp(MirTempId(1))),
                callee: MirCallee::Function(MirFunctionId(1)),
                args: vec![],
                ok_block: MirBlockId(1),
                error_place: MirPlace::local(MirLocalId(3)),
                error_block: MirBlockId(2),
            },
        ),
        block(1, vec![yield_stmt(ty)], MirTerminatorKind::Return(None)),
        block(
            2,
            vec![yield_stmt(ty)],
            MirTerminatorKind::ReturnError(MirOperand::Place(MirPlace::local(MirLocalId(3)))),
        ),
    ];
    let p = plan(&f, &types, 0).unwrap();
    assert_eq!(
        p.points
            .iter()
            .map(|point| point.block.0)
            .collect::<Vec<_>>(),
        vec![1, 2]
    );
}

#[test]
fn continuation_declines_shared_cell_reads() {
    let types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Int));
    let mut f = function(ty);
    let mut place = MirPlace::local(MirLocalId(3));
    place.projections.push(MirProjection::SharedCell);
    f.blocks = vec![block(
        0,
        vec![yield_stmt(ty)],
        MirTerminatorKind::Return(Some(MirOperand::Place(place))),
    )];
    assert!(plan(&f, &types, 0).is_err());
}

#[test]
fn continuation_declines_dynamic_scopes_and_unit_error() {
    let types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Int));
    let void = MirType::semantic(types.primitive(Primitive::Void));
    let mut f = function(ty);
    f.return_ty = void;
    f.blocks = vec![block(
        0,
        vec![yield_stmt(ty)],
        MirTerminatorKind::Goto(MirBlockId(0)),
    )];
    assert!(plan(&f, &types, 0).is_ok());
    f.error_ty = Some(void);
    assert!(plan(&f, &types, 0).is_err());
    f.error_ty = None;
    for intrinsic in [
        MirIntrinsic::DeviceBlock(MirDeviceBlockOp::Enter {
            omnia: false,
            handler: MirBlockId(0),
        }),
        MirIntrinsic::EligibilityScope(MirEligibilityScopeOp::Enter),
    ] {
        f.blocks[0].statements.insert(
            0,
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic,
                        args: vec![],
                        return_ty: void,
                    },
                },
                span: Span::default(),
            },
        );
        assert!(plan(&f, &types, 0).is_err());
        f.blocks[0].statements.remove(0);
    }
    assert!(plan(&f, &types, 0).is_ok());
    f.blocks.push(block(
        1,
        vec![MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: None,
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::DeviceBlock(MirDeviceBlockOp::Enter {
                        omnia: true,
                        handler: MirBlockId(1),
                    }),
                    args: vec![],
                    return_ty: void,
                },
            },
            span: Span::default(),
        }],
        MirTerminatorKind::Return(None),
    ));
    assert!(plan(&f, &types, 0).is_err());
}

#[test]
fn continuation_declines_detached_conversion_recovery_yield() {
    let types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Int));
    let mut f = function(ty);
    let conversion = MirConversion {
        store: None,
        flavor: MirConversionFlavor::Runtime,
        source_ty: ty,
        target_ty: ty,
        params: vec![],
        recovery: Some(MirOperand::Temp(MirTempId(1))),
        recovery_block: None,
        struct_defaults: vec![],
    };
    let convert = MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: Some(MirPlace::temp(MirTempId(1))),
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::Convert(conversion),
                args: vec![MirOperand::Constant(MirConstant::Int(0))],
                return_ty: ty,
            },
        },
        span: Span::default(),
    };
    f.blocks = vec![
        block(
            0,
            vec![convert, yield_stmt(ty)],
            MirTerminatorKind::Return(None),
        ),
        block(1, vec![yield_stmt(ty)], MirTerminatorKind::Return(None)),
    ];
    assert_eq!(
        plan(&f, &types, 0).unwrap_err().shape,
        "continuation deferred conversion recovery"
    );
    let MirStatementKind::RuntimeCall { call, .. } = &mut f.blocks[0].statements[0].kind else {
        unreachable!()
    };
    let MirIntrinsic::Convert(conversion) = &mut call.intrinsic else {
        unreachable!()
    };
    conversion.recovery = None;
    conversion.recovery_block = Some(MirBlockId(1));
    assert_eq!(
        plan(&f, &types, 0).unwrap_err().shape,
        "continuation deferred conversion recovery"
    );
    let MirStatementKind::RuntimeCall { call, .. } = &mut f.blocks[0].statements[0].kind else {
        unreachable!()
    };
    let MirIntrinsic::Convert(conversion) = &mut call.intrinsic else {
        unreachable!()
    };
    conversion.recovery_block = None;
    assert_eq!(plan(&f, &types, 0).unwrap().points.len(), 1);
}

#[test]
fn continuation_declines_mismatched_presented_entry() {
    let types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Int));
    let mut f = function(ty);
    f.blocks = vec![
        block(1, vec![yield_stmt(ty)], MirTerminatorKind::Return(None)),
        block(0, vec![yield_stmt(ty)], MirTerminatorKind::Return(None)),
    ];
    assert_eq!(
        plan(&f, &types, 0).unwrap_err().shape,
        "continuation entry block ordering"
    );
}

#[test]
fn continuation_child_aliases_do_not_escape() {
    let types = TypeTable::new();
    let ty = MirType::semantic(types.primitive(Primitive::Int));
    let mut f = function(ty);
    let runtime = |destination, intrinsic, args| MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination,
            call: MirRuntimeCall {
                intrinsic,
                args,
                return_ty: ty,
            },
        },
        span: Span::default(),
    };
    let copy = |to, from, id| MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(to)),
            value: MirValue {
                id: MirValueId(id),
                ty,
                kind: MirValueKind::Operand(MirOperand::Temp(MirTempId(from))),
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let temp = |id| Some(MirPlace::temp(MirTempId(id)));
    let local = |id| MirOperand::Place(MirPlace::local(MirLocalId(id)));
    f.blocks = vec![block(
        0,
        vec![
            runtime(temp(2), MirIntrinsic::ChannelOpen, vec![]),
            runtime(
                None,
                MirIntrinsic::ChannelSetOpener,
                vec![
                    MirOperand::Temp(MirTempId(2)),
                    MirOperand::Constant(MirConstant::Int(1)),
                ],
            ),
            copy(4, 2, 1),
            runtime(
                temp(3),
                MirIntrinsic::Channel(MirSermoOp::ReceiveView),
                vec![local(4)],
            ),
            copy(5, 3, 2),
            yield_stmt(ty),
            runtime(
                None,
                MirIntrinsic::Channel(MirSermoOp::ReleaseStorage),
                vec![local(5)],
            ),
        ],
        MirTerminatorKind::Return(None),
    )];
    let ownership = super::continuation_plan::children::analyze(&f).unwrap();
    assert_eq!(ownership.opens, vec![Slot::Temp(MirTempId(2))]);
    assert!(ownership.aliases.contains(&Slot::Local(MirLocalId(5))));
    f.blocks[0].terminator.kind = MirTerminatorKind::Return(Some(local(5)));
    assert!(super::continuation_plan::children::analyze(&f).is_err());
    f.blocks[0].terminator.kind = MirTerminatorKind::Return(None);
    f.blocks[0].statements.swap(1, 5);
    assert!(super::continuation_plan::children::analyze(&f).is_err());
}

#[test]
fn continuation_non_scalar_local_must_be_dead_at_yield() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let ty = MirType::semantic(integer);
    let list = MirType::semantic(types.array(integer));
    let mut f = function(ty);
    f.locals.push(MirLocal {
        id: MirLocalId(4),
        name: None,
        ty: list,
        mutable: true,
        span: Span::default(),
    });
    let read = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::temp(MirTempId(1)),
            value: MirValue {
                id: MirValueId(20),
                ty,
                kind: MirValueKind::Operand(MirOperand::Place(MirPlace::local(MirLocalId(4)))),
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let write = MirStatement {
        kind: MirStatementKind::Assign {
            place: MirPlace::local(MirLocalId(4)),
            value: MirValue {
                id: MirValueId(21),
                ty: list,
                kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Nil)),
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    f.blocks = vec![block(
        0,
        vec![yield_stmt(ty), write, read.clone()],
        MirTerminatorKind::Return(None),
    )];
    assert!(plan(&f, &types, 0).is_ok());
    f.blocks[0].statements.insert(1, read);
    assert_eq!(
        plan(&f, &types, 0).unwrap_err().shape,
        "continuation unsupported slot representation"
    );
}

#[test]
fn continuation_storage_release_does_not_keep_a_slot_live() {
    let mut types = TypeTable::new();
    let integer = types.primitive(Primitive::Int);
    let ty = MirType::semantic(integer);
    let list = MirType::semantic(types.array(integer));
    let mut f = function(ty);
    f.locals.push(MirLocal {
        id: MirLocalId(4),
        name: None,
        ty: list,
        mutable: false,
        span: Span::default(),
    });
    f.blocks = vec![block(
        0,
        vec![
            yield_stmt(ty),
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Channel(MirSermoOp::ReleaseStorage),
                        args: vec![MirOperand::Place(MirPlace::local(MirLocalId(4)))],
                        return_ty: ty,
                    },
                },
                span: Span::default(),
            },
        ],
        MirTerminatorKind::Return(None),
    )];
    // The channel admission proof rejects an unrelated marker; exercise the
    // liveness helper directly, independently of channel ownership.
    let blocks = f.blocks.iter().map(|b| (b.id.0, b)).collect();
    let point = super::continuation_plan::ResumePoint {
        pc: 1,
        block: MirBlockId(0),
        statement: 0,
    };
    assert!(!super::continuation_plan::slot_live_after_yield(
        &blocks,
        &point,
        Slot::Local(MirLocalId(4))
    ));
}
