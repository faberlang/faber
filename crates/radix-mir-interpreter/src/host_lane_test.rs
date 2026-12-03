mod tests {
    use crate::host_lane::for_each_host_lane;

    #[test]
    fn host_lane_signed_bounds_and_order() {
        for (extent, expected) in [
            (i64::MIN, vec![]),
            (-1, vec![]),
            (0, vec![]),
            (1, vec![0]),
            (4, vec![0, 1, 2, 3]),
        ] {
            let mut visited = Vec::new();
            for_each_host_lane(extent, |lane| {
                visited.push(lane);
                Ok::<_, ()>(())
            })
            .unwrap();
            assert_eq!(visited, expected, "extent {extent}");
        }
    }

    #[test]
    fn host_lane_stops_at_body_failure() {
        let mut visited = Vec::new();
        let result = for_each_host_lane(i64::MAX, |lane| {
            visited.push(lane);
            if lane == 2 {
                Err("body failed")
            } else {
                Ok(())
            }
        });
        assert_eq!(result, Err("body failed"));
        assert_eq!(visited, [0, 1, 2]);
    }
}

mod call_tests {
    use crate::{CallOutcome, Runner, Value, host::BufferHost};
    use radix_lexer::{Interner, Span};
    use radix_mir::{
        MirBlock, MirBlockId, MirCallee, MirConstant, MirFunction, MirFunctionId, MirLocal,
        MirLocalId, MirOperand, MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram,
        MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
        MirValidationContext, MirValue, MirValueId, MirValueKind,
    };
    use radix_types::{Primitive, TypeTable};

    #[test]
    fn host_lane_prepared_call_uses_values_and_preserves_mutable_alias() {
        let types = TypeTable::new();
        let int = MirType::semantic(types.primitive(Primitive::Int));
        let span = Span::default();
        let place = MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![],
        };
        let local = MirLocal {
            id: MirLocalId(0),
            name: None,
            ty: int,
            mutable: true,
            span,
        };
        let function = |id, params, statements, result| MirFunction {
            id: MirFunctionId(id),
            source: None,
            name: None,
            params,
            locals: vec![local.clone()],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements,
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(result)),
                    span,
                },
                span,
            }],
            return_ty: int,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span,
        };
        let param = |mode| MirParam {
            local: MirLocalId(0),
            name: None,
            ty: int,
            mode,
            span,
        };
        let assign = MirStatement {
            kind: MirStatementKind::Assign {
                place: place.clone(),
                value: MirValue {
                    id: MirValueId(0),
                    ty: int,
                    span,
                    kind: MirValueKind::Operand(MirOperand::Constant(MirConstant::Int(7))),
                },
            },
            span,
        };
        let program = MirProgram {
            functions: vec![
                function(0, vec![], vec![], MirOperand::Constant(MirConstant::Int(0))),
                function(
                    1,
                    vec![param(MirParamMode::Owned)],
                    vec![],
                    MirOperand::Place(place.clone()),
                ),
                function(
                    2,
                    vec![param(MirParamMode::MutRef)],
                    vec![assign],
                    MirOperand::Place(place.clone()),
                ),
            ],
        };
        let context = MirValidationContext::new(&types);
        let interner = Interner::new();
        let mut host = BufferHost::default();
        let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
        runner.push_frame(MirFunctionId(0), MirBlockId(0));
        runner.write_place(&place, Value::Int(3), span).unwrap();
        let args = [MirOperand::Place(place.clone())];
        let ordinary = runner
            .invoke_call(&MirCallee::Function(MirFunctionId(1)), &args, span)
            .unwrap();
        assert!(matches!(ordinary, CallOutcome::Ok(Value::Int(3))));
        let outcome = runner
            .invoke_call_with_values(
                &MirCallee::Function(MirFunctionId(1)),
                &args,
                Some(vec![Value::Int(11)]),
                span,
            )
            .unwrap();
        assert!(matches!(outcome, CallOutcome::Ok(Value::Int(11))));
        let outcome = runner
            .invoke_call_with_values(
                &MirCallee::Function(MirFunctionId(2)),
                &args,
                Some(vec![Value::Int(3)]),
                span,
            )
            .unwrap();
        assert!(matches!(outcome, CallOutcome::Ok(Value::Int(7))));
        assert_eq!(runner.read_place(&place, span).unwrap(), Value::Int(7));
        let error = runner.invoke_call_with_values(
            &MirCallee::Function(MirFunctionId(1)),
            &args,
            Some(vec![]),
            span,
        );
        assert!(error.is_err());
    }
}

/// End-to-end `eval_runtime_call` dispatch of `MirIntrinsic::HostLaneLaunch`:
/// lane counts and order, once-only operand reads, shared `MutRef` aliasing,
/// alternate-exit stops, and the projected-capture refusal.
mod launch_tests {
    use crate::{Runner, RunnerError, Value, host::BufferHost};
    use radix_lexer::{Interner, Span};
    use radix_mir::{
        MirBinOp, MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId,
        MirHostLaneCaptureMode, MirHostLaneLaunch, MirIntrinsic, MirLocal, MirLocalId, MirOperand,
        MirParam, MirParamMode, MirPlace, MirPlaceBase, MirProgram, MirProjection, MirRuntimeCall,
        MirStatement, MirStatementKind, MirTerminator, MirTerminatorKind, MirType,
        MirValidationContext, MirValue, MirValueId, MirValueKind,
    };
    use radix_types::{Primitive, TypeTable};

    fn ty(types: &TypeTable, primitive: Primitive) -> MirType {
        MirType::semantic(types.primitive(primitive))
    }

    fn place(id: u32) -> MirPlace {
        MirPlace {
            base: MirPlaceBase::Local(MirLocalId(id)),
            projections: Vec::new(),
        }
    }

    fn local(id: u32, ty: MirType) -> MirLocal {
        MirLocal {
            id: MirLocalId(id),
            name: None,
            ty,
            mutable: true,
            span: Span::default(),
        }
    }

    fn param(id: u32, ty: MirType, mode: MirParamMode) -> MirParam {
        MirParam {
            local: MirLocalId(id),
            name: None,
            ty,
            mode,
            span: Span::default(),
        }
    }

    fn bin(kind_id: u32, op: MirBinOp, lhs: MirOperand, rhs: MirOperand, ty: MirType) -> MirValue {
        MirValue {
            id: MirValueId(kind_id),
            ty,
            span: Span::default(),
            kind: MirValueKind::Binary { op, lhs, rhs },
        }
    }

    fn assign(to: MirPlace, value: MirValue) -> MirStatement {
        MirStatement {
            kind: MirStatementKind::Assign { place: to, value },
            span: Span::default(),
        }
    }

    fn block(id: u32, statements: Vec<MirStatement>, terminator: MirTerminatorKind) -> MirBlock {
        MirBlock {
            id: MirBlockId(id),
            statements,
            terminator: MirTerminator {
                kind: terminator,
                span: Span::default(),
            },
            span: Span::default(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn function(
        id: u32,
        params: Vec<MirParam>,
        locals: Vec<MirLocal>,
        blocks: Vec<MirBlock>,
        return_ty: MirType,
        error_ty: Option<MirType>,
    ) -> MirFunction {
        MirFunction {
            id: MirFunctionId(id),
            source: None,
            name: None,
            params,
            locals,
            temps: Vec::new(),
            blocks,
            return_ty,
            error_ty,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        }
    }

    /// Drive `eval_runtime_call` with one launch: extent operand, then captures
    /// in `(mode, operand)` order. Returns the statement result.
    fn launch(
        runner: &mut Runner<'_, BufferHost>,
        body: MirFunctionId,
        extent: MirOperand,
        captures: &[(MirHostLaneCaptureMode, MirOperand)],
        vacuum: MirType,
    ) -> Result<Value, RunnerError> {
        let call = MirRuntimeCall {
            intrinsic: MirIntrinsic::HostLaneLaunch(MirHostLaneLaunch {
                body,
                captures: captures.iter().map(|(mode, _)| *mode).collect(),
                min_parallel_lanes: 1,
            }),
            args: std::iter::once(extent)
                .chain(captures.iter().map(|(_, operand)| operand.clone()))
                .collect(),
            return_ty: vacuum,
        };
        runner.eval_runtime_call(&call, Span::default())
    }

    /// Build a runner over a caller-plus-body program and run `f` against it
    /// with the entry frame pushed; owned dependencies live in this frame.
    fn with_runner<T>(
        types: &TypeTable,
        caller: MirFunction,
        body: MirFunction,
        f: impl FnOnce(&mut Runner<'_, BufferHost>) -> T,
    ) -> T {
        let context = MirValidationContext::new(types);
        let interner = Interner::new();
        let mut host = BufferHost::default();
        let program = MirProgram {
            functions: vec![caller, body],
        };
        let mut runner = Runner::new(&program, &context, types, &interner, &mut host);
        runner.push_frame(MirFunctionId(0), MirBlockId(0));
        f(&mut runner)
    }

    /// Accumulator body `out = out * 10 + lane` through an unprojected `MutRef`
    /// capture; digits observe every lane in launch order.
    fn accumulate_body(vacuum: MirType, int: MirType) -> MirFunction {
        function(
            1,
            vec![
                param(0, int.clone(), MirParamMode::Owned),
                param(1, int.clone(), MirParamMode::MutRef),
            ],
            Vec::new(),
            vec![block(
                0,
                vec![
                    assign(
                        place(1),
                        bin(
                            0,
                            MirBinOp::Mul,
                            MirOperand::Place(place(1)),
                            MirOperand::Constant(MirConstant::Int(10)),
                            int.clone(),
                        ),
                    ),
                    assign(
                        place(1),
                        bin(
                            1,
                            MirBinOp::Add,
                            MirOperand::Place(place(1)),
                            MirOperand::Place(place(0)),
                            int,
                        ),
                    ),
                ],
                MirTerminatorKind::Return(None),
            )],
            vacuum,
            None,
        )
    }

    fn caller_local(types: &TypeTable) -> (MirFunction, MirType, MirType) {
        let int = ty(types, Primitive::Int);
        let vacuum = ty(types, Primitive::Void);
        let caller = function(
            0,
            Vec::new(),
            vec![local(0, int.clone())],
            vec![block(0, Vec::new(), MirTerminatorKind::Return(None))],
            vacuum.clone(),
            None,
        );
        (caller, int, vacuum)
    }

    #[test]
    fn host_lane_dispatch_runs_negative_zero_one_and_many_lanes_in_order() {
        let types = TypeTable::new();
        let (caller, int, vacuum) = caller_local(&types);
        let body = accumulate_body(vacuum.clone(), int);
        let capture = [(MirHostLaneCaptureMode::MutRef, MirOperand::Place(place(0)))];
        with_runner(&types, caller, body, |runner| {
            // (extent, initial capture value, expected digits after the launch).
            for (extent, initial, expected) in [(-5, 7, 7), (0, 7, 7), (1, 7, 70), (4, 7, 7_012_3)]
            {
                runner
                    .write_place(&place(0), Value::Int(initial), Span::default())
                    .unwrap();
                let result = launch(
                    runner,
                    MirFunctionId(1),
                    MirOperand::Constant(MirConstant::Int(extent)),
                    &capture,
                    vacuum.clone(),
                )
                .expect("launch with valid captures must succeed");
                assert_eq!(result, Value::Unit, "extent {extent}");
                assert_eq!(
                    runner.read_place(&place(0), Span::default()).unwrap(),
                    Value::Int(expected),
                    "lanes of extent {extent} must run once in ascending order"
                );
            }
        });
    }

    #[test]
    fn host_lane_extent_place_mutated_by_the_body_still_launches_original_count() {
        let types = TypeTable::new();
        let (caller, int, vacuum) = caller_local(&types);
        let body = accumulate_body(vacuum.clone(), int);
        with_runner(&types, caller, body, |runner| {
            // The extent operand and the MutRef capture target the same local:
            // the body rewrites it every lane, but the count must stay the
            // original 4.
            runner
                .write_place(&place(0), Value::Int(4), Span::default())
                .unwrap();
            launch(
                runner,
                MirFunctionId(1),
                MirOperand::Place(place(0)),
                &[(MirHostLaneCaptureMode::MutRef, MirOperand::Place(place(0)))],
                vacuum,
            )
            .expect("launch must succeed");
            assert_eq!(
                runner.read_place(&place(0), Span::default()).unwrap(),
                Value::Int(40_123),
                "exactly lanes 0..4 must run despite the body mutating the extent local"
            );
        });
    }

    #[test]
    fn host_lane_owned_capture_snapshot_ignores_mutref_writes_in_the_same_launch() {
        let types = TypeTable::new();
        let int = ty(&types, Primitive::Int);
        let vacuum = ty(&types, Primitive::Void);
        // Body `(lane, owned, target)`: target = owned + target, so a stable
        // owned snapshot yields 5 -> 10 -> 15 -> 20, while an owned capture that
        // aliased the target would compound to 40.
        let body = function(
            1,
            vec![
                param(0, int.clone(), MirParamMode::Owned),
                param(1, int.clone(), MirParamMode::Owned),
                param(2, int.clone(), MirParamMode::MutRef),
            ],
            Vec::new(),
            vec![block(
                0,
                vec![assign(
                    place(2),
                    bin(
                        0,
                        MirBinOp::Add,
                        MirOperand::Place(place(1)),
                        MirOperand::Place(place(2)),
                        int.clone(),
                    ),
                )],
                MirTerminatorKind::Return(None),
            )],
            vacuum.clone(),
            None,
        );
        let (caller, _int, _vacuum) = caller_local(&types);
        with_runner(&types, caller, body, |runner| {
            runner
                .write_place(&place(0), Value::Int(5), Span::default())
                .unwrap();
            launch(
                runner,
                MirFunctionId(1),
                MirOperand::Constant(MirConstant::Int(3)),
                &[
                    (MirHostLaneCaptureMode::Owned, MirOperand::Place(place(0))),
                    (MirHostLaneCaptureMode::MutRef, MirOperand::Place(place(0))),
                ],
                vacuum,
            )
            .expect("launch must succeed");
            assert_eq!(
                runner.read_place(&place(0), Span::default()).unwrap(),
                Value::Int(20),
                "each lane must add the pre-launch owned snapshot, not the live cell"
            );
        });
    }

    #[test]
    fn host_lane_mutref_writes_are_visible_across_lanes_and_after() {
        let types = TypeTable::new();
        let int = ty(&types, Primitive::Int);
        let vacuum = ty(&types, Primitive::Void);
        // Body `target = target * 2 + 1`: only lanes that read earlier lanes'
        // writes produce 1, 3, 7; a fresh copy per lane would end at 1.
        let body = function(
            1,
            vec![
                param(0, int.clone(), MirParamMode::Owned),
                param(1, int.clone(), MirParamMode::MutRef),
            ],
            vec![local(3, int.clone())],
            vec![block(
                0,
                vec![
                    assign(
                        place(3),
                        bin(
                            1,
                            MirBinOp::Mul,
                            MirOperand::Place(place(1)),
                            MirOperand::Constant(MirConstant::Int(2)),
                            int.clone(),
                        ),
                    ),
                    assign(
                        place(1),
                        bin(
                            0,
                            MirBinOp::Add,
                            MirOperand::Place(place(3)),
                            MirOperand::Constant(MirConstant::Int(1)),
                            int,
                        ),
                    ),
                ],
                MirTerminatorKind::Return(None),
            )],
            vacuum.clone(),
            None,
        );
        let (caller, _int, _vacuum) = caller_local(&types);
        with_runner(&types, caller, body, |runner| {
            runner
                .write_place(&place(0), Value::Int(0), Span::default())
                .unwrap();
            launch(
                runner,
                MirFunctionId(1),
                MirOperand::Constant(MirConstant::Int(3)),
                &[(MirHostLaneCaptureMode::MutRef, MirOperand::Place(place(0)))],
                vacuum,
            )
            .expect("launch must succeed");
            assert_eq!(
                runner.read_place(&place(0), Span::default()).unwrap(),
                Value::Int(7),
                "each lane must see the previous lane's MutRef write, and the caller after"
            );
        });
    }

    #[test]
    fn host_lane_body_alternate_exit_stops_later_lanes_with_one_error() {
        let types = TypeTable::new();
        let int = ty(&types, Primitive::Int);
        let text = ty(&types, Primitive::String);
        let vacuum = ty(&types, Primitive::Void);
        let boolean = ty(&types, Primitive::Bool);
        let mut interner = Interner::new();
        let fault = interner.intern("lane fault");
        // Body: target = target * 2 + 1, then if lane == 1 return error "lane fault".
        let body = function(
            1,
            vec![
                param(0, int.clone(), MirParamMode::Owned),
                param(1, int.clone(), MirParamMode::MutRef),
            ],
            vec![local(2, boolean.clone()), local(3, int.clone())],
            vec![
                block(
                    0,
                    vec![
                        assign(
                            place(3),
                            bin(
                                1,
                                MirBinOp::Mul,
                                MirOperand::Place(place(1)),
                                MirOperand::Constant(MirConstant::Int(2)),
                                int.clone(),
                            ),
                        ),
                        assign(
                            place(1),
                            bin(
                                0,
                                MirBinOp::Add,
                                MirOperand::Place(place(3)),
                                MirOperand::Constant(MirConstant::Int(1)),
                                int.clone(),
                            ),
                        ),
                        assign(
                            place(2),
                            bin(
                                2,
                                MirBinOp::Eq,
                                MirOperand::Place(place(0)),
                                MirOperand::Constant(MirConstant::Int(1)),
                                boolean,
                            ),
                        ),
                    ],
                    MirTerminatorKind::Branch {
                        condition: MirOperand::Place(place(2)),
                        then_block: MirBlockId(1),
                        else_block: MirBlockId(2),
                    },
                ),
                block(
                    1,
                    Vec::new(),
                    MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(
                        fault,
                    ))),
                ),
                block(2, Vec::new(), MirTerminatorKind::Return(None)),
            ],
            vacuum.clone(),
            Some(text),
        );
        let (caller, _int, _vacuum) = caller_local(&types);
        let context = MirValidationContext::new(&types);
        let mut host = BufferHost::default();
        let program = MirProgram {
            functions: vec![caller, body],
        };
        let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
        runner.push_frame(MirFunctionId(0), MirBlockId(0));
        runner
            .write_place(&place(0), Value::Int(0), Span::default())
            .unwrap();
        let error = launch(
            &mut runner,
            MirFunctionId(1),
            MirOperand::Constant(MirConstant::Int(3)),
            &[(MirHostLaneCaptureMode::MutRef, MirOperand::Place(place(0)))],
            vacuum,
        )
        .expect_err("a body alternate exit must stop the launch with one error");
        assert_eq!(error.code, "runner_internal");
        assert!(
            error
                .issue
                .starts_with("runner_host_lane_body_exited_through_alternate_error"),
            "unexpected issue identity: {}",
            error.issue
        );
        // Lane 0 ran (0 -> 1) and lane 1 stopped the launch after its own
        // accumulation (1 -> 3); lane 2 never ran (which would give 7).
        assert_eq!(
            runner.read_place(&place(0), Span::default()).unwrap(),
            Value::Int(3),
            "lanes after the alternate exit must not run"
        );
    }

    #[test]
    fn host_lane_projected_reference_capture_is_refused() {
        let types = TypeTable::new();
        let (caller, int, vacuum) = caller_local(&types);
        let body = accumulate_body(vacuum.clone(), int);
        let projected = MirPlace {
            base: MirPlaceBase::Local(MirLocalId(0)),
            projections: vec![MirProjection::SharedCell],
        };
        with_runner(&types, caller, body, |runner| {
            runner
                .write_place(&place(0), Value::Int(7), Span::default())
                .unwrap();
            let error = launch(
                runner,
                MirFunctionId(1),
                MirOperand::Constant(MirConstant::Int(4)),
                &[(MirHostLaneCaptureMode::MutRef, MirOperand::Place(projected))],
                vacuum,
            )
            .expect_err("a projected reference capture must be refused");
            assert_eq!(error.code, "runner_unsupported");
            assert_eq!(
                error.arg("feature").as_deref(),
                Some("projected host lane reference capture")
            );
            assert_eq!(
                runner.read_place(&place(0), Span::default()).unwrap(),
                Value::Int(7),
                "a refused launch must not run any lane"
            );
        });
    }
}
