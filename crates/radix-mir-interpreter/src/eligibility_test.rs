use super::*;
use crate::host::BufferHost;
use crate::kernel_dispatch::KernelDispatcher;
use radix_lexer::Interner;
use radix_mir::{MirEligibilityScopeOp, MirIntrinsic, MirRuntimeCall, MirStatement, MirTerminator};
use radix_types::{Primitive, TypeTable};

#[derive(Default)]
struct GuardedDispatcher {
    probes: Vec<(MirFunctionId, Vec<Value>)>,
    calls: Vec<MirFunctionId>,
}

impl KernelDispatcher for GuardedDispatcher {
    fn claims_dispatch_for_call(&mut self, function: MirFunctionId, args: &[Value]) -> bool {
        self.probes.push((function, args.to_vec()));
        function == MirFunctionId(3) && args == [Value::Int(7)]
    }

    fn dispatch(
        &mut self,
        function: MirFunctionId,
        _args: &mut [Value],
        _span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        self.calls.push(function);
        Ok(Some(Value::Int(99)))
    }
}

fn marker(op: MirEligibilityScopeOp, ty: MirType) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::RuntimeCall {
            destination: None,
            call: MirRuntimeCall {
                intrinsic: MirIntrinsic::EligibilityScope(op),
                args: vec![],
                return_ty: ty,
            },
        },
        span: Span::default(),
    }
}

fn call(function: u32, args: Vec<MirOperand>) -> MirStatement {
    MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Function(MirFunctionId(function)),
            args,
        },
        span: Span::default(),
    }
}

fn seven() -> Vec<MirOperand> {
    vec![MirOperand::Constant(MirConstant::Int(7))]
}

fn function(id: u32, statements: Vec<MirStatement>, ty: MirType) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![MirBlock {
            id: MirBlockId(0),
            statements,
            terminator: MirTerminator {
                kind: MirTerminatorKind::Return(None),
                span: Span::default(),
            },
            span: Span::default(),
        }],
        return_ty: ty,
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    }
}

fn run(program: &MirProgram, types: &TypeTable) -> Rc<RefCell<GuardedDispatcher>> {
    let context = MirValidationContext::new(types);
    run_with_context(program, types, &context)
}

fn run_with_context(
    program: &MirProgram,
    types: &TypeTable,
    context: &MirValidationContext<'_>,
) -> Rc<RefCell<GuardedDispatcher>> {
    let interner = Interner::new();
    let mut host = BufferHost::default();
    let recorder = Rc::new(RefCell::new(GuardedDispatcher::default()));
    let mut runner = Runner::new(program, context, types, &interner, &mut host);
    runner.kernel_policy = RunnerKernelPolicy::Dispatch;
    runner.kernel_dispatcher = Some(recorder.clone());
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner.run_until_depth(0);
    assert!(runner.errors.is_empty(), "{:?}", runner.errors);
    recorder
}

fn program(types: &TypeTable, entry: Vec<MirStatement>) -> MirProgram {
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let mut candidate = function(3, vec![], unit);
    candidate.params.push(radix_mir::MirParam {
        local: MirLocalId(0),
        name: None,
        ty: int,
        mode: MirParamMode::Owned,
        span: Span::default(),
    });
    candidate.locals.push(radix_mir::MirLocal {
        id: MirLocalId(0),
        name: None,
        ty: int,
        mutable: false,
        span: Span::default(),
    });
    let mut program = MirProgram::new();
    program.functions = vec![function(0, entry, unit), candidate];
    program
}

#[test]
fn markers_work_without_catch_or_failable_kernel_and_restore_nested_scopes() {
    let types = TypeTable::new();
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let program = program(
        &types,
        vec![
            call(3, seven()),
            marker(MirEligibilityScopeOp::Enter, unit),
            call(3, seven()),
            marker(MirEligibilityScopeOp::Enter, unit),
            call(3, seven()),
            marker(MirEligibilityScopeOp::Exit, unit),
            call(3, seven()),
            marker(MirEligibilityScopeOp::Exit, unit),
            call(3, seven()),
        ],
    );
    let recorder = run(&program, &types);
    assert_eq!(recorder.borrow().calls, vec![MirFunctionId(3); 3]);
    assert_eq!(recorder.borrow().probes.len(), 3);
}

#[test]
fn synchronous_callee_inherits_active_permission_and_return_restores_caller() {
    let types = TypeTable::new();
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let mut program = program(
        &types,
        vec![
            marker(MirEligibilityScopeOp::Enter, unit),
            call(2, vec![]),
            marker(MirEligibilityScopeOp::Exit, unit),
            call(2, vec![]),
            call(4, vec![]),
            call(3, seven()),
        ],
    );
    program
        .functions
        .push(function(2, vec![call(3, seven())], unit));
    // A return discards the frame's local scope even without an Exit marker.
    program.functions.push(function(
        4,
        vec![marker(MirEligibilityScopeOp::Enter, unit), call(3, seven())],
        unit,
    ));
    let recorder = run(&program, &types);
    assert_eq!(recorder.borrow().calls, vec![MirFunctionId(3); 2]);
}

#[test]
fn guard_receives_evaluated_values_and_decline_runs_host_body() {
    let types = TypeTable::new();
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let mut program = program(
        &types,
        vec![
            marker(MirEligibilityScopeOp::Enter, unit),
            call(3, vec![MirOperand::Constant(MirConstant::Int(8))]),
        ],
    );
    // A declined candidate executes its host body, which calls the accepted candidate.
    program.functions[1].blocks[0].statements = vec![call(5, vec![])];
    program.functions.push(function(5, vec![], unit));
    let recorder = run(&program, &types);
    assert!(recorder.borrow().calls.is_empty());
    assert_eq!(
        recorder.borrow().probes,
        vec![
            (MirFunctionId(3), vec![Value::Int(8)]),
            (MirFunctionId(5), vec![])
        ]
    );
}

#[test]
fn asynchronous_callee_does_not_inherit_permission() {
    let types = TypeTable::new();
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let mut program = program(
        &types,
        vec![
            marker(MirEligibilityScopeOp::Enter, unit),
            call(2, vec![]),
            call(3, seven()),
        ],
    );
    let mut asynchronous = function(2, vec![call(3, seven())], unit);
    asynchronous.is_async = true;
    program.functions.push(asynchronous);
    let recorder = run(&program, &types);
    assert_eq!(recorder.borrow().calls, vec![MirFunctionId(3)]);
    assert_eq!(recorder.borrow().probes.len(), 1);
}

#[test]
fn closure_created_inside_scope_captures_no_permission_but_inherits_at_invocation() {
    use radix_mir::{MirClosureEnvironment, MirClosureEnvironmentId, MirClosureValue};
    let types = TypeTable::new();
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let environment_id = MirClosureEnvironmentId(0);
    let closure_local = MirPlace::local(MirLocalId(0));
    let invoke = MirStatement {
        kind: MirStatementKind::Call {
            destination: None,
            callee: MirCallee::Value(MirOperand::Place(closure_local.clone())),
            args: vec![],
        },
        span: Span::default(),
    };
    let creation = MirStatement {
        kind: MirStatementKind::Assign {
            place: closure_local,
            value: MirValue {
                id: MirValueId(0),
                kind: MirValueKind::Closure(MirClosureValue {
                    function: MirFunctionId(2),
                    environment_id,
                    environment: MirOperand::Constant(MirConstant::Int(0)),
                }),
                ty: int,
                span: Span::default(),
            },
        },
        span: Span::default(),
    };
    let mut program = program(
        &types,
        vec![
            marker(MirEligibilityScopeOp::Enter, unit),
            creation,
            invoke.clone(),
            marker(MirEligibilityScopeOp::Exit, unit),
            invoke,
        ],
    );
    let environment_local = radix_mir::MirLocal {
        id: MirLocalId(0),
        name: None,
        ty: int,
        mutable: false,
        span: Span::default(),
    };
    program.functions[0].locals.push(environment_local.clone());
    let mut closure = function(2, vec![call(3, seven())], unit);
    closure.locals.push(environment_local);
    program.functions.push(closure);
    let mut context = MirValidationContext::new(&types);
    context.closure_environments.insert(
        environment_id,
        MirClosureEnvironment {
            id: environment_id,
            function: MirFunctionId(2),
            value_ty: int,
            environment_local: MirLocalId(0),
            captures: vec![],
        },
    );
    let recorder = run_with_context(&program, &types, &context);
    assert_eq!(recorder.borrow().calls, vec![MirFunctionId(3)]);
}

#[test]
fn error_return_discards_callee_scope_before_caller_handler() {
    let types = TypeTable::new();
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let mut program = program(&types, vec![]);
    let mut failing = function(
        2,
        vec![marker(MirEligibilityScopeOp::Enter, unit), call(3, seven())],
        unit,
    );
    failing.error_ty = Some(int);
    failing.blocks[0].terminator.kind =
        MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::Int(1)));
    program.functions.push(failing);
    let entry = &mut program.functions[0];
    entry.locals.push(radix_mir::MirLocal {
        id: MirLocalId(0),
        name: None,
        ty: int,
        mutable: true,
        span: Span::default(),
    });
    entry.blocks[0].terminator.kind = MirTerminatorKind::TryCall {
        destination: None,
        callee: MirCallee::Function(MirFunctionId(2)),
        args: vec![],
        ok_block: MirBlockId(1),
        error_place: MirPlace::local(MirLocalId(0)),
        error_block: MirBlockId(1),
    };
    let mut handler = function(5, vec![call(3, seven())], unit).blocks.remove(0);
    handler.id = MirBlockId(1);
    entry.blocks.push(handler);
    let recorder = run(&program, &types);
    assert_eq!(recorder.borrow().calls, vec![MirFunctionId(3)]);
}

#[test]
fn generator_retains_only_its_authored_scope_across_yield() {
    let types = TypeTable::new();
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let int = MirType::semantic(types.primitive(Primitive::Int));
    let mut program = program(&types, vec![]);
    let mut generator = function(
        2,
        vec![
            call(3, seven()),
            marker(MirEligibilityScopeOp::Enter, unit),
            call(3, seven()),
            MirStatement {
                kind: MirStatementKind::RuntimeCall {
                    destination: None,
                    call: MirRuntimeCall {
                        intrinsic: MirIntrinsic::Suspend,
                        args: seven(),
                        return_ty: int,
                    },
                },
                span: Span::default(),
            },
            call(3, seven()),
            marker(MirEligibilityScopeOp::Exit, unit),
            call(3, seven()),
        ],
        unit,
    );
    generator.is_generator = true;
    program.functions.push(generator);
    let interner = Interner::new();
    let context = MirValidationContext::new(&types);
    let mut host = BufferHost::default();
    let recorder = Rc::new(RefCell::new(GuardedDispatcher::default()));
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.kernel_policy = RunnerKernelPolicy::Dispatch;
    runner.kernel_dispatcher = Some(recorder.clone());
    runner.designated_counts.insert(MirFunctionId(2), 0);
    runner.push_frame(MirFunctionId(0), MirBlockId(0));
    runner
        .execute_eligibility_scope(MirEligibilityScopeOp::Enter, Span::default())
        .expect("creator scope");
    let mut frame = runner.new_frame(MirFunctionId(2), MirBlockId(0));
    frame.is_generator = true;
    let cursor = crate::cursor::GeneratorCursor::new(Box::new(frame));
    assert!(matches!(
        runner
            .generator_resume(&cursor, Span::default())
            .expect("yield"),
        crate::cursor::GeneratorStep::Yield(Value::Int(7))
    ));
    assert_eq!(recorder.borrow().calls.len(), 1);
    assert!(
        runner.eligibility_active(),
        "suspension restores creator scope"
    );
    runner
        .execute_eligibility_scope(MirEligibilityScopeOp::Exit, Span::default())
        .expect("creator exit");
    assert!(matches!(
        runner
            .generator_resume(&cursor, Span::default())
            .expect("return"),
        crate::cursor::GeneratorStep::Return
    ));
    assert_eq!(recorder.borrow().calls.len(), 2);
    assert_eq!(runner.designated_counts[&MirFunctionId(2)], 1);
    assert!(
        !runner.eligibility_active(),
        "generator scope does not leak into resumer"
    );
}

#[test]
fn designated_counts_track_local_and_dispatched_entries_with_or_without_trace() {
    let types = TypeTable::new();
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let mut program = program(
        &types,
        vec![
            call(2, vec![]),
            call(2, vec![]),
            call(4, vec![]),
            marker(MirEligibilityScopeOp::Enter, unit),
            call(3, seven()),
            call(3, seven()),
            marker(MirEligibilityScopeOp::Exit, unit),
        ],
    );
    program.functions.push(function(2, vec![], unit));
    program.functions.push(function(4, vec![], unit));
    program.functions.push(function(5, vec![], unit));
    let interner = Interner::new();
    let mut context = MirValidationContext::new(&types);
    context.interner = radix_mir::MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(program, context).expect("valid program");
    for trace in [false, true] {
        let hook: kernel_dispatch::ResidencyHook =
            Rc::new(RefCell::new(GuardedDispatcher::default()));
        let mut host = BufferHost::default();
        let outcome = run_function_with_designated_counts(
            &validated,
            MirFunctionId(0),
            &mut host,
            &hook,
            trace,
            &[],
            &[
                MirFunctionId(0),
                MirFunctionId(2),
                MirFunctionId(3),
                MirFunctionId(5),
                MirFunctionId(2),
            ],
        )
        .expect("setup");
        assert!(outcome.result.is_ok(), "{:?}", outcome.result);
        assert_eq!(
            outcome.designated_counts.into_iter().collect::<Vec<_>>(),
            vec![
                (MirFunctionId(0), 1),
                (MirFunctionId(2), 2),
                (MirFunctionId(3), 2),
                (MirFunctionId(5), 0)
            ]
        );
        let mut host = BufferHost::default();
        let outcome = run_function_with_designated_counts(
            &validated,
            MirFunctionId(0),
            &mut host,
            &hook,
            trace,
            &[],
            &[],
        )
        .expect("setup");
        assert!(outcome.result.is_ok());
        assert!(outcome.designated_counts.is_empty());
    }
}

#[test]
fn designated_counts_survive_recorded_dispatch_failure() {
    struct Failing;
    impl KernelDispatcher for Failing {
        fn claims_dispatch_for_call(&mut self, id: MirFunctionId, _: &[Value]) -> bool {
            id == MirFunctionId(3)
        }
        fn dispatch(
            &mut self,
            _: MirFunctionId,
            _: &mut [Value],
            _: Span,
        ) -> Result<Option<Value>, RunnerError> {
            Err(RunnerError::internal(Span::default(), "dispatch failed"))
        }
    }
    let types = TypeTable::new();
    let unit = MirType::semantic(types.primitive(Primitive::Void));
    let mut program = program(
        &types,
        vec![
            call(2, vec![]),
            marker(MirEligibilityScopeOp::Enter, unit),
            call(3, seven()),
        ],
    );
    program.functions.push(function(2, vec![], unit));
    let interner = Interner::new();
    let mut context = MirValidationContext::new(&types);
    context.interner = radix_mir::MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(program, context).expect("valid program");
    let hook: kernel_dispatch::ResidencyHook = Rc::new(RefCell::new(Failing));
    let mut host = BufferHost::default();
    let outcome = run_function_with_designated_counts(
        &validated,
        MirFunctionId(0),
        &mut host,
        &hook,
        false,
        &[],
        &[MirFunctionId(2), MirFunctionId(3)],
    )
    .expect("setup");
    assert!(outcome.result.is_err());
    assert_eq!(outcome.designated_counts[&MirFunctionId(2)], 1);
    assert_eq!(outcome.designated_counts[&MirFunctionId(3)], 1);
}
