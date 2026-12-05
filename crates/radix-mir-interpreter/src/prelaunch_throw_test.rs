//! A dispatched kernel's host prelaunch alternate exit keeps its thrown payload: a Sermo `ad`
//! handler reports it as the conversation's error terminal, and a cursor stream traps with the
//! thrown text instead of an internal prelaunch rejection.

use super::kernel_dispatch::KernelDispatcher;
use super::*;
use crate::host::BufferHost;
use crate::sermo::SermoTerminal;
use radix_hir::DefId;
use radix_lexer::Interner;
use radix_mir::{
    MirBlock, MirConstant, MirCursorStream, MirFunction, MirFunctionId, MirOperand, MirTerminator,
    MirTerminatorKind, MirType,
};
use radix_types::{Primitive, TypeTable};
use std::cell::RefCell;
use std::rc::Rc;

struct PrelaunchDispatcher {
    kernel: MirFunctionId,
    prelaunch: MirFunctionId,
}

impl KernelDispatcher for PrelaunchDispatcher {
    fn dispatch(
        &mut self,
        _function: MirFunctionId,
        _args: &mut [Value],
        _span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        panic!("a prelaunch rejection must not dispatch");
    }

    fn prelaunch_check(&self, function: MirFunctionId) -> Option<MirFunctionId> {
        (function == self.kernel).then_some(self.prelaunch)
    }
}

fn function(
    id: u32,
    source: Option<DefId>,
    blocks: Vec<MirBlock>,
    return_ty: MirType,
    error_ty: Option<MirType>,
    shader_stage: Option<radix_mir::MirKernelShaderStage>,
    span: Span,
) -> MirFunction {
    MirFunction {
        id: MirFunctionId(id),
        source,
        name: None,
        params: Vec::new(),
        locals: Vec::new(),
        temps: Vec::new(),
        blocks,
        return_ty,
        error_ty,
        is_async: false,
        is_generator: false,
        shader_stage,
        span,
    }
}

/// `f0` is a Sermo `ad` handler lowered from `@ kernel`; `f1` is its host prelaunch function whose
/// top-of-kernel `require ... throw` became an alternate return; `f2` is a kernel cursor stream;
/// `f3` is the caller frame. Neither dispatched body has a block, so reaching `dispatch` panics.
fn prelaunch_program(types: &mut TypeTable, interner: &mut Interner) -> MirProgram {
    let text = MirType::semantic(types.primitive(Primitive::String));
    let vacuum = MirType::semantic(types.primitive(Primitive::Void));
    let span = Span::default();
    let done = |id: u32| MirBlock {
        id: MirBlockId(id),
        statements: Vec::new(),
        terminator: MirTerminator {
            kind: MirTerminatorKind::Return(None),
            span,
        },
        span,
    };
    let throw = MirBlock {
        id: MirBlockId(0),
        statements: Vec::new(),
        terminator: MirTerminator {
            kind: MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::String(
                interner.intern("prelaunch-denied"),
            ))),
            span,
        },
        span,
    };
    let kernel = radix_mir::MirKernelShaderStage::Compute;
    let mut program = MirProgram::new();
    program.functions.push(function(
        0,
        Some(DefId(70)),
        Vec::new(),
        vacuum,
        Some(text),
        Some(kernel),
        span,
    ));
    program.functions.push(function(
        1,
        None,
        vec![throw],
        vacuum,
        Some(text),
        None,
        span,
    ));
    program.functions.push(function(
        2,
        Some(DefId(80)),
        Vec::new(),
        vacuum,
        Some(text),
        Some(kernel),
        span,
    ));
    program
        .functions
        .push(function(3, None, vec![done(0)], vacuum, None, None, span));
    program
}

#[test]
fn sermo_kernel_handler_prelaunch_throw_is_the_error_terminal() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let program = prelaunch_program(&mut types, &mut interner);
    let mut context = MirValidationContext::new(&types);
    context
        .ad_routes
        .insert("prelaunch:serve".to_owned(), DefId(70));
    let mut host = BufferHost::default();
    let dispatcher = Rc::new(RefCell::new(PrelaunchDispatcher {
        kernel: MirFunctionId(0),
        prelaunch: MirFunctionId(1),
    }));
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.kernel_policy = RunnerKernelPolicy::Dispatch;
    runner.kernel_dispatcher = Some(dispatcher as kernel_dispatch::ResidencyHook);
    runner.push_frame(MirFunctionId(3), MirBlockId(0));

    let opened = runner
        .sermo_open("prelaunch:serve".to_owned(), Span::default())
        .expect("a prelaunch throw is an alternate exit, not a runner failure");
    let Value::Conversation(sermo) = opened else {
        panic!("sermo_open did not return a conversation");
    };
    assert_eq!(
        runner.sermo_finish(&sermo, Span::default()).unwrap(),
        SermoTerminal::Error(Value::Str("prelaunch-denied".into()))
    );
    // Finishing twice must preserve the same caller-visible terminal.
    assert_eq!(
        runner.sermo_finish(&sermo, Span::default()).unwrap(),
        SermoTerminal::Error(Value::Str("prelaunch-denied".into()))
    );
}

#[test]
fn sermo_kernel_prelaunch_preserves_nontext_error() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let mut program = prelaunch_program(&mut types, &mut interner);
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    program.functions[0].error_ty = Some(integer);
    program.functions[1].error_ty = Some(integer);
    program.functions[1].blocks[0].terminator.kind =
        MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::Int(42)));
    let mut context = MirValidationContext::new(&types);
    context
        .ad_routes
        .insert("prelaunch:serve".to_owned(), DefId(70));
    let mut host = BufferHost::default();
    let dispatcher = Rc::new(RefCell::new(PrelaunchDispatcher {
        kernel: MirFunctionId(0),
        prelaunch: MirFunctionId(1),
    }));
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.kernel_policy = RunnerKernelPolicy::Dispatch;
    runner.kernel_dispatcher = Some(dispatcher as kernel_dispatch::ResidencyHook);
    runner.push_frame(MirFunctionId(3), MirBlockId(0));
    let Value::Conversation(sermo) = runner
        .sermo_open("prelaunch:serve".to_owned(), Span::default())
        .unwrap()
    else {
        panic!("sermo_open did not return a conversation");
    };
    assert_eq!(
        runner.sermo_finish(&sermo, Span::default()).unwrap(),
        SermoTerminal::Error(Value::Int(42))
    );
}

#[test]
fn sermo_kernel_prelaunch_throw_fails_materialization_with_payload() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let program = prelaunch_program(&mut types, &mut interner);
    let mut context = MirValidationContext::new(&types);
    context
        .ad_routes
        .insert("prelaunch:serve".to_owned(), DefId(70));
    let mut host = BufferHost::default();
    let dispatcher = Rc::new(RefCell::new(PrelaunchDispatcher {
        kernel: MirFunctionId(0),
        prelaunch: MirFunctionId(1),
    }));
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.kernel_policy = RunnerKernelPolicy::Dispatch;
    runner.kernel_dispatcher = Some(dispatcher as kernel_dispatch::ResidencyHook);
    runner.push_frame(MirFunctionId(3), MirBlockId(0));

    let Value::Conversation(sermo) = runner
        .sermo_open("prelaunch:serve".to_owned(), Span::default())
        .unwrap()
    else {
        panic!("sermo_open did not return a conversation");
    };
    let error = runner.sermo_items(&sermo, Span::default()).unwrap_err();
    assert_eq!(error.code, "runner_conversion");
    assert_eq!(error.issue, "runner_channel_reply_conversion_failed");
    let payload = error.message;
    assert_eq!(payload, "prelaunch-denied");
}

#[test]
fn cursor_kernel_prelaunch_throw_is_the_trap_text() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let program = prelaunch_program(&mut types, &mut interner);
    let context = MirValidationContext::new(&types);
    let mut host = BufferHost::default();
    let dispatcher = Rc::new(RefCell::new(PrelaunchDispatcher {
        kernel: MirFunctionId(2),
        prelaunch: MirFunctionId(1),
    }));
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.kernel_policy = RunnerKernelPolicy::Dispatch;
    runner.kernel_dispatcher = Some(dispatcher as kernel_dispatch::ResidencyHook);
    runner.push_frame(MirFunctionId(3), MirBlockId(0));

    let error = runner
        .eval_cursor_stream(
            &MirCursorStream {
                callee: DefId(80),
                stepped: false,
            },
            &[],
            Span::default(),
        )
        .expect_err("the cursor stream has no try channel, so the throw traps");
    assert_eq!(error.code, "runner_trap");
    assert_eq!(error.issue, "runner_kernel_prelaunch_rejected");
    assert_eq!(error.exit_status(), 70);
    let text = error.message;
    assert_eq!(text, "prelaunch-denied");
}

#[test]
fn cursor_kernel_nontext_prelaunch_throw_uses_generic_trap() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let mut program = prelaunch_program(&mut types, &mut interner);
    let integer = MirType::semantic(types.primitive(Primitive::Int));
    program.functions[1].error_ty = Some(integer);
    program.functions[2].error_ty = Some(integer);
    program.functions[1].blocks[0].terminator.kind =
        MirTerminatorKind::ReturnError(MirOperand::Constant(MirConstant::Int(42)));
    let context = MirValidationContext::new(&types);
    let mut host = BufferHost::default();
    let dispatcher = Rc::new(RefCell::new(PrelaunchDispatcher {
        kernel: MirFunctionId(2),
        prelaunch: MirFunctionId(1),
    }));
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    runner.kernel_policy = RunnerKernelPolicy::Dispatch;
    runner.kernel_dispatcher = Some(dispatcher as kernel_dispatch::ResidencyHook);
    runner.push_frame(MirFunctionId(3), MirBlockId(0));

    let error = runner
        .eval_cursor_stream(
            &MirCursorStream {
                callee: DefId(80),
                stepped: false,
            },
            &[],
            Span::default(),
        )
        .expect_err("non-text prelaunch throw traps");
    assert_eq!(error.code, "runner_trap");
    assert_eq!(error.issue, "runner_kernel_prelaunch_rejected");
    assert_eq!(error.exit_status(), 70);
    let text = error.message;
    assert_eq!(text, "kernel prelaunch rejected call");
}
