//! The process-wide program-execution gate (zero interpreter fallback, operator rule 2026-11-10).
//!
//! Closed, every program entry calls the refusal hook and fails with the `execution_closed` issue
//! before its first block runs; opened again, the same entry runs. This is its own test binary
//! because the gate is process-wide: closing it inside the library's test process would refuse
//! unrelated tests running beside it.

use std::sync::atomic::{AtomicUsize, Ordering};

use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirFunction, MirFunctionId, MirInterner, MirProgram, MirTerminator,
    MirTerminatorKind, MirType, MirValidationContext, ValidatedMir,
};
use radix_mir_interpreter::{
    BufferHost, RUNNER_ISSUE_EXECUTION_CLOSED, RunnerKernelPolicy, close_program_execution,
    open_program_execution, run_entry_with_process_exit,
};
use radix_types::{Primitive, TypeTable};

/// How many times the refusal hook ran.
static REFUSALS: AtomicUsize = AtomicUsize::new(0);

fn count_refusal() {
    REFUSALS.fetch_add(1, Ordering::SeqCst);
}

#[test]
fn a_closed_gate_refuses_a_program_entry_and_an_opened_gate_runs_it() {
    let types = TypeTable::new();
    let vacuum = MirType::semantic(types.primitive(Primitive::Vacuum));
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: Vec::new(),
            locals: Vec::new(),
            temps: Vec::new(),
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: Vec::new(),
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(None),
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty: vacuum,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        }],
    };
    let interner = Interner::new();
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(program, context).expect("vacuum entry fixture validates");

    close_program_execution(count_refusal);
    let mut host = BufferHost::default();
    let errors = run_entry_with_process_exit(&validated, &mut host, RunnerKernelPolicy::Refuse)
        .expect_err("a closed gate refuses the entry");
    assert_eq!(errors.len(), 1, "{errors:?}");
    assert_eq!(errors[0].issue, RUNNER_ISSUE_EXECUTION_CLOSED);
    assert_eq!(REFUSALS.load(Ordering::SeqCst), 1, "the hook ran once");

    open_program_execution();
    run_entry_with_process_exit(&validated, &mut host, RunnerKernelPolicy::Refuse)
        .expect("an opened gate runs the entry");
    assert_eq!(REFUSALS.load(Ordering::SeqCst), 1, "no refusal once opened");
}
