//! Tests for `run_entry_with_process_exit`: a `numerus` entry's returned
//! value becomes the process exit status, while a vacuum entry returns
//! `Ok(())` without reaching `Host::exit`.

use super::{BufferHost, RunnerKernelPolicy, run_entry_with_process_exit};
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirInterner, MirOperand,
    MirProgram, MirTerminator, MirTerminatorKind, MirType, MirValidationContext, ValidatedMir,
};
use radix_types::{Primitive, TypeTable};
use std::panic::{AssertUnwindSafe, catch_unwind};

fn single_block_program(return_ty: MirType, terminator: MirTerminatorKind) -> MirProgram {
    MirProgram {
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
                    kind: terminator,
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            return_ty,
            error_ty: None,
            is_async: false,
            is_generator: false,
            shader_stage: None,
            span: Span::default(),
        }],
    }
}

#[test]
fn integer_entry_return_becomes_the_process_exit_status() {
    let types = TypeTable::new();
    let numerus = MirType::semantic(types.primitive(Primitive::Numerus));
    let program = single_block_program(
        numerus,
        MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(7)))),
    );
    let interner = Interner::new();
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    let validated =
        ValidatedMir::new(program, context).expect("numerus exit-entry fixture must validate");
    let mut host = BufferHost::default();

    let panic = catch_unwind(AssertUnwindSafe(|| {
        let _ = run_entry_with_process_exit(&validated, &mut host, RunnerKernelPolicy::Refuse);
    }))
    .expect_err("a numerus entry must reach Host::exit");
    let message = panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|text| (*text).to_owned()))
        .unwrap_or_default();
    assert_eq!(message, "runner exit: 7");
}

#[test]
fn out_of_range_entry_status_is_a_logic_trap_not_a_wrapped_exit() {
    let types = TypeTable::new();
    let numerus = MirType::semantic(types.primitive(Primitive::Numerus));
    let interner = Interner::new();

    for code in [-1, 256, i64::from(i32::MAX) + 1] {
        let program = single_block_program(
            numerus,
            MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(code)))),
        );
        let mut context = MirValidationContext::new(&types);
        context.interner = MirInterner::Borrowed(&interner);
        let validated =
            ValidatedMir::new(program, context).expect("integer exit fixture must validate");
        let mut host = BufferHost::default();
        let errors = run_entry_with_process_exit(&validated, &mut host, RunnerKernelPolicy::Refuse)
            .expect_err("out-of-range status must trap before Host::exit");
        assert_eq!(errors.len(), 1);
        assert_eq!(errors[0].exit_status(), 70);
        assert_eq!(
            errors[0].issue, "runner_main_exit_code_outside_0_255",
            "{code}: {:?}",
            errors[0]
        );
        assert!(host.last_abort.is_none());
    }
}

#[test]
fn posix_maximum_entry_status_reaches_host_without_clamping() {
    let types = TypeTable::new();
    let numerus = MirType::semantic(types.primitive(Primitive::Numerus));
    let program = single_block_program(
        numerus,
        MirTerminatorKind::Return(Some(MirOperand::Constant(MirConstant::Int(255)))),
    );
    let interner = Interner::new();
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    let validated = ValidatedMir::new(program, context).expect("entry fixture must validate");
    let mut host = BufferHost::default();

    let panic = catch_unwind(AssertUnwindSafe(|| {
        let _ = run_entry_with_process_exit(&validated, &mut host, RunnerKernelPolicy::Refuse);
    }))
    .expect_err("a valid nonzero status must reach Host::exit");
    let message = panic
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| panic.downcast_ref::<&str>().map(|text| (*text).to_owned()))
        .unwrap_or_default();
    assert_eq!(message, "runner exit: 255");
}

#[test]
fn vacuum_entry_returns_without_exiting() {
    let types = TypeTable::new();
    let vacuum = MirType::semantic(types.primitive(Primitive::Vacuum));
    let program = single_block_program(vacuum, MirTerminatorKind::Return(None));
    let interner = Interner::new();
    let mut context = MirValidationContext::new(&types);
    context.interner = MirInterner::Borrowed(&interner);
    let validated =
        ValidatedMir::new(program, context).expect("vacuum exit-entry fixture must validate");
    let mut host = BufferHost::default();

    run_entry_with_process_exit(&validated, &mut host, RunnerKernelPolicy::Refuse)
        .expect("a vacuum entry returns Ok without exiting");
}
