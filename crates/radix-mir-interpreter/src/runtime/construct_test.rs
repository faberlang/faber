//! An asserted unwrap of none prints the contract trap line and exits 70.

use super::super::{Runner, Value};
use crate::host::BufferHost;
use radix_lexer::{Interner, Span};
use radix_mir::{
    MirConstant, MirDiagnosticKind, MirFunction, MirFunctionId, MirOperand, MirOptionOp,
    MirOptionUnwrapMode, MirProgram, MirType, MirValidationContext,
};
use radix_types::{Primitive, TypeTable};
use std::panic::{AssertUnwindSafe, catch_unwind};

fn empty_program(types: &TypeTable) -> MirProgram {
    let mut program = MirProgram::new();
    program.functions.push(MirFunction {
        id: MirFunctionId(0),
        source: None,
        name: None,
        params: vec![],
        locals: vec![],
        temps: vec![],
        blocks: vec![],
        return_ty: MirType::semantic(types.primitive(Primitive::Void)),
        error_ty: None,
        is_async: false,
        is_generator: false,
        shader_stage: None,
        span: Span::default(),
    });
    program
}

fn asserted_unwrap_of_nihil() -> MirOptionOp {
    MirOptionOp::Unwrap {
        value: MirOperand::Constant(MirConstant::Nil),
        mode: MirOptionUnwrapMode::Assert,
    }
}

#[test]
fn an_asserted_unwrap_of_none_writes_the_contract_line_and_exits_70() {
    let types = TypeTable::new();
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let program = empty_program(&types);
    let mut host = BufferHost::default();
    let outcome = {
        let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
        let op = asserted_unwrap_of_nihil();
        catch_unwind(AssertUnwindSafe(|| {
            let _ = runner.eval_option_value(&op, Span::default());
        }))
    };
    let payload = outcome.expect_err("an asserted unwrap of none must end the run");
    let message = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied());
    assert_eq!(message, Some("runner exit: 70"));
    assert_eq!(host.stderr_lines, ["error: unwrap of none"]);
}

#[test]
fn an_assumed_unwrap_of_none_stays_an_internal_error() {
    let types = TypeTable::new();
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let program = empty_program(&types);
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    let op = MirOptionOp::Unwrap {
        value: MirOperand::Constant(MirConstant::Nil),
        mode: MirOptionUnwrapMode::Assume,
    };
    let error = runner
        .eval_option_value(&op, Span::default())
        .expect_err("an assumed unwrap of none is an internal error");
    assert_eq!(error.issue, "runner_unwrap_assume_on_nihil");
    assert!(host.stderr_lines.is_empty());
}

#[test]
fn a_present_payload_unwraps_without_a_diagnostic() {
    let types = TypeTable::new();
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let program = empty_program(&types);
    let mut host = BufferHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    let op = MirOptionOp::Unwrap {
        value: MirOperand::Constant(MirConstant::Int(7)),
        mode: MirOptionUnwrapMode::Assert,
    };
    let value = runner
        .eval_option_value(&op, Span::default())
        .expect("a present payload unwraps");
    assert!(matches!(value, Value::Int(7)));
    assert!(host.stderr_lines.is_empty());
}

#[test]
fn a_failed_diagnostic_write_propagates_instead_of_being_discarded() {
    let types = TypeTable::new();
    let context = MirValidationContext::new(&types);
    let interner = Interner::new();
    let program = empty_program(&types);
    let mut host = FailingScribeHost::default();
    let mut runner = Runner::new(&program, &context, &types, &interner, &mut host);
    let op = asserted_unwrap_of_nihil();
    let error = runner
        .eval_option_value(&op, Span::default())
        .expect_err("a failed diagnostic write must not be discarded");
    assert_eq!(error.issue, "runner_diagnostic_write_failed");
    assert!(
        host.exited.is_none(),
        "the run must not exit past a write failure"
    );
}

/// A host whose diagnostic write fails, so the unwrap path must propagate it.
#[derive(Default)]
struct FailingScribeHost {
    exited: Option<i32>,
}

impl crate::Host for FailingScribeHost {
    fn scribe(&mut self, _kind: MirDiagnosticKind, _text: &str) -> Result<(), crate::RunnerError> {
        Err(crate::RunnerError::internal(
            Span::default(),
            "diagnostic write failed",
        ))
    }

    fn read_line(&mut self) -> Result<Option<String>, crate::RunnerError> {
        Ok(None)
    }

    fn abort(&mut self, reason: &str) -> ! {
        panic!("runner abort: {reason}");
    }

    fn provider(
        &mut self,
        _provider: &radix_mir::MirProvider,
    ) -> Result<Value, crate::RunnerError> {
        Err(crate::RunnerError::unsupported(Span::default(), "provider"))
    }

    fn exit(&mut self, code: i32) -> ! {
        self.exited = Some(code);
        panic!("runner exit: {code}");
    }
}
