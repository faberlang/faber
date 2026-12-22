//! Direct lowering for the resolved Norma console namespace. These operations
//! do not depend on the native `ad` route runtime.

use crate::SwiftCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirExpression, HirExpressionKind};
use radix_lexer::Symbol;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsoleOperation {
    ReadLine,
    Print,
    Out,
    Err,
}

pub(crate) fn unsupported() -> CodegenError {
    CodegenError::not_yet(
        "Swift cannot emit this use of the Norma console namespace",
        vec![DiagnosticArg::new(
            "issue",
            "swift_console_operation_unsupported",
        )],
    )
}

pub(crate) fn is_namespace(codegen: &SwiftCodegen<'_>, receiver: &HirExpression) -> bool {
    matches!(receiver.kind, HirExpressionKind::Path(id) if codegen.console_modules.contains(&id))
}

pub(crate) fn operation(
    codegen: &SwiftCodegen<'_>,
    receiver: &HirExpression,
    member: Symbol,
) -> Option<ConsoleOperation> {
    let HirExpressionKind::Path(id) = receiver.kind else {
        return None;
    };
    codegen.console_operations.get(&(id, member)).copied()
}

pub(crate) fn write_sink(
    codegen: &SwiftCodegen<'_>,
    sink: &HirExpression,
    item: &HirExpression,
    writer: &mut CodeWriter,
) -> Result<bool, CodegenError> {
    if let HirExpressionKind::Path(def_id) = &sink.kind
        && let Some(crate::SelectiveBinding::Console(op)) = codegen.selective_binding(*def_id)
    {
        let stream = match op {
            ConsoleOperation::Out => "writeOutChecked",
            ConsoleOperation::Err => "writeErrChecked",
            _ => return Err(unsupported()),
        };
        write_checked(codegen, item, stream, false, writer)?;
        return Ok(true);
    }
    let HirExpressionKind::Field(receiver, member) = &sink.kind else {
        return Ok(false);
    };
    if !is_namespace(codegen, receiver) {
        return Ok(false);
    }
    let stream = match operation(codegen, receiver, *member) {
        Some(ConsoleOperation::Out) => "writeOutChecked",
        Some(ConsoleOperation::Err) => "writeErrChecked",
        _ => return Err(unsupported()),
    };
    write_checked(codegen, item, stream, false, writer)?;
    Ok(true)
}

pub(crate) fn write_checked(
    codegen: &SwiftCodegen<'_>,
    item: &HirExpression,
    stream: &str,
    newline: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    codegen.uses_try_bang.set(true);
    codegen.uses_trap_helpers.set(true);
    codegen.uses_runtime_error.set(true);
    // Evaluate the item outside the sink's abort boundary: a failable
    // expression producing the item belongs to the caller's handler.
    writer.write("faberTryBang(");
    if newline {
        writer.write("(");
    }
    crate::expr::generate_expr_for_dest(
        codegen,
        item,
        Some(codegen.types.primitive(radix_types::Primitive::String)),
        writer,
    )?;
    if newline {
        writer.write(") + \"\\n\"");
    }
    writer.write(", FaberConsole.");
    writer.write(stream);
    writer.write(")");
    Ok(())
}
