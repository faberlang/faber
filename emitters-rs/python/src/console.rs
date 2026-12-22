//! Direct Python lowering for the resolved Norma console namespace.
//!
//! Supported text stream operations lower onto Python's `sys.stdin`, `sys.stdout`,
//! and `sys.stderr` without linking the `norma:console` provider module or its
//! native `consolum:*` routes. Any member outside that surface fails closed with
//! `CodegenError::not_yet`.

use crate::PythonCodegen;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirExpression, HirExpressionKind, HirImport};
use radix_lexer::Symbol;

/// Console operations supported by the self-contained Python console bridge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsoleOperation {
    ReadLine,
    Print,
    WritePartial,
    WarnLine,
    Out,
    Err,
}

impl ConsoleOperation {
    /// Attribute name on the emitted `_faber_console_types.SimpleNamespace`.
    pub(crate) const fn attr_name(self) -> &'static str {
        match self {
            Self::ReadLine => "read_line",
            Self::Print => "write_line",
            Self::WritePartial => "write_partial",
            Self::WarnLine => "warn_line",
            Self::Out => "out",
            Self::Err => "err",
        }
    }
}

pub(crate) fn unsupported() -> CodegenError {
    CodegenError::not_yet(
        "python target does not support this use of the Norma console namespace",
        vec![DiagnosticArg::new(
            "issue",
            "python_console_operation_unsupported",
        )],
    )
}

pub(crate) fn is_namespace(codegen: &PythonCodegen<'_>, receiver: &HirExpression) -> bool {
    matches!(receiver.kind, HirExpressionKind::Path(id) if codegen.console_modules.contains(&id))
}

pub(crate) fn operation(
    codegen: &PythonCodegen<'_>,
    receiver: &HirExpression,
    member: Symbol,
) -> Option<ConsoleOperation> {
    let HirExpressionKind::Path(id) = receiver.kind else {
        return None;
    };
    codegen.console_operations.get(&(id, member)).copied()
}

pub(crate) fn is_replaced_import(codegen: &PythonCodegen<'_>, import: &HirImport) -> bool {
    let path = codegen.resolve_symbol(import.path);
    codegen.package_import_module(path).is_none()
        && !import.selective
        && import.target.is_none()
        && !import.items.is_empty()
        && import
            .items
            .iter()
            .all(|item| codegen.console_modules.contains(&item.def_id))
}

pub(crate) fn write_import(
    codegen: &PythonCodegen<'_>,
    import: &HirImport,
    writer: &mut CodeWriter,
) {
    if !codegen.console_helpers_emitted.replace(true) {
        writer.writeln("import sys as _faber_console_sys");
        writer.writeln("import types as _faber_console_types");
        writer.writeln("def _faber_console_read_line():");
        writer.indent();
        writer.writeln("line = _faber_console_sys.stdin.readline()");
        writer.writeln(
            "return None if line == '' else (line[:-1].removesuffix('\\r') if line.endswith('\\n') else line)",
        );
        writer.dedent();
        writer.writeln("def _faber_console_write_out(msg):");
        writer.indent();
        writer.writeln("_faber_console_sys.stdout.write(msg)");
        writer.dedent();
        writer.writeln("def _faber_console_write_err(msg):");
        writer.indent();
        writer.writeln("_faber_console_sys.stderr.write(msg)");
        writer.dedent();
        writer.writeln("def _faber_console_write_line(msg):");
        writer.indent();
        writer.writeln("_faber_console_sys.stdout.write(msg + \"\\n\")");
        writer.dedent();
        writer.writeln("def _faber_console_warn_line(msg):");
        writer.indent();
        writer.writeln("_faber_console_sys.stderr.write(msg + \"\\n\")");
        writer.dedent();
        writer.writeln("def _faber_console_flush_out():");
        writer.indent();
        writer.writeln("_faber_console_sys.stdout.flush()");
        writer.dedent();
        writer.writeln("def _faber_console_flush_err():");
        writer.indent();
        writer.writeln("_faber_console_sys.stderr.flush()");
        writer.dedent();
    }
    for item in &import.items {
        let name = codegen.resolve_ident(item.alias.unwrap_or(item.name));
        writer.writeln(&format!(
            "{name} = _faber_console_types.SimpleNamespace(\
             out=_faber_console_types.SimpleNamespace(sink=_faber_console_write_out, flush=_faber_console_flush_out), \
             err=_faber_console_types.SimpleNamespace(sink=_faber_console_write_err, flush=_faber_console_flush_err), \
             read_line=_faber_console_read_line, \
             write_line=_faber_console_write_line, \
             write_partial=_faber_console_write_out, \
             warn_line=_faber_console_warn_line)"
        ));
    }
}
