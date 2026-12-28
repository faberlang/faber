//! Python-owned CLI support emission.
//!
//! Emits hand-written argv parsers, help text, and exit support for the `@ cli`
//! slices selected by [`generate_cli_support`]. The single-command observable
//! contract mirrors the Rust backend (`crates/radix-hir-rust/src/cli.rs`): parse
//! errors print `error: <message>` to stderr and exit 2, `--help`/`-h` print
//! help to stdout and exit 0, `--version` prints the declared version and exits
//! 0, and `--` ends option parsing. Subcommand mode adds root dispatch and
//! command-specific help and parsers. Help wording and spacing are copied from
//! the Rust `generate_help` helpers so one program prints the same help on every
//! target.
//!
//! The parser is emitted by hand rather than through a target library
//! (argparse, click): the behaviour must be identical across targets, and the
//! Rust reference uses a hand-written scan too.
//!
//! Beyond this slice the emitter fails closed with a stable `issue` slug: a
//! mounted command, an `octeti`/`ignotum` value, a non-literal default, or an
//! `exitus` expression outside the literal/binding/args-field forms.

use radix_codegen_shared::cli_ir::{
    CliCommand, CliDefault, CliExit, CliMode, CliOperand, CliOption, CliProgram, CliType,
};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirBlock, HirStatementKind};

use crate::PythonCodegen;

const ISSUE_SUBCOMMAND: &str = "py_cli_subcommand_unsupported";
const ISSUE_OPERAND_TYPE: &str = "py_cli_operand_type_unsupported";
const ISSUE_OPERAND_DEFAULT: &str = "py_cli_operand_default_unsupported";
const ISSUE_EXIT: &str = "py_cli_exit_unsupported";
const ISSUE_MOUNTED: &str = "py_cli_mounted_command_unsupported";

/// A valid feature this crate has not implemented yet.
fn not_yet(issue: &'static str) -> CodegenError {
    CodegenError::not_yet(
        format!("Python CLI surface is not supported yet: {issue}"),
        vec![DiagnosticArg::new("issue", issue)],
    )
}

/// Emit the Python support code for a CLI program.
///
/// Subcommand mode emits the static scaffold plus one per-command argv parser:
/// the parse error helper, shared parse helpers, root/per-command help, and each
/// command's parser. The dispatcher is a later unit of the same split.
/// Single-command mode emits the full argv parser as before. The args classes
/// are emitted earlier, by [`generate_cli_args_classes`].
///
/// # Errors
///
/// Returns [`CodegenError`] carrying an `issue` arg for any surface beyond the
/// supported slice: mounted commands, non-scalar values (`octeti`/`ignotum`),
/// non-literal defaults, or an `exitus` expression outside the
/// literal/binding/args-field forms.
pub fn generate_cli_support(
    program: &CliProgram,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if program.mode == CliMode::Subcommand {
        return generate_subcommand_cli_support(program, writer);
    }
    if program.mode != CliMode::SingleCommand || !program.commands.is_empty() {
        return Err(not_yet(ISSUE_SUBCOMMAND));
    }
    let options = options_of(program);
    let operands = operands_of(program);
    validate_cli_bindings(&options, &operands)?;
    match &program.exit {
        None | Some(CliExit::Fixed(_) | CliExit::Binding(_) | CliExit::Field { .. }) => {}
        Some(CliExit::Unsupported) => return Err(not_yet(ISSUE_EXIT)),
    }

    emit_parse_error(writer);
    writer.newline();
    emit_parse_helpers(&options, &operands, writer);
    writer.newline();
    emit_help(program, &options, &operands, writer);
    writer.newline();
    emit_parser(program, &options, &operands, writer);
    Ok(())
}

/// Emit the CLI argument-record classes for a program.
///
/// This runs before the module items rather than with the rest of the support
/// block: Python evaluates a `def`'s parameter annotations when the `def`
/// statement executes, so a `@ command` entrypoint emitted as
/// `def greet(p_args: CliArgsGreet)` raises `NameError` if the class it
/// annotates is written after it. Validation lives here too, so an unsupported
/// surface fails before any class is emitted.
///
/// # Errors
///
/// Returns [`CodegenError`] carrying an `issue` arg for any surface beyond the
/// supported slice: a mounted command, a non-scalar value (`octeti`/`ignotum`),
/// or a non-literal default.
pub fn generate_cli_args_classes(
    program: &CliProgram,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if program.mode == CliMode::Subcommand {
        for command in &program.commands {
            if command.module_path.is_some() {
                return Err(not_yet(ISSUE_MOUNTED));
            }
            let (options, operands) = command_cli_bindings(program, command);
            validate_cli_bindings(&options, &operands)?;
        }

        for command in &program.commands {
            let (options, operands) = command_cli_bindings(program, command);
            emit_args_class(
                &command_args_class_name(command),
                &options,
                &operands,
                writer,
            );
            writer.newline();
        }
        return Ok(());
    }
    if program.mode != CliMode::SingleCommand || !program.commands.is_empty() {
        return Err(not_yet(ISSUE_SUBCOMMAND));
    }
    let options = options_of(program);
    let operands = operands_of(program);
    validate_cli_bindings(&options, &operands)?;
    emit_args_class("CliArgs", &options, &operands, writer);
    Ok(())
}

/// Options and operands share one supported scalar slice regardless of mode: a
/// non-scalar value or a non-literal default is beyond the emitter.
fn validate_cli_bindings(
    options: &[&CliOption],
    operands: &[&CliOperand],
) -> Result<(), CodegenError> {
    for option in options {
        if !supported_cli_type(&option.ty) {
            return Err(not_yet(ISSUE_OPERAND_TYPE));
        }
        if matches!(option.default.as_ref(), Some(CliDefault::Expr(_))) {
            return Err(not_yet(ISSUE_OPERAND_DEFAULT));
        }
    }
    for operand in operands {
        if !supported_cli_type(&operand.ty) {
            return Err(not_yet(ISSUE_OPERAND_TYPE));
        }
        if matches!(operand.default.as_ref(), Some(CliDefault::Expr(_))) {
            return Err(not_yet(ISSUE_OPERAND_DEFAULT));
        }
    }
    Ok(())
}

/// Global options first, then command-local options: single-command mode shares
/// one argument record, exactly as the Rust `generate_cli_support` does.
fn options_of(program: &CliProgram) -> Vec<&CliOption> {
    program
        .global_options
        .iter()
        .chain(program.options.iter())
        .collect()
}

fn operands_of(program: &CliProgram) -> Vec<&CliOperand> {
    program
        .global_operands
        .iter()
        .chain(program.operands.iter())
        .collect()
}

fn supported_cli_type(ty: &CliType) -> bool {
    matches!(
        ty,
        CliType::Text
            | CliType::Int
            | CliType::Float
            | CliType::Bool
            | CliType::TextList
            | CliType::IntList
    )
}

fn is_list(ty: &CliType) -> bool {
    matches!(ty, CliType::TextList | CliType::IntList)
}

/// Stable generated class name for a subcommand's argument record.
///
/// The name is derived from the command path rather than the target function so
/// aliases and mounted functions continue to share one parser contract.
pub(crate) fn command_args_class_name(command: &CliCommand) -> String {
    format!("CliArgs{}", command_path_pascal_suffix(command))
}

fn command_parser_name(command: &CliCommand) -> String {
    format!("parse_cli_args_{}", command_path_snake_suffix(command))
}

fn command_help_name(command: &CliCommand) -> String {
    format!("print_cli_help_{}", command_path_snake_suffix(command))
}

fn command_path_pascal_suffix(command: &CliCommand) -> String {
    let suffix = command
        .path
        .iter()
        .flat_map(|part| command_path_words(part))
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => format!("{}{}", first.to_ascii_uppercase(), chars.as_str()),
                None => String::new(),
            }
        })
        .collect::<String>();
    if suffix.is_empty() {
        "Command".to_owned()
    } else {
        suffix
    }
}

fn command_path_snake_suffix(command: &CliCommand) -> String {
    let suffix = command
        .path
        .iter()
        .flat_map(|part| command_path_words(part))
        .map(str::to_ascii_lowercase)
        .collect::<Vec<_>>()
        .join("_");
    if suffix.is_empty() {
        "command".to_owned()
    } else {
        suffix
    }
}

fn command_path_words(part: &str) -> impl Iterator<Item = &str> {
    part.split(|ch: char| !ch.is_ascii_alphanumeric())
        .filter(|part| !part.is_empty())
}

/// Global bindings first, then command-local bindings: each command parses the
/// full surface it can observe, exactly as the Rust subcommand emitter does.
fn command_cli_bindings<'a>(
    program: &'a CliProgram,
    command: &'a CliCommand,
) -> (Vec<&'a CliOption>, Vec<&'a CliOperand>) {
    (
        program
            .global_options
            .iter()
            .chain(command.options.iter())
            .collect(),
        program
            .global_operands
            .iter()
            .chain(command.operands.iter())
            .collect(),
    )
}

/// Emit the subcommand static scaffold: the parse error helper, the shared
/// parse helpers once over every command's surface, the root help, per-command
/// help, then one parser per command. The dispatcher is a later unit of the
/// split. The args classes themselves precede the module items, see
/// [`generate_cli_args_classes`].
fn generate_subcommand_cli_support(
    program: &CliProgram,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // The classes are emitted earlier by [`generate_cli_args_classes`], which
    // validates the same surface; re-checking here keeps this block fallible
    // and its own contract explicit.
    for command in &program.commands {
        if command.module_path.is_some() {
            return Err(not_yet(ISSUE_MOUNTED));
        }
        let (options, operands) = command_cli_bindings(program, command);
        validate_cli_bindings(&options, &operands)?;
    }
    emit_parse_error(writer);
    writer.newline();
    let mut union_options: Vec<&CliOption> = Vec::new();
    let mut union_operands: Vec<&CliOperand> = Vec::new();
    for command in &program.commands {
        let (options, operands) = command_cli_bindings(program, command);
        union_options.extend(options);
        union_operands.extend(operands);
    }
    emit_parse_helpers(&union_options, &union_operands, writer);
    writer.newline();
    generate_root_subcommand_help(program, writer);
    writer.newline();
    for command in &program.commands {
        let (options, operands) = command_cli_bindings(program, command);
        generate_command_help(program, command, &options, &operands, writer);
        writer.newline();
        generate_command_parser(command, &options, &operands, writer);
        writer.newline();
    }
    generate_dispatcher(program, writer);
    Ok(())
}

fn generate_root_subcommand_help(program: &CliProgram, writer: &mut CodeWriter) {
    writer.writeln("def print_cli_help() -> None:");
    writer.indented(|writer| {
        emit_print(
            writer,
            &format!("Usage: {} [OPTIONS] <COMMAND>", program.name),
        );
        if let Some(description) = &program.description {
            writer.writeln("print()");
            emit_print(writer, description);
        }
        write_option_help(writer, "Global Options:", program.global_options.iter());
        writer.writeln("print()");
        emit_print(writer, "Commands:");
        for command in &program.commands {
            let path = command.path.join(" ");
            let aliases = if command.aliases.is_empty() {
                String::new()
            } else {
                format!(" (alias: {})", command.aliases.join(", "))
            };
            emit_print(
                writer,
                &format!(
                    "  {:<24}{}{}",
                    path,
                    command.description.as_deref().unwrap_or(""),
                    aliases
                ),
            );
        }
        write_builtin_help_footer(writer, program.version.is_some());
    });
}

fn generate_command_help(
    program: &CliProgram,
    command: &CliCommand,
    options: &[&CliOption],
    operands: &[&CliOperand],
    writer: &mut CodeWriter,
) {
    writer.write("def ");
    writer.write(&command_help_name(command));
    writer.writeln("() -> None:");
    writer.indented(|writer| {
        emit_print(
            writer,
            &format!(
                "Usage: {} {}{}",
                program.name,
                command.path.join(" "),
                usage_suffix(options, operands)
            ),
        );
        if let Some(description) = &command.description {
            writer.writeln("print()");
            emit_print(writer, description);
        }
        write_option_help(writer, "Options:", options.iter().copied());
        write_operand_help(writer, operands);
        // A command's help never lists --version; the root program owns it.
        write_builtin_help_footer(writer, false);
    });
}

/// Emit the CLI entry block: bind the parsed record, run the entry body, then
/// apply the declared exit. The runtime-provided raw args local is replaced by
/// the parser result, so it is skipped in the statement loop but remains the
/// binding scope an `exitus` binding is resolved against.
pub(crate) fn write_cli_entry(
    codegen: &PythonCodegen<'_>,
    entry: &HirBlock,
    program: &CliProgram,
    entry_is_async: bool,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    // Subcommand mode has an empty root body: the dispatcher owns argv, so the
    // entry is only the `__main__` call. The root body carries no args binding
    // and no fixed exit (the dispatcher exits instead).
    if program.mode == CliMode::Subcommand {
        writer.writeln("if __name__ == \"__main__\":");
        writer.indent();
        writer.writeln("try:");
        writer.indent();
        writer.writeln("dispatch_cli_or_exit()");
        writer.dedent();
        crate::write_abort_clauses(codegen, writer);
        writer.dedent();
        return Ok(());
    }
    let args_def = entry.statements.iter().find_map(|stmt| match &stmt.kind {
        HirStatementKind::Local(local) if local.runtime_provided => Some(local.def_id),
        _ => None,
    });
    let args_ident = match args_def {
        Some(def_id) => Some(codegen.resolve_def(def_id)?.to_owned()),
        None => None,
    };
    // The `exitus` expression is carried as the entry tail; the fixed exit
    // above replaces it, so the tail is not emitted.
    let mut body = entry.clone();
    body.expr = None;
    if let Some(def_id) = args_def {
        body.statements.retain(
            |stmt| !matches!(&stmt.kind, HirStatementKind::Local(local) if local.def_id == def_id),
        );
    }

    if entry_is_async {
        writer.writeln("async def _faber_main():");
        writer.indent();
        write_cli_body(
            codegen,
            &body,
            entry,
            args_ident.as_deref(),
            program,
            writer,
        )?;
        writer.dedent();
        writer.newline();
        writer.writeln("if __name__ == \"__main__\":");
        writer.indent();
        writer.writeln("try:");
        writer.indent();
        writer.writeln("_faber_asyncio.run(_faber_main(), loop_factory=_faber_loop)");
        writer.dedent();
        crate::write_abort_clauses(codegen, writer);
        writer.dedent();
    } else {
        writer.writeln("def _faber_main():");
        writer.indent();
        write_cli_body(
            codegen,
            &body,
            entry,
            args_ident.as_deref(),
            program,
            writer,
        )?;
        writer.dedent();
        writer.newline();
        writer.writeln("if __name__ == \"__main__\":");
        writer.indent();
        writer.writeln("try:");
        writer.indent();
        writer.writeln("_faber_main()");
        writer.dedent();
        crate::write_abort_clauses(codegen, writer);
        writer.dedent();
    }
    Ok(())
}

fn write_cli_body(
    codegen: &PythonCodegen<'_>,
    body: &HirBlock,
    entry: &HirBlock,
    args_ident: Option<&str>,
    program: &CliProgram,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some(ident) = args_ident {
        writer.write(ident);
        writer.writeln(" = parse_cli_args_or_exit()");
    }
    crate::stmt::generate_block(codegen, body, writer)?;
    write_cli_exit(
        codegen,
        entry,
        args_ident,
        program,
        program.exit.as_ref(),
        writer,
    )
}

/// Emit the process exit for the CLI entry.
///
/// `Fixed` writes the literal, `Binding` resolves the matching entry local so
/// the name goes through the Python name catalog, and `Field` reads the member
/// off the resolved object (the parsed args record when the object names the
/// entry argument). The runtime-provided args local is stripped from the
/// emitted body but still lives in `entry`, which is the scope searched for a
/// binding. An `Unsupported` expression fails closed rather than dropping the
/// declared exit.
fn write_cli_exit(
    codegen: &PythonCodegen<'_>,
    entry: &HirBlock,
    args_ident: Option<&str>,
    program: &CliProgram,
    exit: Option<&CliExit>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let Some(exit) = exit else {
        return Ok(());
    };
    writer.write("sys.exit(");
    match exit {
        CliExit::Fixed(code) => writer.write(&code.to_string()),
        CliExit::Binding(binding) => {
            writer.write(&resolve_exit_binding(codegen, entry, binding)?);
        }
        CliExit::Field { object, field } => {
            writer.write(&resolve_exit_object(
                codegen, entry, args_ident, program, object,
            )?);
            writer.write(".");
            writer.write(field);
        }
        CliExit::Unsupported => return Err(not_yet(ISSUE_EXIT)),
    }
    writer.writeln(")");
    Ok(())
}

/// Resolve an `exitus` binding name to the Python local it names.
///
/// The full entry block is the scope: the runtime-provided args local is
/// stripped from the emitted body clone but still lives here. A name with no
/// matching local falls back to its sanitized source spelling so the emitted
/// statement still names something valid instead of panicking.
fn resolve_exit_binding(
    codegen: &PythonCodegen<'_>,
    entry: &HirBlock,
    binding: &str,
) -> Result<String, CodegenError> {
    let local_def = entry.statements.iter().find_map(|stmt| match &stmt.kind {
        HirStatementKind::Local(local) if codegen.resolve_symbol(local.name) == binding => {
            Some(local.def_id)
        }
        _ => None,
    });
    match local_def {
        Some(def_id) => Ok(codegen.resolve_def(def_id)?.to_owned()),
        None => Ok(crate::names::sanitize_python_identifier(binding)),
    }
}

/// Resolve the object of an `exitus` field expression.
///
/// The args record is the runtime-provided local whose source name is
/// `program.entry_args`; its Python name is the already-resolved `args_ident`
/// (the local is removed from the emitted body clone, so a statement scan
/// cannot find it). With no resolved args local the raw object spelling is the
/// best available name. Any other object is a plain entry binding.
fn resolve_exit_object(
    codegen: &PythonCodegen<'_>,
    entry: &HirBlock,
    args_ident: Option<&str>,
    program: &CliProgram,
    object: &str,
) -> Result<String, CodegenError> {
    if object == program.entry_args {
        return Ok(args_ident.map_or_else(
            || crate::names::sanitize_python_identifier(object),
            str::to_owned,
        ));
    }
    resolve_exit_binding(codegen, entry, object)
}

fn emit_args_class(
    name: &str,
    options: &[&CliOption],
    operands: &[&CliOperand],
    writer: &mut CodeWriter,
) {
    writer.write("class ");
    writer.write(name);
    writer.writeln(":");
    writer.indented(|writer| {
        if options.is_empty() && operands.is_empty() {
            writer.writeln("pass");
            return;
        }
        writer.write("def __init__(self");
        for option in options {
            writer.write(", ");
            writer.write(&option.binding);
            writer.write(": ");
            writer.write(&py_cli_type(&option.ty, false));
        }
        for operand in operands {
            writer.write(", ");
            writer.write(&operand.binding);
            writer.write(": ");
            writer.write(&py_cli_type(&operand.ty, operand.rest));
        }
        writer.writeln(") -> None:");
        writer.indented(|writer| {
            for option in options {
                writer.write("self.");
                writer.write(&option.binding);
                writer.write(" = ");
                writer.writeln(&option.binding);
            }
            for operand in operands {
                writer.write("self.");
                writer.write(&operand.binding);
                writer.write(" = ");
                writer.writeln(&operand.binding);
            }
        });
    });
}

/// Scalar base plus list/rest wrapping. `rest` and `lista<T>` both produce
/// lists; a rest `lista<T>` nests one level deeper.
fn py_cli_type(ty: &CliType, rest: bool) -> String {
    let base = match ty {
        CliType::Int | CliType::IntList => "int",
        CliType::Float => "float",
        CliType::Bool => "bool",
        _ => "str",
    };
    let value = if is_list(ty) {
        format!("list[{base}]")
    } else {
        base.to_owned()
    };
    if rest {
        format!("list[{value}]")
    } else {
        value
    }
}

fn emit_parse_error(writer: &mut CodeWriter) {
    writer.writeln("def cli_parse_error(message: str) -> None:");
    writer.indented(|writer| {
        writer.writeln("sys.stderr.write(\"error: \" + message + \"\\n\")");
        writer.writeln("sys.exit(2)");
    });
}

/// Emit only the parse helpers the program actually reaches, so an option that
/// never parses a number does not leave an unused generated function behind.
fn emit_parse_helpers(options: &[&CliOption], operands: &[&CliOperand], writer: &mut CodeWriter) {
    let mut needs_integer = false;
    let mut needs_float = false;
    let mut needs_boolean = false;
    for option in options {
        if option.flag {
            continue;
        }
        note_parse_need(
            &option.ty,
            &mut needs_integer,
            &mut needs_float,
            &mut needs_boolean,
        );
    }
    for operand in operands {
        note_parse_need(
            &operand.ty,
            &mut needs_integer,
            &mut needs_float,
            &mut needs_boolean,
        );
    }

    let mut emitted = false;
    if needs_integer {
        writer.writeln("def cli_parse_integer(raw: str, role: str, binding: str) -> int:");
        writer.indented(|writer| {
            writer.writeln("body = raw[1:] if raw[:1] in (\"+\", \"-\") else raw");
            writer.writeln("if not body.isascii() or not body.isdigit():");
            writer.indented(|writer| {
                writer.writeln("cli_parse_error(\"invalid signatus value '\" + raw + \"' for \" + role + \" '\" + binding + \"'\")");
            });
            writer.writeln("return int(raw)");
        });
        emitted = true;
    }
    if needs_float {
        if emitted {
            writer.newline();
        }
        writer.writeln("def cli_parse_float(raw: str, role: str, binding: str) -> float:");
        writer.indented(|writer| {
            writer.writeln("try:");
            writer.indented(|writer| writer.writeln("return float(raw)"));
            writer.writeln("except ValueError:");
            writer.indented(|writer| {
                writer.writeln("cli_parse_error(\"invalid fractus value '\" + raw + \"' for \" + role + \" '\" + binding + \"'\")");
            });
        });
        emitted = true;
    }
    if needs_boolean {
        if emitted {
            writer.newline();
        }
        writer.writeln("def cli_parse_boolean(raw: str) -> bool:");
        writer.indented(|writer| {
            writer.writeln("if raw == \"true\":");
            writer.indented(|writer| writer.writeln("return True"));
            writer.writeln("if raw == \"false\":");
            writer.indented(|writer| writer.writeln("return False"));
            writer.writeln("cli_parse_error(\"invalid boolean value '\" + raw + \"'\")");
        });
    }
}

fn note_parse_need(
    ty: &CliType,
    needs_integer: &mut bool,
    needs_float: &mut bool,
    needs_boolean: &mut bool,
) {
    match ty {
        CliType::Int | CliType::IntList => *needs_integer = true,
        CliType::Float => *needs_float = true,
        CliType::Bool => *needs_boolean = true,
        _ => {}
    }
}

fn emit_help(
    program: &CliProgram,
    options: &[&CliOption],
    operands: &[&CliOperand],
    writer: &mut CodeWriter,
) {
    writer.writeln("def print_cli_help() -> None:");
    writer.indented(|writer| {
        emit_print(
            writer,
            &format!("Usage: {}{}", program.name, usage_suffix(options, operands)),
        );
        if let Some(description) = &program.description {
            writer.writeln("print()");
            emit_print(writer, description);
        }
        write_option_help(writer, "Options:", options.iter().copied());
        write_operand_help(writer, operands);
        write_builtin_help_footer(writer, program.version.is_some());
    });
}

fn write_option_help<'a>(
    writer: &mut CodeWriter,
    heading: &str,
    options: impl IntoIterator<Item = &'a CliOption>,
) {
    let options: Vec<_> = options.into_iter().collect();
    if options.is_empty() {
        return;
    }
    writer.writeln("print()");
    emit_print(writer, heading);
    for option in options {
        emit_print(
            writer,
            &format!(
                "  {:<24}{}",
                option_label(option),
                option.description.as_deref().unwrap_or("")
            ),
        );
    }
}

fn write_operand_help(writer: &mut CodeWriter, operands: &[&CliOperand]) {
    if operands.is_empty() {
        return;
    }
    writer.writeln("print()");
    emit_print(writer, "Operands:");
    for operand in operands {
        emit_print(
            writer,
            &format!(
                "  {:<24}{}",
                operand_label(operand),
                operand.description.as_deref().unwrap_or("")
            ),
        );
    }
}

fn write_builtin_help_footer(writer: &mut CodeWriter, include_version: bool) {
    writer.writeln("print()");
    emit_print(writer, "  -h, --help              Print help");
    if include_version {
        emit_print(writer, "      --version           Print version");
    }
}

fn emit_parser(
    program: &CliProgram,
    options: &[&CliOption],
    operands: &[&CliOperand],
    writer: &mut CodeWriter,
) {
    writer.writeln("def parse_cli_args_or_exit() -> CliArgs:");
    writer.indented(|writer| {
        for option in options {
            writer.write(&storage_name(&option.binding));
            writer.write(" = ");
            write_default(
                option.default.as_ref(),
                option.flag,
                is_list(&option.ty),
                writer,
            );
            writer.newline();
        }
        writer.writeln("positional: list[str] = []");
        writer.writeln("raw = sys.argv[1:]");
        writer.writeln("i = 0");
        writer.writeln("while i < len(raw):");
        writer.indented(|writer| {
            writer.writeln("arg = raw[i]");
            writer.writeln("if arg == \"--\":");
            writer.indented(|writer| {
                writer.writeln("positional.extend(raw[i + 1:])");
                writer.writeln("break");
            });
            writer.writeln("if arg == \"--help\" or arg == \"-h\":");
            writer.indented(|writer| {
                writer.writeln("print_cli_help()");
                writer.writeln("sys.exit(0)");
            });
            if let Some(version) = &program.version {
                writer.writeln("if arg == \"--version\":");
                writer.indented(|writer| {
                    emit_print(writer, version);
                    writer.writeln("sys.exit(0)");
                });
            }
            writer.writeln("if arg.startswith(\"--\"):");
            writer.indented(|writer| generate_long_option_parser(options, writer));
            writer.writeln("elif arg.startswith(\"-\") and len(arg) > 1:");
            writer.indented(|writer| generate_short_option_parser(options, writer));
            writer.writeln("else:");
            writer.indented(|writer| {
                writer.writeln("positional.append(arg)");
                writer.writeln("i += 1");
                writer.writeln("continue");
            });
        });
        generate_operand_assignment(operands, writer);
        writer.write("return CliArgs(");
        let mut first = true;
        for option in options {
            if !first {
                writer.write(", ");
            }
            first = false;
            writer.write(&storage_name(&option.binding));
        }
        for operand in operands {
            if !first {
                writer.write(", ");
            }
            first = false;
            writer.write(&storage_name(&operand.binding));
        }
        writer.writeln(")");
    });
}

/// Emit one `parse_cli_args_<command>` function for a subcommand.
///
/// Ported from the Rust subcommand parser: global options arrive as trailing
/// parameters named after their storage slots, so the shared option setters
/// assign them exactly as they do for Rust. Command-local options are
/// initialized here; there is no `--version` arm (the root program owns it) and
/// arguments come from the `input` parameter rather than `sys.argv`.
fn generate_command_parser(
    command: &CliCommand,
    options: &[&CliOption],
    operands: &[&CliOperand],
    writer: &mut CodeWriter,
) {
    writer.write("def ");
    writer.write(&command_parser_name(command));
    writer.write("(input: list[str]");
    for option in options.iter().filter(|option| option.global) {
        writer.write(", ");
        writer.write(&storage_name(&option.binding));
        writer.write(": ");
        writer.write(&py_cli_type(&option.ty, false));
    }
    writer.write(") -> ");
    writer.write(&command_args_class_name(command));
    writer.writeln(":");
    writer.indented(|writer| {
        for option in options.iter().filter(|option| !option.global) {
            writer.write(&storage_name(&option.binding));
            writer.write(" = ");
            write_default(
                option.default.as_ref(),
                option.flag,
                is_list(&option.ty),
                writer,
            );
            writer.newline();
        }
        writer.writeln("positional: list[str] = []");
        writer.writeln("raw = input");
        writer.writeln("i = 0");
        writer.writeln("while i < len(raw):");
        writer.indented(|writer| {
            writer.writeln("arg = raw[i]");
            writer.writeln("if arg == \"--\":");
            writer.indented(|writer| {
                writer.writeln("positional.extend(raw[i + 1:])");
                writer.writeln("break");
            });
            writer.writeln("if arg == \"--help\" or arg == \"-h\":");
            writer.indented(|writer| {
                writer.write(&command_help_name(command));
                writer.writeln("()");
                writer.writeln("sys.exit(0)");
            });
            writer.writeln("if arg.startswith(\"--\"):");
            writer.indented(|writer| generate_long_option_parser(options, writer));
            writer.writeln("elif arg.startswith(\"-\") and len(arg) > 1:");
            writer.indented(|writer| generate_short_option_parser(options, writer));
            writer.writeln("else:");
            writer.indented(|writer| {
                writer.writeln("positional.append(arg)");
                writer.writeln("i += 1");
                writer.writeln("continue");
            });
        });
        generate_operand_assignment(operands, writer);
        writer.write("return ");
        writer.write(&command_args_class_name(command));
        writer.write("(");
        let mut first = true;
        for option in options {
            if !first {
                writer.write(", ");
            }
            first = false;
            writer.write(&storage_name(&option.binding));
        }
        for operand in operands {
            if !first {
                writer.write(", ");
            }
            first = false;
            writer.write(&storage_name(&operand.binding));
        }
        writer.writeln(")");
    });
}

/// Emit the root subcommand dispatcher.
///
/// The entry carries no args binding: the dispatcher scans `sys.argv` itself,
/// parses global options in place, gathers the command path, and routes to one
/// command parser. Paths are tried longest first so a nested command is tested
/// before its prefix. Ported from the Rust `generate_dispatcher`.
fn generate_dispatcher(program: &CliProgram, writer: &mut CodeWriter) {
    writer.writeln("def dispatch_cli_or_exit() -> None:");
    writer.indented(|writer| {
        for option in &program.global_options {
            writer.write(&storage_name(&option.binding));
            writer.write(" = ");
            write_default(
                option.default.as_ref(),
                option.flag,
                is_list(&option.ty),
                writer,
            );
            writer.newline();
        }
        writer.writeln("raw = sys.argv[1:]");
        writer.writeln("command_parts: list[str] = []");
        writer.writeln("i = 0");
        writer.writeln("while i < len(raw):");
        writer.indented(|writer| {
            writer.writeln("arg = raw[i]");
            writer.writeln("if arg == \"--help\" or arg == \"-h\":");
            writer.indented(|writer| {
                writer.writeln("print_cli_help()");
                writer.writeln("sys.exit(0)");
            });
            if let Some(version) = &program.version {
                writer.writeln("if arg == \"--version\":");
                writer.indented(|writer| {
                    emit_print(writer, version);
                    writer.writeln("sys.exit(0)");
                });
            }
            let global_options: Vec<&CliOption> = program.global_options.iter().collect();
            writer.writeln("elif arg.startswith(\"--\"):");
            writer.indented(|writer| generate_long_option_parser(&global_options, writer));
            writer.writeln("elif arg.startswith(\"-\") and len(arg) > 1:");
            writer.indented(|writer| generate_short_option_parser(&global_options, writer));
            writer.writeln("else:");
            writer.indented(|writer| {
                writer.writeln("command_parts.append(arg)");
                writer.writeln("command_parts.extend(raw[i + 1:])");
                writer.writeln("break");
            });
        });
        writer.writeln("if not command_parts:");
        writer.indented(|writer| {
            writer.writeln("print_cli_help()");
            writer.writeln("sys.exit(2)");
        });
        let mut commands = program.commands.iter().collect::<Vec<_>>();
        commands.sort_by_key(|command| std::cmp::Reverse(command.path.len()));
        for command in commands {
            let path: Vec<&str> = command.path.iter().map(String::as_str).collect();
            generate_path_dispatch_arm(program, command, &path, writer);
            for alias in &command.aliases {
                generate_path_dispatch_arm(program, command, &alias_path(alias), writer);
            }
        }
        writer.writeln(
            "sys.stderr.write(\"error: unknown command '\" + command_parts[0] + \"'\\n\")",
        );
        writer.writeln("print_cli_help()");
        writer.writeln("sys.exit(2)");
    });
}

fn generate_path_dispatch_arm(
    program: &CliProgram,
    command: &CliCommand,
    parts: &[&str],
    writer: &mut CodeWriter,
) {
    writer.write("if len(command_parts) >= ");
    writer.write(&parts.len().to_string());
    for (index, part) in parts.iter().enumerate() {
        writer.write(" and command_parts[");
        writer.write(&index.to_string());
        writer.write("] == ");
        write_py_string_literal(part, writer);
    }
    writer.writeln(":");
    writer.indented(|writer| generate_dispatch_call(program, command, parts.len(), writer));
}

fn generate_dispatch_call(
    program: &CliProgram,
    command: &CliCommand,
    consumed: usize,
    writer: &mut CodeWriter,
) {
    writer.write("args = ");
    writer.write(&command_parser_name(command));
    writer.write("(command_parts[");
    writer.write(&consumed.to_string());
    writer.write(":]");
    for option in &program.global_options {
        writer.write(", ");
        writer.write(&storage_name(&option.binding));
    }
    writer.writeln(")");
    writer.write(&command.function);
    if command.args_binding.is_some() {
        writer.writeln("(args)");
    } else {
        writer.writeln("()");
    }
    writer.writeln("sys.exit(0)");
}

/// Split an alias spelling on `/`, dropping empty segments, exactly as the
/// Rust `alias_path` does.
fn alias_path(alias: &str) -> Vec<&str> {
    alias.split('/').filter(|part| !part.is_empty()).collect()
}

fn generate_long_option_parser(options: &[&CliOption], writer: &mut CodeWriter) {
    emit_option_name_split(writer);
    for option in options {
        let Some(long) = option.long.as_ref() else {
            continue;
        };
        writer.write("if __cli_name == ");
        write_py_string_literal(&format!("--{long}"), writer);
        writer.writeln(":");
        writer.indented(|writer| generate_option_setter(option, writer));
    }
    writer.writeln("cli_parse_error(\"unknown option '\" + arg + \"'\")");
}

fn generate_short_option_parser(options: &[&CliOption], writer: &mut CodeWriter) {
    emit_option_name_split(writer);
    for option in options {
        let Some(short) = option.short.as_ref() else {
            continue;
        };
        writer.write("if __cli_name == ");
        write_py_string_literal(&format!("-{short}"), writer);
        writer.writeln(":");
        writer.indented(|writer| generate_option_setter(option, writer));
    }
    writer.writeln("cli_parse_error(\"unknown option '\" + arg + \"'\")");
}

/// Split `--name=value` / `-n=value` into the option name and its inline value.
/// A bare `--name` leaves the inline value `None` so the value is taken from the
/// following argument.
fn emit_option_name_split(writer: &mut CodeWriter) {
    writer.writeln("__cli_eq = arg.find(\"=\")");
    writer.writeln("__cli_name = arg[:__cli_eq] if __cli_eq >= 0 else arg");
    writer.writeln("__cli_inline = arg[__cli_eq + 1:] if __cli_eq >= 0 else None");
}

fn generate_option_setter(option: &CliOption, writer: &mut CodeWriter) {
    if option.flag {
        writer.write(&storage_name(&option.binding));
        writer.writeln(" = True");
        writer.writeln("i += 1");
        writer.writeln("continue");
        return;
    }

    writer.writeln("if __cli_inline is not None:");
    writer.indented(|writer| writer.writeln("__cli_raw = __cli_inline"));
    writer.writeln("else:");
    writer.indented(|writer| {
        writer.writeln("i += 1");
        writer.writeln("if i >= len(raw):");
        writer.indented(|writer| {
            writer.writeln("cli_parse_error(\"missing value for \" + arg)");
        });
        writer.writeln("__cli_raw = raw[i]");
    });
    if is_list(&option.ty) {
        writer.write("if ");
        writer.write(&storage_name(&option.binding));
        writer.writeln(" is None:");
        writer.indented(|writer| {
            writer.write(&storage_name(&option.binding));
            writer.writeln(" = []");
        });
        writer.write(&storage_name(&option.binding));
        writer.write(".append(");
        write_parse_value("__cli_raw", &option.ty, "option", &option.binding, writer);
        writer.writeln(")");
    } else {
        writer.write(&storage_name(&option.binding));
        writer.write(" = ");
        write_parse_value("__cli_raw", &option.ty, "option", &option.binding, writer);
        writer.newline();
    }
    writer.writeln("i += 1");
    writer.writeln("continue");
}

fn generate_operand_assignment(operands: &[&CliOperand], writer: &mut CodeWriter) {
    // Operand parsing is fail-fast because generated CLIs are the final user
    // boundary. Optionality/defaults are reflected in storage before assignment;
    // after assignment the command receives concrete fields.
    writer.writeln("__cli_position = 0");
    let has_rest = operands.iter().any(|operand| operand.rest);
    for operand in operands {
        if operand.rest {
            writer.write(&storage_name(&operand.binding));
            writer.write(" = [");
            write_parse_value(
                "__cli_item",
                &operand.ty,
                "operand",
                &operand.binding,
                writer,
            );
            writer.writeln(" for __cli_item in positional[__cli_position:]]");
            writer.writeln("__cli_position = len(positional)");
            continue;
        }
        writer.writeln("if __cli_position < len(positional):");
        writer.indented(|writer| {
            writer.write(&storage_name(&operand.binding));
            writer.write(" = ");
            if is_list(&operand.ty) {
                writer.write("[");
                write_parse_value(
                    "positional[__cli_position]",
                    &operand.ty,
                    "operand",
                    &operand.binding,
                    writer,
                );
                writer.write("]");
            } else {
                write_parse_value(
                    "positional[__cli_position]",
                    &operand.ty,
                    "operand",
                    &operand.binding,
                    writer,
                );
            }
            writer.newline();
            writer.writeln("__cli_position += 1");
        });
        writer.writeln("else:");
        writer.indented(|writer| {
            writer.write(&storage_name(&operand.binding));
            writer.write(" = ");
            if let Some(default) = &operand.default {
                write_default(Some(default), false, is_list(&operand.ty), writer);
            } else {
                writer.write("cli_parse_error(\"missing operand '");
                writer.write(&operand.binding);
                writer.write("'\")");
            }
            writer.newline();
        });
    }
    if !has_rest {
        writer.writeln("if __cli_position < len(positional):");
        writer.indented(|writer| {
            writer.writeln(
                "cli_parse_error(\"unexpected operand '\" + positional[__cli_position] + \"'\")",
            );
        });
    }
}

fn write_parse_value(
    raw_expr: &str,
    ty: &CliType,
    role: &str,
    binding: &str,
    writer: &mut CodeWriter,
) {
    match ty {
        CliType::Int | CliType::IntList => {
            writer.write("cli_parse_integer(");
            writer.write(raw_expr);
            writer.write(&format!(", {role:?}, {binding:?})"));
        }
        CliType::Float => {
            writer.write("cli_parse_float(");
            writer.write(raw_expr);
            writer.write(&format!(", {role:?}, {binding:?})"));
        }
        CliType::Bool => {
            writer.write("cli_parse_boolean(");
            writer.write(raw_expr);
            writer.write(")");
        }
        _ => writer.write(raw_expr),
    }
}

fn write_default(default: Option<&CliDefault>, flag: bool, list: bool, writer: &mut CodeWriter) {
    if flag {
        match default {
            Some(CliDefault::Bool(true)) => writer.write("True"),
            _ => writer.write("False"),
        }
        return;
    }
    let Some(default) = default else {
        writer.write("None");
        return;
    };
    match default {
        CliDefault::Text(value) => {
            write_wrapped(list, writer, |writer| {
                write_py_string_literal(value, writer);
            });
        }
        CliDefault::Integer(value) => {
            write_wrapped(list, writer, |writer| writer.write(&value.to_string()));
        }
        CliDefault::Float(value) => {
            write_wrapped(list, writer, |writer| writer.write(&value.to_string()));
        }
        CliDefault::Bool(value) => {
            write_wrapped(list, writer, |writer| {
                writer.write(if *value { "True" } else { "False" });
            });
        }
        // A `nil` default and a non-literal default both emit `None`; the
        // latter is rejected before emission, so the arm only keeps the match
        // total.
        CliDefault::Nil | CliDefault::Expr(_) => writer.write("None"),
    }
}

fn write_wrapped<F>(list: bool, writer: &mut CodeWriter, write_value: F)
where
    F: FnOnce(&mut CodeWriter),
{
    if list {
        writer.write("[");
    }
    write_value(writer);
    if list {
        writer.write("]");
    }
}

fn usage_suffix(options: &[&CliOption], operands: &[&CliOperand]) -> String {
    let mut parts = Vec::new();
    if !options.is_empty() {
        parts.push("[OPTIONS]".to_owned());
    }
    for operand in operands {
        if operand.rest {
            parts.push(format!("[{}...]", operand.binding));
        } else if operand.default.is_some() {
            parts.push(format!("[{}]", operand.binding));
        } else {
            parts.push(format!("<{}>", operand.binding));
        }
    }
    if parts.is_empty() {
        String::new()
    } else {
        format!(" {}", parts.join(" "))
    }
}

fn option_label(option: &CliOption) -> String {
    let mut names = Vec::new();
    if let Some(short) = &option.short {
        names.push(format!("-{short}"));
    }
    if let Some(long) = &option.long {
        names.push(format!("--{long}"));
    }
    let mut label = names.join(", ");
    if !option.flag {
        label.push(' ');
        label.push_str(value_name(&option.ty));
    }
    label
}

fn operand_label(operand: &CliOperand) -> String {
    if operand.rest {
        format!("{}...", operand.binding)
    } else {
        operand.binding.clone()
    }
}

fn value_name(ty: &CliType) -> &'static str {
    match ty {
        CliType::Int | CliType::IntList => "<NUMERUS>",
        CliType::Float => "<FRACTUS>",
        CliType::Bool => "<BIVALENS>",
        CliType::Bytes => "<OCTETI>",
        _ => "<TEXTUS>",
    }
}

fn storage_name(binding: &str) -> String {
    format!("__cli_{binding}")
}

fn emit_print(writer: &mut CodeWriter, text: &str) {
    writer.write("print(");
    write_py_string_literal(text, writer);
    writer.writeln(")");
}

fn write_py_string_literal(text: &str, writer: &mut CodeWriter) {
    writer.write("\"");
    for ch in text.chars() {
        match ch {
            '\\' => writer.write("\\\\"),
            '"' => writer.write("\\\""),
            '\n' => writer.write("\\n"),
            '\r' => writer.write("\\r"),
            '\t' => writer.write("\\t"),
            _ => writer.write(&ch.to_string()),
        }
    }
    writer.write("\"");
}
