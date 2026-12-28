//! TypeScript-owned CLI support emission.
//!
//! Emits a hand-written argv parser, help text, and fixed exit for the `@ cli`
//! surface selected by [`generate_cli_support`]: the single-command slice plus
//! the static half of subcommand mode (per-command argument interfaces, shared
//! parse helpers, and root plus per-command help). The observable contract
//! mirrors the Rust backend (`crates/radix-hir-rust/src/cli.rs`):
//! parse errors print `error: <message>` to stderr and exit 2, `--help`/`-h`
//! print help to stdout and exit 0, `--version` prints the declared version and
//! exits 0, and `--` ends option parsing. An `exitus` fixed literal, binding,
//! or args field assigns the process exit code after the entry body, the same
//! policy as a non-CLI TypeScript entry: the process drains its streams and
//! ends with that status. Help, version, and parse failures terminate early
//! through `cliExit`, which assigns the code and throws a private sentinel the
//! entry catches, so no `process.exit` cuts a pending stdout write.
//! Help wording and spacing are copied from the Rust `generate_help` helpers so
//! one program prints the same help on every target.
//!
//! The parser is emitted by hand rather than through a target library
//! (argparse, commander, yargs): the behaviour must be identical across
//! targets, and the Rust reference uses a hand-written scan too.
//!
//! Beyond this slice the emitter fails closed with a stable `issue` slug, so a
//! later unit can remove each gate one at a time.

use radix_codegen_shared::cli_ir::{
    CliCommand, CliDefault, CliExit, CliMode, CliOperand, CliOption, CliProgram, CliType,
};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{HirBlock, HirStatementKind};

const ISSUE_MOUNTED: &str = "ts_cli_mounted_command_unsupported";
const ISSUE_OPERAND_TYPE: &str = "ts_cli_operand_type_unsupported";
const ISSUE_OPERAND_DEFAULT: &str = "ts_cli_operand_default_unsupported";
const ISSUE_EXIT: &str = "ts_cli_exit_unsupported";

/// A valid feature this crate has not implemented yet.
fn not_yet(issue: &'static str) -> CodegenError {
    CodegenError::not_yet(
        format!("TypeScript CLI surface is not supported yet: {issue}"),
        vec![DiagnosticArg::new("issue", issue)],
    )
}

/// Emit the TypeScript support code for a CLI program.
///
/// Single-command mode emits one argument record, parse helpers, help and
/// parser. Subcommand mode emits per-command argument interfaces, shared parse
/// helpers, root plus per-command help, per-command parsers, and
/// `dispatchCliOrExit`; the CLI entry calls the dispatcher.
///
/// # Errors
///
/// Returns [`CodegenError`] carrying an `issue` arg for any surface beyond the
/// supported slice: non-scalar operands (`octeti`/`ignotum`), non-literal
/// defaults, an unsupported exit expression, or a mounted (`module`) command.
pub fn generate_cli_support(
    program: &CliProgram,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &program.exit {
        None | Some(CliExit::Fixed(_) | CliExit::Binding(_) | CliExit::Field { .. }) => {}
        Some(CliExit::Unsupported) => return Err(not_yet(ISSUE_EXIT)),
    }
    if program.mode == CliMode::Subcommand {
        return generate_subcommand_cli_support(program, writer);
    }

    let options = options_of(program);
    let operands = operands_of(program);
    validate_cli_bindings(&options, &operands)?;

    emit_args_interface("CliArgs", &options, &operands, writer);
    writer.newline();
    emit_parse_error(writer);
    writer.newline();
    emit_parse_helpers(&options, &operands, writer);
    writer.newline();
    emit_help(program, &options, &operands, writer);
    writer.newline();
    emit_parser(program, &options, &operands, writer);
    Ok(())
}

/// Reject the surface the TypeScript emitter does not lower yet: non-scalar
/// option/operand types and non-literal defaults. Both CLI modes share the
/// check; subcommand mode runs it per command over that command's bindings.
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

/// Emit the concrete TypeScript process-exit policy for a CLI declaration.
///
/// Mirrors the Rust backend's `generate_cli_exit`: a fixed literal writes its
/// number, a binding and a field object resolve their source name to the HIR
/// local in the entry block and carry the TypeScript local mangling
/// (`l_<name>`), and the field itself is read verbatim because the generated
/// argument interface uses the same raw field name. `Unsupported` is reported
/// earlier by the driver's `CODEGEN004`, so it emits nothing here.
pub(crate) fn generate_cli_exit(
    codegen: &crate::module::TsCodegen<'_>,
    entry: &HirBlock,
    exit: Option<&CliExit>,
    writer: &mut CodeWriter,
) {
    let value = match exit {
        Some(CliExit::Fixed(code)) => code.to_string(),
        Some(CliExit::Binding(binding)) => exit_binding_ident(codegen, entry, binding),
        Some(CliExit::Field { object, field }) => {
            format!("{}.{}", exit_binding_ident(codegen, entry, object), field)
        }
        Some(CliExit::Unsupported) | None => return,
    };
    writer.write("((code: number | bigint) => { const __faberProcess = (globalThis as any).process; if (code < 0 || code > 255) { (globalThis as any).console.error(\"error: main exit code outside 0..255\"); if (__faberProcess?.exit) { __faberProcess.exit(70); } } if (__faberProcess) { __faberProcess.exitCode = globalThis.Number(code); } })(");
    writer.write(&value);
    writer.writeln(");");
}

/// Resolve an exit expression's source name to the entry local with that
/// symbol, so the emitted identifier uses the backend's local mangling
/// (`l_<name>`). A name with no matching entry local falls back to the source
/// spelling, which is what a module constant emits.
fn exit_binding_ident(
    codegen: &crate::module::TsCodegen<'_>,
    entry: &HirBlock,
    name: &str,
) -> String {
    entry
        .statements
        .iter()
        .find_map(|stmt| {
            let HirStatementKind::Local(local) = &stmt.kind else {
                return None;
            };
            if codegen.resolve_symbol(local.name) != name {
                return None;
            }
            Some(codegen.binding_ident(local.def_id, local.name))
        })
        .unwrap_or_else(|| name.to_owned())
}

/// Stable generated interface name for a subcommand's argument record.
///
/// The name derives from the command path, not the target function, so aliases
/// and mounted functions share one parser contract — mirroring the Rust
/// backend's `command_args_struct_name`.
pub(crate) fn command_args_interface_name(command: &CliCommand) -> String {
    format!("CliArgs{}", command_path_pascal_suffix(command))
}

fn command_parser_name(command: &CliCommand) -> String {
    format!("parseCliArgs{}", command_path_pascal_suffix(command))
}

fn command_help_name(command: &CliCommand) -> String {
    format!("printCliHelp{}", command_path_pascal_suffix(command))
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

fn command_path_words(part: &str) -> impl Iterator<Item = &str> {
    part.split(|ch: char| !ch.is_ascii_alphanumeric())
        .filter(|part| !part.is_empty())
}

/// Emit the static subcommand surface: one argument interface and argv parser
/// per command, the shared parse helpers, and root plus per-command help.
///
/// Validation covers every command before any text is emitted, so a rejected
/// program leaves no partial output.
fn generate_subcommand_cli_support(
    program: &CliProgram,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    for command in &program.commands {
        if command.module_path.is_some() {
            return Err(not_yet(ISSUE_MOUNTED));
        }
        let (options, operands) = command_cli_bindings(program, command);
        validate_cli_bindings(&options, &operands)?;
    }

    let mut all_options: Vec<&CliOption> = Vec::new();
    let mut all_operands: Vec<&CliOperand> = Vec::new();
    for command in &program.commands {
        let (options, operands) = command_cli_bindings(program, command);
        emit_args_interface(
            &command_args_interface_name(command),
            &options,
            &operands,
            writer,
        );
        writer.newline();
        all_options.extend(options);
        all_operands.extend(operands);
    }
    emit_parse_error(writer);
    writer.newline();
    emit_parse_helpers(&all_options, &all_operands, writer);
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

/// Ported from the Rust backend's `generate_dispatcher`: scan `argv[2..]` for
/// global options, then route the collected command words to the longest
/// matching command path or one of its aliases. An unknown command prints
/// `error: unknown command '<first>'` to stderr and exits 2, the same
/// observable contract as Rust.
fn generate_dispatcher(program: &CliProgram, writer: &mut CodeWriter) {
    let globals: Vec<&CliOption> = program.global_options.iter().collect();
    // Longest paths win so nested commands are tested before their prefixes.
    let mut commands = program.commands.iter().collect::<Vec<_>>();
    commands.sort_by_key(|command| std::cmp::Reverse(command.path.len()));

    writer.writeln("function dispatchCliOrExit(): void {");
    writer.indented(|writer| {
        for option in &program.global_options {
            writer.write("let ");
            writer.write(&storage_name(&option.binding));
            writer.write(": ");
            writer.write(&ts_option_type(option));
            writer.write(" = ");
            write_default(
                option.default.as_ref(),
                option.flag,
                is_list(&option.ty),
                writer,
            );
            writer.writeln(";");
        }
        writer.writeln("const raw: string[] = ((globalThis as any).process?.argv ?? []).slice(2);");
        writer.writeln("const commandParts: string[] = [];");
        writer.writeln("let __cli_index = 0;");
        writer.writeln("while (__cli_index < raw.length) {");
        writer.indented(|writer| {
            writer.writeln("const arg = raw[__cli_index];");
            writer.writeln("if (arg === \"--help\" || arg === \"-h\") {");
            writer.indented(|writer| {
                writer.writeln("printCliHelp();");
                writer.writeln("cliExit(0);");
            });
            writer.writeln("}");
            if let Some(version) = &program.version {
                writer.writeln("if (arg === \"--version\") {");
                writer.indented(|writer| {
                    emit_console_log(writer, version);
                    writer.writeln("cliExit(0);");
                });
                writer.writeln("}");
            }
            writer.writeln("if (arg.startsWith(\"--\")) {");
            writer.indented(|writer| generate_long_option_parser(&globals, writer));
            writer.writeln("} else if (arg.startsWith(\"-\") && arg.length > 1) {");
            writer.indented(|writer| generate_short_option_parser(&globals, writer));
            writer.writeln("} else {");
            writer.indented(|writer| {
                writer.writeln("commandParts.push(arg);");
                writer.writeln(
                    "for (let __cli_rest = __cli_index + 1; __cli_rest < raw.length; __cli_rest++) {",
                );
                writer.indented(|writer| writer.writeln("commandParts.push(raw[__cli_rest]);"));
                writer.writeln("}");
                writer.writeln("break;");
            });
            writer.writeln("}");
        });
        writer.writeln("}");
        writer.writeln("if (commandParts.length === 0) {");
        writer.indented(|writer| {
            writer.writeln("printCliHelp();");
            writer.writeln("cliExit(2);");
        });
        writer.writeln("}");
        for command in commands {
            let path: Vec<&str> = command.path.iter().map(String::as_str).collect();
            generate_path_dispatch_arm(program, command, &path, writer);
            for alias in &command.aliases {
                generate_path_dispatch_arm(program, command, &alias_path(alias), writer);
            }
        }
        writer.writeln("const __faberProc = (globalThis as any).process;");
        writer.writeln(
            "if (__faberProc?.stderr?.write) { __faberProc.stderr.write(\"error: unknown command '\" + commandParts[0] + \"'\\n\"); } else { (globalThis as any).console.error(\"error: unknown command '\" + commandParts[0] + \"'\"); }",
        );
        writer.writeln("printCliHelp();");
        writer.writeln("cliExit(2);");
    });
    writer.writeln("}");
}

fn generate_path_dispatch_arm(
    program: &CliProgram,
    command: &CliCommand,
    parts: &[&str],
    writer: &mut CodeWriter,
) {
    writer.write("if (commandParts.length >= ");
    writer.write(&parts.len().to_string());
    writer.write(" && ");
    for (index, part) in parts.iter().enumerate() {
        if index > 0 {
            writer.write(" && ");
        }
        writer.write("commandParts[");
        writer.write(&index.to_string());
        writer.write("] === ");
        write_ts_string_literal(part, writer);
    }
    writer.writeln(") {");
    writer.indented(|writer| generate_dispatch_call(program, command, parts.len(), writer));
    writer.writeln("}");
}

fn generate_dispatch_call(
    program: &CliProgram,
    command: &CliCommand,
    consumed: usize,
    writer: &mut CodeWriter,
) {
    writer.write("const args = ");
    writer.write(&command_parser_name(command));
    writer.write("(commandParts.slice(");
    writer.write(&consumed.to_string());
    writer.write(")");
    for option in &program.global_options {
        writer.write(", ");
        writer.write(&storage_name(&option.binding));
    }
    writer.writeln(");");
    writer.write(&command.function);
    if command.args_binding.is_some() {
        writer.writeln("(args);");
    } else {
        writer.writeln("();");
    }
    writer.writeln("return;");
}

fn alias_path(alias: &str) -> Vec<&str> {
    alias.split('/').filter(|part| !part.is_empty()).collect()
}

/// Global options/operands first, then command-local ones, so every command
/// parser accepts the globals declared on `@ cli` — as the Rust backend does.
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

/// Root help lists global options and the command table, mirroring the Rust
/// backend's `generate_root_subcommand_help`.
fn generate_root_subcommand_help(program: &CliProgram, writer: &mut CodeWriter) {
    writer.writeln("function printCliHelp(): void {");
    writer.indented(|writer| {
        emit_console_log(
            writer,
            &format!("Usage: {} [OPTIONS] <COMMAND>", program.name),
        );
        if let Some(description) = &program.description {
            emit_console_log(writer, "");
            emit_console_log(writer, description);
        }
        write_option_help(writer, "Global Options:", program.global_options.iter());
        emit_console_log(writer, "");
        emit_console_log(writer, "Commands:");
        for command in &program.commands {
            let path = command.path.join(" ");
            let aliases = if command.aliases.is_empty() {
                String::new()
            } else {
                format!(" (alias: {})", command.aliases.join(", "))
            };
            emit_console_log(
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
    writer.writeln("}");
}

/// Per-command help: `Usage: <name> <path>` plus that command's options and
/// operands. A command never advertises `--version`.
fn generate_command_help(
    program: &CliProgram,
    command: &CliCommand,
    options: &[&CliOption],
    operands: &[&CliOperand],
    writer: &mut CodeWriter,
) {
    writer.write("function ");
    writer.write(&command_help_name(command));
    writer.writeln("(): void {");
    writer.indented(|writer| {
        emit_console_log(
            writer,
            &format!(
                "Usage: {} {}{}",
                program.name,
                command.path.join(" "),
                usage_suffix(options, operands)
            ),
        );
        if let Some(description) = &command.description {
            emit_console_log(writer, "");
            emit_console_log(writer, description);
        }
        write_option_help(writer, "Options:", options.iter().copied());
        write_operand_help(writer, operands);
        write_builtin_help_footer(writer, false);
    });
    writer.writeln("}");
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

fn emit_args_interface(
    name: &str,
    options: &[&CliOption],
    operands: &[&CliOperand],
    writer: &mut CodeWriter,
) {
    writer.write("interface ");
    writer.write(name);
    writer.writeln(" {");
    writer.indented(|writer| {
        for option in options {
            writer.write(&option.binding);
            writer.write(": ");
            writer.write(&ts_option_type(option));
            writer.writeln(";");
        }
        for operand in operands {
            writer.write(&operand.binding);
            writer.write(": ");
            writer.write(&ts_cli_value_type(&operand.ty, operand.rest));
            writer.writeln(";");
        }
    });
    writer.writeln("}");
}

/// A value-taking option with no default is `T | undefined` (Rust's
/// `Option<_>`); a flag or a defaulted option is concrete.
fn ts_option_type(option: &CliOption) -> String {
    let value = ts_cli_value_type(&option.ty, false);
    if option.default.is_none() && !option.flag {
        format!("{value} | undefined")
    } else {
        value
    }
}

/// Scalar base plus list/rest wrapping. `rest` and `list<T>` both produce
/// arrays; a rest `list<T>` nests one level deeper.
fn ts_cli_value_type(ty: &CliType, rest: bool) -> String {
    let base = match ty {
        CliType::Int | CliType::Float | CliType::IntList => "number",
        CliType::Bool => "boolean",
        _ => "string",
    };
    let value = if is_list(ty) {
        format!("{base}[]")
    } else {
        base.to_owned()
    };
    if rest { format!("{value}[]") } else { value }
}

fn emit_parse_error(writer: &mut CodeWriter) {
    // Every early termination (help, version, a parse failure) assigns the
    // exit code and throws this sentinel; the CLI entry catches it and returns,
    // so Node drains buffered stdout before the process ends. A `process.exit`
    // here can drop the tail of help output when stdout is a pipe.
    writer.writeln("class FaberCliExit {");
    writer.indented(|writer| {
        writer.writeln("readonly code: number;");
        writer.writeln("constructor(code: number) { this.code = code; }");
    });
    writer.writeln("}");
    writer.writeln("function cliExit(code: number): never {");
    writer.indented(|writer| {
        writer.writeln("const __faberProcess = (globalThis as any).process;");
        writer.writeln("if (__faberProcess) { __faberProcess.exitCode = code; }");
        writer.writeln("throw new FaberCliExit(code);");
    });
    writer.writeln("}");
    writer.newline();
    writer.writeln("function cliParseError(message: string): never {");
    writer.indented(|writer| {
        writer.writeln("const proc = (globalThis as any).process;");
        writer.writeln("if (proc?.stderr?.write) { proc.stderr.write(\"error: \" + message + \"\\n\"); } else { (globalThis as any).console.error(\"error: \" + message); }");
        writer.writeln("cliExit(2);");
    });
    writer.writeln("}");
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

    if needs_integer {
        writer.writeln(
            "function cliParseInteger(raw: string, role: string, binding: string): number {",
        );
        writer.indented(|writer| {
            writer.writeln("if (!/^[+-]?\\d+$/.test(raw)) {");
            writer.indented(|writer| {
                writer.writeln("cliParseError(\"invalid signatus value '\" + raw + \"' for \" + role + \" '\" + binding + \"'\");");
            });
            writer.writeln("}");
            writer.writeln("return Number(raw);");
        });
        writer.writeln("}");
        writer.newline();
    }
    if needs_float {
        writer.writeln(
            "function cliParseFloat(raw: string, role: string, binding: string): number {",
        );
        writer.indented(|writer| {
            writer.writeln(
                "if (!/^[+-]?(?:\\d+(?:\\.\\d*)?|\\.\\d+)(?:[eE][+-]?\\d+)?$/.test(raw)) {",
            );
            writer.indented(|writer| {
                writer.writeln("cliParseError(\"invalid fractus value '\" + raw + \"' for \" + role + \" '\" + binding + \"'\");");
            });
            writer.writeln("}");
            writer.writeln("return Number(raw);");
        });
        writer.writeln("}");
        writer.newline();
    }
    if needs_boolean {
        writer.writeln("function cliParseBoolean(raw: string): boolean {");
        writer.indented(|writer| {
            writer.writeln("if (raw === \"true\") {");
            writer.indented(|writer| writer.writeln("return true;"));
            writer.writeln("}");
            writer.writeln("if (raw === \"false\") {");
            writer.indented(|writer| writer.writeln("return false;"));
            writer.writeln("}");
            writer.writeln("return cliParseError(\"invalid boolean value '\" + raw + \"'\");");
        });
        writer.writeln("}");
        writer.newline();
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
    writer.writeln("function printCliHelp(): void {");
    writer.indented(|writer| {
        emit_console_log(
            writer,
            &format!("Usage: {}{}", program.name, usage_suffix(options, operands)),
        );
        if let Some(description) = &program.description {
            emit_console_log(writer, "");
            emit_console_log(writer, description);
        }
        write_option_help(writer, "Options:", options.iter().copied());
        write_operand_help(writer, operands);
        write_builtin_help_footer(writer, program.version.is_some());
    });
    writer.writeln("}");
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
    emit_console_log(writer, "");
    emit_console_log(writer, heading);
    for option in options {
        emit_console_log(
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
    emit_console_log(writer, "");
    emit_console_log(writer, "Operands:");
    for operand in operands {
        emit_console_log(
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
    emit_console_log(writer, "");
    emit_console_log(writer, "  -h, --help              Print help");
    if include_version {
        emit_console_log(writer, "      --version           Print version");
    }
}

fn emit_parser(
    program: &CliProgram,
    options: &[&CliOption],
    operands: &[&CliOperand],
    writer: &mut CodeWriter,
) {
    writer.writeln("function parseCliArgsOrExit(): CliArgs {");
    writer.indented(|writer| {
        for option in options {
            writer.write("let ");
            writer.write(&storage_name(&option.binding));
            writer.write(": ");
            writer.write(&ts_option_type(option));
            writer.write(" = ");
            write_default(
                option.default.as_ref(),
                option.flag,
                is_list(&option.ty),
                writer,
            );
            writer.writeln(";");
        }
        for operand in operands {
            writer.write("let ");
            writer.write(&storage_name(&operand.binding));
            writer.write(": ");
            writer.write(&ts_cli_value_type(&operand.ty, operand.rest));
            writer.writeln(";");
        }
        writer.writeln("const positional: string[] = [];");
        writer.writeln("const raw: string[] = ((globalThis as any).process?.argv ?? []).slice(2);");
        writer.writeln("let __cli_index = 0;");
        writer.writeln("while (__cli_index < raw.length) {");
        writer.indented(|writer| {
            writer.writeln("const arg = raw[__cli_index];");
            writer.writeln("if (arg === \"--\") {");
            writer.indented(|writer| {
                writer.writeln(
                    "for (let __cli_rest = __cli_index + 1; __cli_rest < raw.length; __cli_rest++) {",
                );
                writer.indented(|writer| writer.writeln("positional.push(raw[__cli_rest]);"));
                writer.writeln("}");
                writer.writeln("break;");
            });
            writer.writeln("}");
            writer.writeln("if (arg === \"--help\" || arg === \"-h\") {");
            writer.indented(|writer| {
                writer.writeln("printCliHelp();");
                writer.writeln("cliExit(0);");
            });
            writer.writeln("}");
            if let Some(version) = &program.version {
                writer.writeln("if (arg === \"--version\") {");
                writer.indented(|writer| {
                    emit_console_log(writer, version);
                    writer.writeln("cliExit(0);");
                });
                writer.writeln("}");
            }
            writer.writeln("if (arg.startsWith(\"--\")) {");
            writer.indented(|writer| generate_long_option_parser(options, writer));
            writer.writeln("} else if (arg.startsWith(\"-\") && arg.length > 1) {");
            writer.indented(|writer| generate_short_option_parser(options, writer));
            writer.writeln("} else {");
            writer.indented(|writer| {
                writer.writeln("positional.push(arg);");
                writer.writeln("__cli_index += 1;");
                writer.writeln("continue;");
            });
            writer.writeln("}");
        });
        writer.writeln("}");
        generate_operand_assignment(operands, writer);
        writer.writeln("return {");
        writer.indented(|writer| {
            for option in options {
                writer.write(&option.binding);
                writer.write(": ");
                writer.write(&storage_name(&option.binding));
                writer.writeln(",");
            }
            for operand in operands {
                writer.write(&operand.binding);
                writer.write(": ");
                writer.write(&storage_name(&operand.binding));
                writer.writeln(",");
            }
        });
        writer.writeln("};");
    });
    writer.writeln("}");
}

/// Per-command argv parser in subcommand mode. Ported from the Rust backend's
/// `generate_command_parser`: globals arrive as parameters (declared on `@ cli`
/// and seeded by the dispatcher), command-local options are initialized here,
/// and the option scan accepts the full binding list so a global option is also
/// accepted inline and overwrites its parameter.
fn generate_command_parser(
    command: &CliCommand,
    options: &[&CliOption],
    operands: &[&CliOperand],
    writer: &mut CodeWriter,
) {
    writer.write("function ");
    writer.write(&command_parser_name(command));
    writer.write("(input: string[]");
    for option in options.iter().filter(|option| option.global) {
        writer.write(", ");
        writer.write(&storage_name(&option.binding));
        writer.write(": ");
        writer.write(&ts_option_type(option));
    }
    writer.write("): ");
    writer.write(&command_args_interface_name(command));
    writer.writeln(" {");
    writer.indented(|writer| {
        for option in options.iter().filter(|option| !option.global) {
            writer.write("let ");
            writer.write(&storage_name(&option.binding));
            writer.write(": ");
            writer.write(&ts_option_type(option));
            writer.write(" = ");
            write_default(
                option.default.as_ref(),
                option.flag,
                is_list(&option.ty),
                writer,
            );
            writer.writeln(";");
        }
        for operand in operands {
            writer.write("let ");
            writer.write(&storage_name(&operand.binding));
            writer.write(": ");
            writer.write(&ts_cli_value_type(&operand.ty, operand.rest));
            writer.writeln(";");
        }
        writer.writeln("const positional: string[] = [];");
        writer.writeln("const raw: string[] = input;");
        writer.writeln("let __cli_index = 0;");
        writer.writeln("while (__cli_index < raw.length) {");
        writer.indented(|writer| {
            writer.writeln("const arg = raw[__cli_index];");
            writer.writeln("if (arg === \"--\") {");
            writer.indented(|writer| {
                writer.writeln(
                    "for (let __cli_rest = __cli_index + 1; __cli_rest < raw.length; __cli_rest++) {",
                );
                writer.indented(|writer| writer.writeln("positional.push(raw[__cli_rest]);"));
                writer.writeln("}");
                writer.writeln("break;");
            });
            writer.writeln("}");
            writer.writeln("if (arg === \"--help\" || arg === \"-h\") {");
            writer.indented(|writer| {
                writer.write(&command_help_name(command));
                writer.writeln("();");
                writer.writeln("cliExit(0);");
            });
            writer.writeln("}");
            writer.writeln("if (arg.startsWith(\"--\")) {");
            writer.indented(|writer| generate_long_option_parser(options, writer));
            writer.writeln("} else if (arg.startsWith(\"-\") && arg.length > 1) {");
            writer.indented(|writer| generate_short_option_parser(options, writer));
            writer.writeln("} else {");
            writer.indented(|writer| {
                writer.writeln("positional.push(arg);");
                writer.writeln("__cli_index += 1;");
                writer.writeln("continue;");
            });
            writer.writeln("}");
        });
        writer.writeln("}");
        generate_operand_assignment(operands, writer);
        writer.writeln("return {");
        writer.indented(|writer| {
            for option in options {
                writer.write(&option.binding);
                writer.write(": ");
                writer.write(&storage_name(&option.binding));
                writer.writeln(",");
            }
            for operand in operands {
                writer.write(&operand.binding);
                writer.write(": ");
                writer.write(&storage_name(&operand.binding));
                writer.writeln(",");
            }
        });
        writer.writeln("};");
    });
    writer.writeln("}");
}

fn generate_long_option_parser(options: &[&CliOption], writer: &mut CodeWriter) {
    emit_option_name_split(writer);
    for option in options {
        let Some(long) = option.long.as_ref() else {
            continue;
        };
        writer.write("if (__cli_name === ");
        write_ts_string_literal(&format!("--{long}"), writer);
        writer.writeln(") {");
        writer.indented(|writer| generate_option_setter(option, writer));
        writer.writeln("}");
    }
    writer.writeln("cliParseError(\"unknown option '\" + arg + \"'\");");
}

fn generate_short_option_parser(options: &[&CliOption], writer: &mut CodeWriter) {
    emit_option_name_split(writer);
    for option in options {
        let Some(short) = option.short.as_ref() else {
            continue;
        };
        writer.write("if (__cli_name === ");
        write_ts_string_literal(&format!("-{short}"), writer);
        writer.writeln(") {");
        writer.indented(|writer| generate_option_setter(option, writer));
        writer.writeln("}");
    }
    writer.writeln("cliParseError(\"unknown option '\" + arg + \"'\");");
}

/// Split `--name=value` / `-n=value` into the option name and its inline value.
/// A bare `--name` leaves the inline value `undefined` so the value is taken
/// from the following argument.
fn emit_option_name_split(writer: &mut CodeWriter) {
    writer.writeln("const __cli_eq = arg.indexOf(\"=\");");
    writer.writeln("const __cli_name = __cli_eq >= 0 ? arg.slice(0, __cli_eq) : arg;");
    writer.writeln(
        "const __cli_inline: string | undefined = __cli_eq >= 0 ? arg.slice(__cli_eq + 1) : undefined;",
    );
}

fn generate_option_setter(option: &CliOption, writer: &mut CodeWriter) {
    if option.flag {
        writer.write(&storage_name(&option.binding));
        writer.writeln(" = true;");
        writer.writeln("__cli_index += 1;");
        writer.writeln("continue;");
        return;
    }

    writer.writeln("let __cli_raw: string;");
    writer.writeln("if (__cli_inline !== undefined) {");
    writer.indented(|writer| writer.writeln("__cli_raw = __cli_inline;"));
    writer.writeln("} else {");
    writer.indented(|writer| {
        writer.writeln("__cli_index += 1;");
        writer.writeln("if (__cli_index >= raw.length) {");
        writer.indented(|writer| {
            writer.writeln("cliParseError(\"missing value for \" + arg);");
        });
        writer.writeln("}");
        writer.writeln("__cli_raw = raw[__cli_index];");
    });
    writer.writeln("}");
    if is_list(&option.ty) {
        writer.write("if (");
        writer.write(&storage_name(&option.binding));
        writer.writeln(" === undefined) {");
        writer.indented(|writer| {
            writer.write(&storage_name(&option.binding));
            writer.writeln(" = [];");
        });
        writer.writeln("}");
        writer.write(&storage_name(&option.binding));
        writer.write(".push(");
        write_parse_value("__cli_raw", &option.ty, "option", &option.binding, writer);
        writer.writeln(");");
    } else {
        writer.write(&storage_name(&option.binding));
        writer.write(" = ");
        write_parse_value("__cli_raw", &option.ty, "option", &option.binding, writer);
        writer.writeln(";");
    }
    writer.writeln("__cli_index += 1;");
    writer.writeln("continue;");
}

fn generate_operand_assignment(operands: &[&CliOperand], writer: &mut CodeWriter) {
    // Operand parsing is fail-fast because generated CLIs are the final user
    // boundary. Optionality/defaults are reflected in storage before assignment;
    // after assignment the command receives concrete fields.
    writer.writeln("let __cli_position = 0;");
    let has_rest = operands.iter().any(|operand| operand.rest);
    for operand in operands {
        if operand.rest {
            writer.write(&storage_name(&operand.binding));
            writer.write(" = positional.slice(__cli_position).map((__cli_raw) => ");
            write_parse_value(
                "__cli_raw",
                &operand.ty,
                "operand",
                &operand.binding,
                writer,
            );
            writer.writeln(");");
            writer.writeln("__cli_position = positional.length;");
            continue;
        }
        writer.writeln("if (__cli_position < positional.length) {");
        writer.indented(|writer| {
            writer.write(&storage_name(&operand.binding));
            writer.write(" = ");
            write_operand_value(
                "positional[__cli_position]",
                &operand.ty,
                "operand",
                &operand.binding,
                writer,
            );
            writer.writeln(";");
            writer.writeln("__cli_position += 1;");
        });
        writer.writeln("} else {");
        writer.indented(|writer| {
            writer.write(&storage_name(&operand.binding));
            writer.write(" = ");
            if let Some(default) = &operand.default {
                write_default(Some(default), false, is_list(&operand.ty), writer);
            } else {
                writer.write("cliParseError(\"missing operand '");
                writer.write(&operand.binding);
                writer.write("'\")");
            }
            writer.writeln(";");
        });
        writer.writeln("}");
    }
    if !has_rest {
        writer.writeln("if (__cli_position < positional.length) {");
        writer.indented(|writer| {
            writer.writeln(
                "cliParseError(\"unexpected operand '\" + positional[__cli_position] + \"'\");",
            );
        });
        writer.writeln("}");
    }
}

/// A non-rest `list<T>` operand consumes one positional into a one-element
/// array; a rest operand maps every remaining positional.
fn write_operand_value(
    raw_expr: &str,
    ty: &CliType,
    role: &str,
    binding: &str,
    writer: &mut CodeWriter,
) {
    if is_list(ty) {
        writer.write("[");
        write_parse_value(raw_expr, ty, role, binding, writer);
        writer.write("]");
    } else {
        write_parse_value(raw_expr, ty, role, binding, writer);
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
            writer.write("cliParseInteger(");
            writer.write(raw_expr);
            writer.write(&format!(", {role:?}, {binding:?})"));
        }
        CliType::Float => {
            writer.write("cliParseFloat(");
            writer.write(raw_expr);
            writer.write(&format!(", {role:?}, {binding:?})"));
        }
        CliType::Bool => {
            writer.write("cliParseBoolean(");
            writer.write(raw_expr);
            writer.write(")");
        }
        _ => writer.write(raw_expr),
    }
}

fn write_default(default: Option<&CliDefault>, flag: bool, list: bool, writer: &mut CodeWriter) {
    if flag {
        match default {
            Some(CliDefault::Bool(true)) => writer.write("true"),
            _ => writer.write("false"),
        }
        return;
    }
    let Some(default) = default else {
        writer.write("undefined");
        return;
    };
    match default {
        // Non-literal defaults are rejected before emission, so `Expr` emits the
        // same `undefined` as `Nil`; the merged arm keeps the match total.
        CliDefault::Nil | CliDefault::Expr(_) => writer.write("undefined"),
        CliDefault::Text(value) => {
            write_wrapped(list, writer, |writer| {
                write_ts_string_literal(value, writer);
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
                writer.write(if *value { "true" } else { "false" });
            });
        }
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

fn emit_console_log(writer: &mut CodeWriter, text: &str) {
    writer.write("(globalThis as any).console.log(");
    write_ts_string_literal(text, writer);
    writer.writeln(");");
}

fn storage_name(binding: &str) -> String {
    format!("__cli_{binding}")
}

fn write_ts_string_literal(text: &str, writer: &mut CodeWriter) {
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
