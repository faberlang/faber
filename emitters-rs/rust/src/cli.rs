//! Rust-owned CLI support emission.
//!
//! This module writes the parser, help text, command dispatcher, argument
//! structs, and exit handling that are embedded into generated Rust output for
//! `@ cli` programs. The CLI model is analyzed before codegen, but the runtime
//! mechanics here are target-specific: they depend on `std::env::args`,
//! `std::process::exit`, Rust storage types, and direct calls into generated
//! Rust functions.
//!
//! INVARIANTS
//! ==========
//! - Parse errors print to stderr and exit with code 2.
//! - Help and version output exit with code 0.
//! - Single-command mode emits one `CliArgs` parser consumed by `incipit`.
//! - Subcommand mode emits one args struct/parser per command plus a root
//!   dispatcher that never returns.
//! - Defaults are lowered into Rust literals or strings at generation time;
//!   missing non-flag options remain `Option<_>` until parsing fills them.
//!
//! WHY THIS IS RUST BACKEND OWNED
//! ==============================
//! Faber CLI declarations describe command shape, not a portable runtime API.
//! Keeping this support code in the Rust backend lets other targets choose
//! native process, argument, and exit behavior without carrying Rust-specific
//! parser scaffolding through target-neutral HIR.

use crate::expr::trap_form::{self, TrapKind};
use radix_codegen_shared::CodeWriter;
use radix_codegen_shared::cli_help;
use radix_codegen_shared::cli_ir::{
    CliCommand, CliDefault, CliExit, CliMode, CliOperand, CliOption, CliProgram, CliType,
};

/// Emit generated parser/help/support functions for the selected CLI mode.
///
/// Single-command mode shares global and command-local options because the
/// entry block receives one argument record. Subcommand mode keeps each command
/// parser separate so dispatch can select a function before parsing
/// command-local operands.
pub(crate) fn generate_cli_support(program: &CliProgram, writer: &mut CodeWriter) {
    if program.mode == CliMode::Subcommand {
        generate_subcommand_cli_support(program, writer);
        return;
    }

    let options = program
        .global_options
        .iter()
        .chain(program.options.iter())
        .collect::<Vec<_>>();
    let operands = program
        .global_operands
        .iter()
        .chain(program.operands.iter())
        .collect::<Vec<_>>();

    generate_named_args_struct("CliArgs", &options, &operands, writer);
    writer.newline();
    generate_parse_error(writer);
    writer.newline();
    generate_help(program, &options, &operands, writer);
    writer.newline();
    generate_parser(program, &options, &operands, writer);
}

pub(crate) fn generate_command_dispatch(program: &CliProgram, writer: &mut CodeWriter) {
    if program.mode == CliMode::Subcommand {
        writer.writeln("dispatch_cli_or_exit();");
    }
}

/// Emit the concrete Rust process-exit policy for a Faber CLI declaration.
///
/// Unsupported exit declarations fall back to success here because the driver
/// reports a diagnostic before successful Rust CLI output is exposed; codegen
/// still keeps this arm total for the generated program boundary it was given.
pub(crate) fn generate_cli_exit(exit: &CliExit, writer: &mut CodeWriter) {
    match exit {
        CliExit::Fixed(code) => {
            write_process_exit(writer, &code.to_string());
        }
        CliExit::Binding(binding) => {
            write_process_exit(writer, &format!("{binding} as i32"));
        }
        CliExit::Field { object, field } => {
            write_process_exit(writer, &format!("{object}.{field} as i32"));
        }
        CliExit::Unsupported => {
            write_process_exit(writer, "0");
        }
    }
}

/// Flush generated stdout before ending the process (which skips destructors).
fn write_process_exit(writer: &mut CodeWriter, code: &str) {
    writer.writeln("let _ = faber::stdout::flush();");
    writer.write("std::process::exit(");
    writer.write(code);
    writer.writeln(");");
}

/// Stable generated type name for a subcommand's argument record.
///
/// The name is derived from the command path rather than the target function so
/// aliases and mounted functions continue to share one parser contract.
pub(crate) fn command_args_struct_name(command: &CliCommand) -> String {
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

fn generate_subcommand_cli_support(program: &CliProgram, writer: &mut CodeWriter) {
    // Dispatcher is last so `main` can jump into one non-returning entrypoint.
    for command in &program.commands {
        let (options, operands) = command_cli_bindings(program, command);
        generate_named_args_struct(
            &command_args_struct_name(command),
            &options,
            &operands,
            writer,
        );
        writer.newline();
    }
    generate_parse_error(writer);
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
}

fn command_cli_bindings<'a>(
    program: &'a CliProgram,
    command: &'a CliCommand,
) -> (Vec<&'a CliOption>, Vec<&'a CliOperand>) {
    cli_help::command_bindings(program, command)
}

fn generate_named_args_struct(
    name: &str,
    options: &[&CliOption],
    operands: &[&CliOperand],
    writer: &mut CodeWriter,
) {
    writer.writeln("#[derive(Debug, Clone)]");
    writer.write("struct ");
    writer.write(name);
    writer.writeln(" {");
    writer.indented(|writer| {
        for option in options {
            writer.write("pub ");
            writer.write(&option.binding);
            writer.write(": ");
            writer.write(&rust_cli_type(
                &option.ty,
                option.default.is_none() && !option.flag,
                false,
            ));
            writer.writeln(",");
        }
        for operand in operands {
            writer.write("pub ");
            writer.write(&operand.binding);
            writer.write(": ");
            writer.write(&rust_cli_type(&operand.ty, false, operand.rest));
            writer.writeln(",");
        }
    });
    writer.writeln("}");
}

fn generate_parse_error(writer: &mut CodeWriter) {
    writer.writeln("fn cli_parse_error(message: String) -> ! {");
    writer.indented(|writer| {
        writer.writeln("faber::stdout::eprintln(format_args!(\"error: {}\", message));");
        write_process_exit(writer, "2");
    });
    writer.writeln("}");
}

fn generate_help(
    program: &CliProgram,
    options: &[&CliOption],
    operands: &[&CliOperand],
    writer: &mut CodeWriter,
) {
    write_help_function(
        writer,
        "print_cli_help",
        &cli_help::single_command_help_lines(program, options, operands),
    );
}

fn generate_root_subcommand_help(program: &CliProgram, writer: &mut CodeWriter) {
    write_help_function(
        writer,
        "print_cli_help",
        &cli_help::subcommand_root_help_lines(program),
    );
}

fn generate_command_help(
    program: &CliProgram,
    command: &CliCommand,
    options: &[&CliOption],
    operands: &[&CliOperand],
    writer: &mut CodeWriter,
) {
    write_help_function(
        writer,
        &command_help_name(command),
        &cli_help::command_help_lines(program, command, options, operands),
    );
}

/// Emit a function that prints the shared renderer's lines, each as an escaped argument.
fn write_help_function(writer: &mut CodeWriter, name: &str, lines: &[String]) {
    writer.write("fn ");
    writer.write(name);
    writer.writeln("() {");
    writer.indented(|writer| {
        for line in lines {
            write_println(writer, line);
        }
    });
    writer.writeln("}");
}

fn write_cli_parse_body(
    writer: &mut CodeWriter,
    options: &[&CliOption],
    operands: &[&CliOperand],
    program: &CliProgram,
) {
    for option in options {
        writer.write("let mut ");
        writer.write(&storage_name(&option.binding));
        writer.write(" = ");
        write_default(option.default.as_ref(), option.flag, writer);
        writer.writeln(";");
    }
    for operand in operands {
        writer.write("let mut ");
        writer.write(&storage_name(&operand.binding));
        writer.write(": ");
        writer.write(&rust_cli_storage_type(&operand.ty, operand.rest));
        writer.write(" = ");
        if operand.rest {
            writer.writeln("Vec::new();");
        } else {
            writer.writeln("None;");
        }
    }
    writer.writeln("let mut positional: Vec<String> = Vec::new();");
    writer.writeln("let mut iter = std::env::args().skip(1).peekable();");
    writer.writeln("while let Some(arg) = iter.next() {");
    writer.indented(|writer| {
        writer.writeln("if arg == \"--\" {");
        writer.indented(|writer| {
            writer.writeln("positional.extend(iter);");
            writer.writeln("break;");
        });
        writer.writeln("}");
        writer.writeln("if arg == \"--help\" || arg == \"-h\" {");
        writer.indented(|writer| {
            writer.writeln("print_cli_help();");
            write_process_exit(writer, "0");
        });
        writer.writeln("}");
        if let Some(version) = &program.version {
            writer.writeln("if arg == \"--version\" {");
            writer.indented(|writer| {
                write_println(writer, version);
                write_process_exit(writer, "0");
            });
            writer.writeln("}");
        }
        writer.writeln("if arg.starts_with(\"--\") {");
        writer.indented(|writer| generate_long_option_parser(options, writer));
        writer.writeln("}");
        writer.writeln("if arg.starts_with('-') && arg.len() > 1 {");
        writer.indented(|writer| generate_short_option_parser(options, writer));
        writer.writeln("}");
        writer.writeln("positional.push(arg);");
    });
    writer.writeln("}");
    generate_operand_assignment(operands, writer);
    writer.writeln("CliArgs {");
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
            if operand.rest {
                writer.write(&storage_name(&operand.binding));
            } else {
                writer.write(&operand.binding);
            }
            writer.writeln(",");
        }
    });
    writer.writeln("}");
}

fn generate_parser(
    program: &CliProgram,
    options: &[&CliOption],
    operands: &[&CliOperand],
    writer: &mut CodeWriter,
) {
    writer.writeln("fn parse_cli_args_or_exit() -> CliArgs {");
    writer.indented(|writer| write_cli_parse_body(writer, options, operands, program));
    writer.writeln("}");
}

fn generate_command_parser(
    command: &CliCommand,
    options: &[&CliOption],
    operands: &[&CliOperand],
    writer: &mut CodeWriter,
) {
    writer.write("fn ");
    writer.write(&command_parser_name(command));
    writer.write("(__radix_cli_input: Vec<String>");
    for option in options.iter().filter(|option| option.global) {
        writer.write(", mut ");
        writer.write(&storage_name(&option.binding));
        writer.write(": ");
        writer.write(&rust_cli_type(
            &option.ty,
            option.default.is_none() && !option.flag,
            false,
        ));
    }
    writer.write(") -> ");
    writer.write(&command_args_struct_name(command));
    writer.writeln(" {");
    writer.indented(|writer| {
        for option in options.iter().filter(|option| !option.global) {
            writer.write("let mut ");
            writer.write(&storage_name(&option.binding));
            writer.write(" = ");
            write_default(option.default.as_ref(), option.flag, writer);
            writer.writeln(";");
        }
        for operand in operands {
            writer.write("let mut ");
            writer.write(&storage_name(&operand.binding));
            writer.write(": ");
            writer.write(&rust_cli_storage_type(&operand.ty, operand.rest));
            writer.write(" = ");
            if operand.rest {
                writer.writeln("Vec::new();");
            } else {
                writer.writeln("None;");
            }
        }
        writer.writeln("let mut positional: Vec<String> = Vec::new();");
        writer.writeln("let mut iter = __radix_cli_input.into_iter().peekable();");
        writer.writeln("while let Some(arg) = iter.next() {");
        writer.indented(|writer| {
            writer.writeln("if arg == \"--\" {");
            writer.indented(|writer| {
                writer.writeln("positional.extend(iter);");
                writer.writeln("break;");
            });
            writer.writeln("}");
            writer.writeln("if arg == \"--help\" || arg == \"-h\" {");
            writer.indented(|writer| {
                writer.write(&command_help_name(command));
                writer.writeln("();");
                write_process_exit(writer, "0");
            });
            writer.writeln("}");
            writer.writeln("if arg.starts_with(\"--\") {");
            writer.indented(|writer| generate_long_option_parser(options, writer));
            writer.writeln("}");
            writer.writeln("if arg.starts_with('-') && arg.len() > 1 {");
            writer.indented(|writer| generate_short_option_parser(options, writer));
            writer.writeln("}");
            writer.writeln("positional.push(arg);");
        });
        writer.writeln("}");
        generate_operand_assignment(operands, writer);
        writer.write(&command_args_struct_name(command));
        writer.writeln(" {");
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
                if operand.rest {
                    writer.write(&storage_name(&operand.binding));
                } else {
                    writer.write(&operand.binding);
                }
                writer.writeln(",");
            }
        });
        writer.writeln("}");
    });
    writer.writeln("}");
}

fn generate_dispatcher(program: &CliProgram, writer: &mut CodeWriter) {
    // Longest paths win so nested commands are tested before their prefixes.
    // The parser has already accepted the command model; this dispatcher only
    // chooses among concrete generated Rust calls.
    writer.writeln("fn dispatch_cli_or_exit() -> ! {");
    writer.indented(|writer| {
        for option in &program.global_options {
            writer.write("let mut ");
            writer.write(&storage_name(&option.binding));
            writer.write(" = ");
            write_default(option.default.as_ref(), option.flag, writer);
            writer.writeln(";");
        }
        writer.writeln("let mut iter = std::env::args().skip(1).peekable();");
        writer.writeln("let mut command_parts: Vec<String> = Vec::new();");
        writer.writeln("while let Some(arg) = iter.next() {");
        writer.indented(|writer| {
            writer.writeln("if arg == \"--help\" || arg == \"-h\" {");
            writer.indented(|writer| {
                writer.writeln("print_cli_help();");
                write_process_exit(writer, "0");
            });
            writer.writeln("}");
            if let Some(version) = &program.version {
                writer.writeln("if arg == \"--version\" {");
                writer.indented(|writer| {
                    write_println(writer, version);
                    write_process_exit(writer, "0");
                });
                writer.writeln("}");
            }
            writer.writeln("if arg.starts_with(\"--\") {");
            writer.indented(|writer| {
                generate_long_option_parser(
                    &program.global_options.iter().collect::<Vec<_>>(),
                    writer,
                );
            });
            writer.writeln("}");
            writer.writeln("if arg.starts_with('-') && arg.len() > 1 {");
            writer.indented(|writer| {
                generate_short_option_parser(
                    &program.global_options.iter().collect::<Vec<_>>(),
                    writer,
                );
            });
            writer.writeln("}");
            writer.writeln("command_parts.push(arg);");
            writer.writeln("command_parts.extend(iter);");
            writer.writeln("break;");
        });
        writer.writeln("}");
        writer.writeln("if command_parts.is_empty() {");
        writer.indented(|writer| {
            writer.writeln("print_cli_help();");
            write_process_exit(writer, "2");
        });
        writer.writeln("}");
        let mut commands = program.commands.iter().collect::<Vec<_>>();
        commands.sort_by_key(|command| std::cmp::Reverse(command.path.len()));
        for command in commands {
            let path: Vec<&str> = command.path.iter().map(String::as_str).collect();
            generate_path_dispatch_arm(program, command, &path, writer);
            for alias in &command.aliases {
                generate_path_dispatch_arm(program, command, &alias_path(alias), writer);
            }
        }
        writer.writeln("faber::stdout::eprintln(format_args!(\"error: unknown command '{}'\", command_parts[0]));");
        writer.writeln("print_cli_help();");
        write_process_exit(writer, "2");
    });
    writer.writeln("}");
}

fn generate_path_dispatch_arm(
    program: &CliProgram,
    command: &CliCommand,
    parts: &[&str],
    writer: &mut CodeWriter,
) {
    writer.write("if command_parts.len() >= ");
    writer.write(&parts.len().to_string());
    writer.write(" && ");
    for (index, part) in parts.iter().enumerate() {
        if index > 0 {
            writer.write(" && ");
        }
        writer.write("command_parts[");
        writer.write(&index.to_string());
        writer.write("] == ");
        write_rust_string_literal(part, writer);
    }
    writer.writeln(" {");
    writer.indented(|writer| generate_dispatch_call(program, command, parts.len(), writer));
    writer.writeln("}");
}

fn generate_dispatch_call(
    program: &CliProgram,
    command: &CliCommand,
    consumed: usize,
    writer: &mut CodeWriter,
) {
    writer.write("let args = ");
    writer.write(&command_parser_name(command));
    writer.write("(command_parts[");
    writer.write(&consumed.to_string());
    writer.write("..].to_vec()");
    for option in &program.global_options {
        writer.write(", ");
        writer.write(&storage_name(&option.binding));
    }
    writer.writeln(");");
    if command.args_binding.is_some() {
        write_command_function(command, writer);
        writer.writeln("(args);");
    } else {
        write_command_function(command, writer);
        writer.writeln("();");
    }
    write_process_exit(writer, "0");
}

fn write_command_function(command: &CliCommand, writer: &mut CodeWriter) {
    if let Some(module_path) = &command.module_path {
        for segment in module_path {
            writer.write(segment);
            writer.write("::");
        }
    }
    writer.write(&command.function);
}

fn alias_path(alias: &str) -> Vec<&str> {
    alias.split('/').filter(|part| !part.is_empty()).collect()
}

fn generate_long_option_parser(options: &[&CliOption], writer: &mut CodeWriter) {
    writer.writeln("let (__cli_name, __cli_inline_value) = match arg.split_once('=') {");
    writer.indented(|writer| {
        writer.writeln("Some((name, value)) => (name, Some(value.to_owned())),");
        writer.writeln("None => (arg.as_str(), None),");
    });
    writer.writeln("};");
    writer.writeln("match __cli_name {");
    writer.indented(|writer| {
        for option in options {
            let Some(long) = option.long.as_ref() else {
                continue;
            };
            write_string_match(long, "--", writer);
            writer.writeln(" => {");
            writer.indented(|writer| {
                generate_option_setter(option, "__cli_name", "__cli_inline_value", writer);
            });
            writer.writeln("},");
        }
        writer.writeln("_ => cli_parse_error(format!(\"unknown option '{}'\", arg)),");
    });
    writer.writeln("}");
    writer.writeln("continue;");
}

fn generate_short_option_parser(options: &[&CliOption], writer: &mut CodeWriter) {
    writer.writeln("match arg.as_str() {");
    writer.indented(|writer| {
        for option in options {
            let Some(short) = option.short.as_ref() else {
                continue;
            };
            write_string_match(short, "-", writer);
            writer.writeln(" => {");
            writer
                .indented(|writer| generate_option_setter(option, "arg.as_str()", "None", writer));
            writer.writeln("},");
        }
        writer.writeln("_ => cli_parse_error(format!(\"unknown option '{}'\", arg)),");
    });
    writer.writeln("}");
    writer.writeln("continue;");
}

fn generate_option_setter(
    option: &CliOption,
    label_expr: &str,
    inline_expr: &str,
    writer: &mut CodeWriter,
) {
    if option.flag {
        writer.write(&storage_name(&option.binding));
        writer.writeln(" = true;");
        return;
    }

    writer.write("let __radix_cli_raw = match ");
    writer.write(inline_expr);
    writer.writeln(" {");
    writer.indented(|writer| {
        writer.writeln("Some(value) => value,");
        writer.write("None => iter.next().unwrap_or_else(|| cli_parse_error(format!(\"missing value for {}\", ");
        writer.write(label_expr);
        writer.writeln("))),");
    });
    writer.writeln("};");
    writer.write(&storage_name(&option.binding));
    writer.write(" = ");
    if option.default.is_none() {
        writer.write("Some(");
        write_parse_value(
            "__radix_cli_raw",
            &option.ty,
            "option",
            &option.binding,
            writer,
        );
        writer.writeln(");");
    } else {
        write_parse_value(
            "__radix_cli_raw",
            &option.ty,
            "option",
            &option.binding,
            writer,
        );
        writer.writeln(";");
    }
}

fn generate_operand_assignment(operands: &[&CliOperand], writer: &mut CodeWriter) {
    // Operand parsing is intentionally fail-fast because generated CLIs are the
    // final user boundary. Optionality/defaults are reflected in storage before
    // this point; after assignment, command functions receive concrete fields.
    writer.writeln("let mut positional_iter = positional.into_iter();");
    let has_rest = operands.iter().any(|operand| operand.rest);
    for operand in operands {
        if operand.rest {
            writer.write(&storage_name(&operand.binding));
            writer.write(" = positional_iter.map(|raw| ");
            write_parse_value("raw", &operand.ty, "operand", &operand.binding, writer);
            writer.writeln(").collect();");
            continue;
        }
        writer.write(&storage_name(&operand.binding));
        writer.write(" = Some(match positional_iter.next() { Some(raw) => ");
        write_parse_value("raw", &operand.ty, "operand", &operand.binding, writer);
        if let Some(default) = &operand.default {
            writer.write(", None => ");
            write_default_value(default, writer);
        } else {
            writer.write(", None => cli_parse_error(");
            write_rust_string_literal(&format!("missing operand '{}'", operand.binding), writer);
            writer.write(".to_owned())");
        }
        writer.writeln(" });");
    }
    if !has_rest {
        writer.writeln("if let Some(extra) = positional_iter.next() {");
        writer.indented(|writer| {
            writer.writeln("cli_parse_error(format!(\"unexpected operand '{}'\", extra));");
        });
        writer.writeln("}");
    }
    for operand in operands.iter().filter(|operand| !operand.rest) {
        writer.write("let ");
        writer.write(&operand.binding);
        writer.write(" = ");
        writer.write(&trap_form::some_open());
        writer.write(&storage_name(&operand.binding));
        writer.write(&trap_form::some_close(TrapKind::Other(
            "operand initialized",
        )));
        writer.writeln(";");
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
            writer.write(raw_expr);
            writer.write(&format!(".parse::<i64>().unwrap_or_else(|_| cli_parse_error(format!(\"invalid signatus value '{{}}' for {} '{}'\", ", role, binding));
            writer.write(raw_expr);
            writer.write(")))");
        }
        CliType::Float => {
            writer.write(raw_expr);
            writer.write(&format!(".parse::<f64>().unwrap_or_else(|_| cli_parse_error(format!(\"invalid fractus value '{{}}' for {} '{}'\", ", role, binding));
            writer.write(raw_expr);
            writer.write(")))");
        }
        CliType::Bool => {
            writer.write(raw_expr);
            writer
                .write(".parse::<bool>().unwrap_or_else(|_| cli_parse_error(format!(\"invalid boolean value '{}'\", ");
            writer.write(raw_expr);
            writer.write(")))");
        }
        // An `octeti` value is `lista<b8>`: the argument's UTF-8 bytes.
        CliType::Bytes => {
            writer.write(raw_expr);
            writer.write(".as_bytes().to_vec()");
        }
        _ => {
            writer.write(raw_expr);
            writer.write(".to_owned()");
        }
    }
}

fn write_default(default: Option<&CliDefault>, flag: bool, writer: &mut CodeWriter) {
    if flag {
        write_default_value(default.unwrap_or(&CliDefault::Bool(false)), writer);
    } else if let Some(default) = default {
        write_default_value(default, writer);
    } else {
        writer.write("None");
    }
}

fn write_default_value(default: &CliDefault, writer: &mut CodeWriter) {
    match default {
        CliDefault::Text(value) | CliDefault::Expr(value) => {
            write_rust_string_literal(value, writer);
            writer.write(".to_owned()");
        }
        CliDefault::Integer(value) => writer.write(&value.to_string()),
        CliDefault::Float(value) => writer.write(&value.to_string()),
        CliDefault::Bool(value) => writer.write(if *value { "true" } else { "false" }),
        CliDefault::Nil => writer.write("None"),
    }
}

fn rust_cli_storage_type(ty: &CliType, rest: bool) -> String {
    if rest {
        return rust_cli_type(ty, false, true);
    }
    format!("Option<{}>", rust_cli_type(ty, false, false))
}

fn rust_cli_type(ty: &CliType, optional: bool, rest: bool) -> String {
    // This is the CLI-specific value policy, not the full Faber type mapper.
    // CLI input enters as strings and lowers only to the scalar/list shapes
    // accepted by the CLI declaration model.
    let base = match ty {
        CliType::Int | CliType::IntList => "i64",
        CliType::Float => "f64",
        CliType::Bool => "bool",
        CliType::Bytes => "Vec<u8>",
        _ => "String",
    };
    let value = if rest || matches!(ty, CliType::TextList | CliType::IntList) {
        format!("Vec<{base}>")
    } else {
        base.to_owned()
    };
    if optional {
        format!("Option<{value}>")
    } else {
        value
    }
}

fn write_string_match(value: &str, prefix: &str, writer: &mut CodeWriter) {
    write_rust_string_literal(&format!("{prefix}{value}"), writer);
}

fn storage_name(binding: &str) -> String {
    format!("__radix_cli_{binding}")
}

/// Emit a `println!` line with `text` as an escaped argument, never as the
/// format string. Description text at the callers is attacker-controlled CLI
/// annotation text: in format-string position a bare `{` would make the
/// generated crate fail to compile, while behind `"{}"` the same bytes are
/// inert data.
fn write_println(writer: &mut CodeWriter, text: &str) {
    writer.write("faber::stdout::println(format_args!(\"{}\", ");
    write_rust_string_literal(text, writer);
    writer.writeln("));");
}

fn write_rust_string_literal(text: &str, writer: &mut CodeWriter) {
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
