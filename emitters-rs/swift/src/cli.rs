//! Swift-owned CLI support emission.
//!
//! Emits a hand-written argv parser, help text, and process exit for the
//! `@ cli` surface selected by [`generate_cli_support`]: the single-command
//! slice plus the static half of subcommand mode (per-command parsers, root
//! plus per-command help, and the dispatcher). The observable contract mirrors
//! the Rust backend (`crates/radix-hir-rust/src/cli.rs`): parse errors print
//! `error: <message>` to stderr and exit 2, `--help`/`-h` print help to stdout
//! and exit 0, `--version` prints the declared version and exits 0, and `--`
//! ends option parsing.
//!
//! The parser is emitted by hand rather than through a Swift library: the
//! behaviour must be identical across targets, and the Rust reference uses a
//! hand-written scan too.
//!
//! Beyond this slice the emitter fails closed with a stable `issue` slug, so a
//! later unit can remove each gate one at a time.

use radix_codegen_shared::cli_ir::{
    CliCommand, CliDefault, CliExit, CliMode, CliOperand, CliOption, CliProgram, CliType,
};
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;

const ISSUE_OPERAND_TYPE: &str = "swift_cli_operand_type_unsupported";
const ISSUE_OPERAND_DEFAULT: &str = "swift_cli_operand_default_unsupported";
const ISSUE_EXIT: &str = "swift_cli_exit_unsupported";

/// A valid feature this crate has not implemented yet.
fn not_yet(issue: &'static str) -> CodegenError {
    CodegenError::not_yet(
        format!("Swift CLI surface is not supported yet: {issue}"),
        vec![DiagnosticArg::new("issue", issue)],
    )
}

/// Validate the single-command surface before any text is emitted, so a
/// rejected program leaves no partial output. Non-scalar option/operand types
/// and expression-valued defaults refuse by name.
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

/// Emit the Swift support code for a CLI program.
///
/// Single-command mode emits parse helpers, help, and one parser returning the
/// entry record. Subcommand mode emits the static half plus the root
/// dispatcher — per-command help and parsers, shared parse helpers, and
/// `faberCliDispatch`; the entry wiring that calls it arrives in the module
/// emitter.
///
/// `record_type` renders the record carrier (the registered `__FaberRecord<n>`
/// struct spelling) for the entry surface, and `command_record_type` the same
/// for a command function's record. `command_function` renders the Swift name
/// of a command's implementing function.
///
/// # Errors
///
/// Returns [`CodegenError`] carrying an `issue` arg for any surface beyond the
/// supported slice.
#[allow(clippy::too_many_arguments)]
pub fn generate_cli_support(
    program: &CliProgram,
    record_type: &str,
    command_record_type: impl FnMut(&CliCommand) -> Option<String>,
    command_function: impl FnMut(&CliCommand) -> String,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    match &program.exit {
        None | Some(CliExit::Fixed(_) | CliExit::Binding(_) | CliExit::Field { .. }) => {}
        Some(CliExit::Unsupported) => return Err(not_yet(ISSUE_EXIT)),
    }
    if program.mode == CliMode::Subcommand {
        return generate_subcommand_cli_support(
            program,
            command_record_type,
            command_function,
            writer,
        );
    }

    let options = options_of(program);
    let operands = operands_of(program);
    validate_cli_bindings(&options, &operands)?;

    emit_parse_error(writer);
    writer.newline();
    emit_parse_helpers(&options, &operands, writer);
    writer.newline();
    emit_version(program, writer);
    emit_help(
        program,
        "faberCliHelp",
        &program.name,
        &options,
        &operands,
        true,
        writer,
    );
    writer.newline();
    emit_parser(
        program,
        "faberCliParseEntry",
        &options,
        &operands,
        record_type,
        writer,
    );
    Ok(())
}

/// Emit the static subcommand surface: shared parse helpers, root plus
/// per-command help, per-command parsers over the words after the command
/// route, and the dispatcher that routes them.
///
/// Validation covers every command before any text is emitted, so a rejected
/// program leaves no partial output.
#[allow(clippy::too_many_arguments)]
fn generate_subcommand_cli_support(
    program: &CliProgram,
    mut command_record_type: impl FnMut(&CliCommand) -> Option<String>,
    command_function: impl FnMut(&CliCommand) -> String,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut all_options: Vec<&CliOption> = Vec::new();
    let mut all_operands: Vec<&CliOperand> = Vec::new();
    for command in &program.commands {
        if command.module_path.is_some() {
            return Err(not_yet("swift_cli_mounted_command_unsupported"));
        }
        let (options, operands) = command_cli_bindings(program, command);
        validate_cli_bindings(&options, &operands)?;
        all_options.extend(options);
        all_operands.extend(operands);
    }

    emit_parse_error(writer);
    writer.newline();
    emit_parse_helpers(&all_options, &all_operands, writer);
    writer.newline();
    emit_version(program, writer);
    let globals = program.global_options.iter().collect::<Vec<_>>();
    emit_help(
        program,
        "faberCliHelp",
        &program.name,
        &globals,
        &program.global_operands.iter().collect::<Vec<_>>(),
        true,
        writer,
    );
    for (index, command) in program.commands.iter().enumerate() {
        writer.newline();
        let (options, operands) = command_cli_bindings(program, command);
        let usage = format!("{} {}", program.name, command.path.join(" "));
        emit_help(
            program,
            &format!("faberCliHelp{}", index + 1),
            &usage,
            &options,
            &operands,
            false,
            writer,
        );
        if let Some(record) = command_record_type(command) {
            writer.newline();
            emit_command_parser(program, index + 1, &options, &operands, &record, writer);
        }
    }
    writer.newline();
    emit_dispatcher(program, command_function, writer);
    Ok(())
}

/// The concrete Swift process-exit policy for a CLI declaration, mirroring the
/// Rust backend's `generate_cli_exit`: a fixed literal writes its number, a
/// binding and a field object resolve their source name to the entry local
/// with that symbol. `Unsupported` is reported earlier, so it emits nothing.
pub(crate) fn generate_cli_exit(
    resolve_entry_local: &dyn Fn(&str) -> Option<String>,
    exit: Option<&CliExit>,
    writer: &mut CodeWriter,
) {
    let value = match exit {
        Some(CliExit::Fixed(code)) => code.to_string(),
        Some(CliExit::Binding(binding)) => {
            resolve_entry_local(binding).unwrap_or_else(|| binding.clone())
        }
        Some(CliExit::Field { object, field }) => format!(
            "{}.{}",
            resolve_entry_local(object).unwrap_or_else(|| object.clone()),
            field
        ),
        Some(CliExit::Unsupported) | None => return,
    };
    writer.write("exit(Int32(truncatingIfNeeded: ");
    writer.write(&value);
    writer.writeln("))");
}

/// Global options first, then command-local ones, so every command parser
/// accepts the globals declared on `@ cli` — as the Rust backend does.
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

/// Global options first, then root-local ones: single-command mode shares one
/// record, exactly as the Rust `generate_cli_support` does.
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

/// The Swift carrier of one CLI value family. A rest capture or a list is a
/// Swift array of the base carrier; a rest `lista` nests one level deeper.
fn cli_value_type(ty: &CliType, rest: bool) -> String {
    let base = match ty {
        CliType::Int | CliType::IntList => "Int",
        CliType::Float => "Double",
        CliType::Bool => "Bool",
        CliType::Text | CliType::TextList => "String",
        CliType::Bytes | CliType::Unknown => "?Unsupported",
    };
    if is_list(ty) || rest {
        format!("[{base}]")
    } else {
        base.to_owned()
    }
}

fn emit_parse_error(writer: &mut CodeWriter) {
    writer.writeln("func faberCliParseError(_ message: String) -> Never {");
    writer.indented(|writer| {
        writer.writeln("fputs(\"error: \\(message)\\n\", stderr)");
        writer.writeln("exit(2)");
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
            "func faberCliParseInteger(_ raw: String, _ role: String, _ binding: String) -> Int {",
        );
        writer.indented(|writer| {
            writer.writeln("var body = Substring(raw)");
            writer.writeln("if body.hasPrefix(\"+\") || body.hasPrefix(\"-\") {");
            writer.indented(|writer| writer.writeln("body = body.dropFirst()"));
            writer.writeln("}");
            writer.writeln(
                "guard !body.isEmpty, body.allSatisfy({ $0.isASCII && $0.isNumber }),\n\
                 \x20     let value = Int(raw) else {",
            );
            writer.indented(|writer| {
                writer.writeln("faberCliParseError(\"invalid signatus value '\\(raw)' for \\(role) '\\(binding)'\")");
            });
            writer.writeln("}");
            writer.writeln("return value");
        });
        writer.writeln("}");
        writer.newline();
    }
    if needs_float {
        writer.writeln(
            "func faberCliParseFloat(_ raw: String, _ role: String, _ binding: String) -> Double {",
        );
        writer.indented(|writer| {
            writer.writeln(
                "guard raw.allSatisfy({ $0.isASCII && ($0.isNumber || $0 == \".\" || $0 == \"e\"\n\
                 \x20       || $0 == \"E\" || $0 == \"+\" || $0 == \"-\") }),\n\
                 \x20     let value = Double(raw) else {",
            );
            writer.indented(|writer| {
                writer.writeln("faberCliParseError(\"invalid fractus value '\\(raw)' for \\(role) '\\(binding)'\")");
            });
            writer.writeln("}");
            writer.writeln("return value");
        });
        writer.writeln("}");
        writer.newline();
    }
    if needs_boolean {
        writer.writeln("func faberCliParseBoolean(_ raw: String) -> Bool {");
        writer.indented(|writer| {
            writer.writeln("if raw == \"true\" {");
            writer.indented(|writer| writer.writeln("return true"));
            writer.writeln("}");
            writer.writeln("if raw == \"false\" {");
            writer.indented(|writer| writer.writeln("return false"));
            writer.writeln("}");
            writer.writeln("return faberCliParseError(\"invalid boolean value '\\(raw)'\")");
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

fn emit_version(program: &CliProgram, writer: &mut CodeWriter) {
    if let Some(version) = &program.version {
        writer.writeln(&format!(
            "func faberCliVersion() {{\n    print({})\n}}",
            write_swift_string(version)
        ));
        writer.newline();
    }
}

/// One help function. Mirrors the Rust backend's wording: usage, description,
/// options, operands, and the builtin footer, with `--version` only at the
/// root. `command_index` 0 names the root; commands are 1-based.
#[allow(clippy::too_many_arguments)]
fn emit_help(
    program: &CliProgram,
    name: &str,
    usage: &str,
    options: &[&CliOption],
    operands: &[&CliOperand],
    root: bool,
    writer: &mut CodeWriter,
) {
    let mut suffix = String::new();
    if !options.is_empty() {
        suffix.push_str(" [OPTIONS]");
    }
    for operand in operands {
        if operand.rest {
            suffix.push_str(" [");
            suffix.push_str(&operand.binding);
            suffix.push_str("...]");
        } else if operand.default.is_some() {
            suffix.push_str(" [");
            suffix.push_str(&operand.binding);
            suffix.push(']');
        } else {
            suffix.push_str(" <");
            suffix.push_str(&operand.binding);
            suffix.push('>');
        }
    }
    writer.writeln(&format!("func {name}() {{"));
    writer.indented(|writer| {
        write_print(writer, &format!("Usage: {usage}{suffix}"));
        if root && let Some(description) = &program.description {
            write_print(writer, "");
            write_print(writer, description);
        }
        if !options.is_empty() {
            write_print(writer, "");
            write_print(writer, "Options:");
            for option in options {
                let description = option.description.as_deref().unwrap_or_default();
                write_print(writer, &padded_label(&option_label(option), description));
            }
        }
        if !operands.is_empty() {
            write_print(writer, "");
            write_print(writer, "Operands:");
            for operand in operands {
                let mut label = operand.binding.clone();
                if operand.rest {
                    label.push_str("...");
                }
                let description = operand.description.as_deref().unwrap_or_default();
                write_print(writer, &padded_label(&label, description));
            }
        }
        write_print(writer, "");
        write_print(writer, "  -h, --help              Print help");
        if root && program.version.is_some() {
            write_print(writer, "      --version           Print version");
        }
    });
    writer.writeln("}");
}

/// The option label help prints: `-v, --verbose <NUMERUS>`.
fn option_label(option: &CliOption) -> String {
    let mut names: Vec<String> = Vec::new();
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

fn value_name(ty: &CliType) -> &'static str {
    match ty {
        CliType::Int | CliType::IntList => "<NUMERUS>",
        CliType::Float => "<FRACTUS>",
        CliType::Bool => "<BIVALENS>",
        CliType::Bytes => "<OCTETI>",
        _ => "<TEXTUS>",
    }
}

/// Rust-side `{:<24}` label padding so help wording matches the Rust backend.
fn padded_label(label: &str, description: &str) -> String {
    let width = label.chars().count();
    let padding = if width < 24 { 24 - width } else { 1 };
    format!("  {label}{}{description}", " ".repeat(padding))
}

fn write_print(writer: &mut CodeWriter, text: &str) {
    writer.write("print(");
    writer.write(&write_swift_string(text));
    writer.writeln(")");
}

/// Quote a decoded Rust string as a Swift string literal.
fn write_swift_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

/// One option's storage declaration inside a parser.
fn storage_declaration(option: &CliOption) -> String {
    let carrier = cli_value_type(&option.ty, false);
    let ty = if option.flag {
        "Bool".to_owned()
    } else if option.default.is_some() {
        // A defaulted option is concrete; its payload type carries it.
        carrier
    } else {
        format!("{carrier}?")
    };
    format!(
        "var __cli_{}: {} = {}",
        option.binding,
        ty,
        initial_value(option)
    )
}

/// The Racket-free initial value of an option's storage.
fn initial_value(option: &CliOption) -> String {
    if let Some(default) = &option.default {
        return match default {
            CliDefault::Text(value) => write_swift_string(value),
            CliDefault::Integer(value) => format!("Int({value})"),
            CliDefault::Float(value) => format!("{value}"),
            CliDefault::Bool(value) => {
                if *value {
                    "true".to_owned()
                } else {
                    "false".to_owned()
                }
            }
            CliDefault::Nil | CliDefault::Expr(_) => "nil".to_owned(),
        };
    }
    if option.flag {
        return "false".to_owned();
    }
    match option.ty {
        CliType::Text => "\"\"".to_owned(),
        CliType::Int => "Int(0)".to_owned(),
        CliType::Float => "0.0".to_owned(),
        CliType::Bool => "false".to_owned(),
        CliType::TextList | CliType::IntList => "[]".to_owned(),
        CliType::Bytes | CliType::Unknown => "nil".to_owned(),
    }
}

/// The parse expression turning one raw word into an option's value.
fn parse_expression(option: &CliOption, raw: &str) -> String {
    match option.ty {
        CliType::Int | CliType::IntList => format!(
            "faberCliParseInteger({raw}, \"option\", {:?})",
            option.binding
        ),
        CliType::Float => format!(
            "faberCliParseFloat({raw}, \"option\", {:?})",
            option.binding
        ),
        CliType::Bool => format!("faberCliParseBoolean({raw})"),
        CliType::Text | CliType::TextList | CliType::Bytes | CliType::Unknown => raw.to_owned(),
    }
}

/// The parse expression turning one raw word into an operand's value.
fn parse_operand_expression(operand: &CliOperand, raw: &str) -> String {
    match operand.ty {
        CliType::Int | CliType::IntList => format!(
            "faberCliParseInteger({raw}, \"operand\", {:?})",
            operand.binding
        ),
        CliType::Float => format!(
            "faberCliParseFloat({raw}, \"operand\", {:?})",
            operand.binding
        ),
        CliType::Bool => format!("faberCliParseBoolean({raw})"),
        CliType::Text | CliType::TextList | CliType::Bytes | CliType::Unknown => raw.to_owned(),
    }
}

/// The single-command parser: a scan loop over the process argv, then operand
/// assignment, then the record construction.
fn emit_parser(
    program: &CliProgram,
    name: &str,
    options: &[&CliOption],
    operands: &[&CliOperand],
    record_type: &str,
    writer: &mut CodeWriter,
) {
    writer.writeln(&format!("func {name}() -> {record_type} {{"));
    writer.indented(|writer| {
        for option in options {
            writer.writeln(&storage_declaration(option));
        }
        emit_operand_declarations(operands, writer);
        writer.writeln("var __cli_positional: [String] = []");
        writer.writeln("var __cli_rest = Array(CommandLine.arguments.dropFirst())");
        emit_scan(program, options, "faberCliHelp", writer);
        emit_operand_assignment(operands, writer);
        // The record struct declares its fields sorted by spelling, so the
        // memberwise initializer takes them in that order.
        let mut arguments: Vec<(String, String)> =
            Vec::with_capacity(options.len() + operands.len());
        for option in options {
            arguments.push((option.binding.clone(), format!("__cli_{}", option.binding)));
        }
        for operand in operands {
            arguments.push((
                operand.binding.clone(),
                format!("__cli_{}", operand.binding),
            ));
        }
        arguments.sort_by(|a, b| a.0.cmp(&b.0));
        writer.writeln(&format!(
            "return {record_type}({})",
            arguments
                .into_iter()
                .map(|(name, value)| format!("{name}: {value}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    });
    writer.writeln("}");
}

/// A per-command parser: globals arrive as parameters (declared on `@ cli` and
/// seeded by the dispatcher), command-local options are initialized here, and
/// the option scan accepts the full binding list so a global option is also
/// accepted inline and overwrites its parameter.
#[allow(clippy::too_many_arguments)]
fn emit_command_parser(
    program: &CliProgram,
    index: usize,
    options: &[&CliOption],
    operands: &[&CliOperand],
    record_type: &str,
    writer: &mut CodeWriter,
) {
    writer.write(&format!("func faberCliParse{index}(_ input: [String]"));
    for option in options.iter().filter(|option| option.global) {
        writer.write(", _ __cli_");
        writer.write(&option.binding);
        writer.write("_in: ");
        writer.write(&cli_value_type(&option.ty, false));
    }
    writer.writeln(&format!(") -> {record_type} {{"));
    writer.indented(|writer| {
        // A global option's parser storage is a mutable local seeded from the
        // dispatcher's value: Swift parameters are immutable.
        for option in options.iter().filter(|option| option.global) {
            writer.writeln(&format!(
                "var __cli_{} = __cli_{}_in",
                option.binding, option.binding
            ));
        }
        for option in options.iter().filter(|option| !option.global) {
            writer.writeln(&storage_declaration(option));
        }
        emit_operand_declarations(operands, writer);
        writer.writeln("var __cli_positional: [String] = []");
        writer.writeln("var __cli_rest = input");
        let help_name = format!("faberCliHelp{index}");
        emit_scan(program, options, &help_name, writer);
        emit_operand_assignment(operands, writer);
        // The record struct declares its fields sorted by spelling, so the
        // memberwise initializer takes them in that order.
        let mut arguments: Vec<(String, String)> =
            Vec::with_capacity(options.len() + operands.len());
        for option in options {
            arguments.push((option.binding.clone(), format!("__cli_{}", option.binding)));
        }
        for operand in operands {
            arguments.push((
                operand.binding.clone(),
                format!("__cli_{}", operand.binding),
            ));
        }
        arguments.sort_by(|a, b| a.0.cmp(&b.0));
        writer.writeln(&format!(
            "return {record_type}({})",
            arguments
                .into_iter()
                .map(|(name, value)| format!("{name}: {value}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    });
    writer.writeln("}");
}

/// The shared option scan loop: `--` ends option parsing, `--help`/`-h` print
/// help and exit 0, `--version` (root only) prints the version and exits 0,
/// long and short options match and store, and positional words collect.
fn emit_scan(
    program: &CliProgram,
    options: &[&CliOption],
    help_name: &str,
    writer: &mut CodeWriter,
) {
    writer.writeln("while let arg = __cli_rest.first {");
    writer.indented(|writer| {
        writer.writeln("if arg == \"--\" {");
        writer.indented(|writer| {
            writer.writeln("__cli_positional.append(contentsOf: __cli_rest.dropFirst())");
            writer.writeln("__cli_rest = []");
            writer.writeln("continue");
        });
        writer.writeln("}");
        writer.writeln("if arg == \"--help\" || arg == \"-h\" {");
        writer.indented(|writer| {
            writer.writeln(&format!("{help_name}()"));
            writer.writeln("exit(0)");
        });
        writer.writeln("}");
        if program.version.is_some() && help_name == "faberCliHelp" {
            writer.writeln("if arg == \"--version\" {");
            writer.indented(|writer| {
                writer.writeln("faberCliVersion()");
                writer.writeln("exit(0)");
            });
            writer.writeln("}");
        }
        writer.writeln("if arg.hasPrefix(\"--\") {");
        writer.indented(|writer| emit_option_branch("--", options, writer));
        writer.writeln("}");
        writer.writeln("if arg.count > 1 && arg.hasPrefix(\"-\") {");
        writer.indented(|writer| emit_option_branch("-", options, writer));
        writer.writeln("}");
        writer.writeln("__cli_positional.append(arg)");
        writer.writeln("__cli_rest.removeFirst()");
    });
    writer.writeln("}");
}

/// One option-matching branch (`--` long or `-` short): split an inline
/// `=value`, match the fields with a matching option word, parse, and store.
fn emit_option_branch(prefix: &str, options: &[&CliOption], writer: &mut CodeWriter) {
    writer.writeln("let __cli_eq = arg.firstIndex(of: \"=\")");
    writer.writeln("let __cli_name: String");
    writer.writeln("let __cli_inline: String?");
    writer.writeln("if let __cli_eq {");
    writer.indented(|writer| {
        writer.writeln("__cli_name = String(arg[arg.startIndex..<__cli_eq])");
        writer.writeln("__cli_inline = String(arg[arg.index(after: __cli_eq)...])");
    });
    writer.writeln("} else {");
    writer.indented(|writer| {
        writer.writeln("__cli_name = arg");
        writer.writeln("__cli_inline = nil");
    });
    writer.writeln("}");
    for option in options {
        // The `--` branch matches long spellings; the `-` branch matches
        // short ones, so an option carrying both never matches itself twice.
        let expected = if prefix == "--" {
            option.long.as_deref()
        } else {
            option.short.as_deref()
        };
        let Some(expected) = expected else {
            continue;
        };
        writer.writeln(&format!(
            "if __cli_name == {} {{",
            write_swift_string(&format!("{prefix}{expected}"))
        ));
        writer.indented(|writer| {
            if option.flag {
                writer.writeln(&format!("__cli_{} = true", option.binding));
                writer.writeln("__cli_rest.removeFirst()");
                writer.writeln("continue");
                return;
            }
            writer.writeln("let __cli_raw: String");
            writer.writeln("if let __cli_inline {");
            writer.indented(|writer| writer.writeln("__cli_raw = __cli_inline"));
            writer.writeln("} else {");
            writer.indented(|writer| {
                writer.writeln("__cli_rest.removeFirst()");
                writer.writeln("guard let next = __cli_rest.first else {");
                writer.indented(|writer| {
                    writer.writeln("faberCliParseError(\"missing value for \\(arg)\")");
                });
                writer.writeln("}");
                writer.writeln("__cli_raw = next");
            });
            writer.writeln("}");
            let store = |writer: &mut CodeWriter, raw: &str| {
                if is_list(&option.ty) {
                    writer.writeln(&format!(
                        "if __cli_{} == nil {{ __cli_{} = [] }}",
                        option.binding, option.binding
                    ));
                    writer.writeln(&format!(
                        "__cli_{}?.append({})",
                        option.binding,
                        parse_expression(option, raw)
                    ));
                } else {
                    writer.writeln(&format!(
                        "__cli_{} = {}",
                        option.binding,
                        parse_expression(option, raw)
                    ));
                }
            };
            store(writer, "__cli_raw");
            writer.writeln("__cli_rest.removeFirst()");
            writer.writeln("continue");
        });
        writer.writeln("}");
    }
    writer.writeln("faberCliParseError(\"unknown option '\\(arg)'\")");
}

/// Operand assignment: fail-fast positional consumption. Optionality and
/// defaults are reflected in storage before assignment; after assignment the
/// command receives concrete fields. A rest operand maps every remaining
/// positional; leftover positionals refuse as unexpected.
fn emit_operand_assignment(operands: &[&CliOperand], writer: &mut CodeWriter) {
    writer.writeln("var __cli_position = 0");
    let has_rest = operands.iter().any(|operand| operand.rest);
    for operand in operands {
        let storage = format!("__cli_{}", operand.binding);
        if operand.rest {
            let value = match &operand.ty {
                CliType::Text => "__cli_positional[__cli_position...]".to_owned(),
                _ => format!(
                    "__cli_positional[__cli_position...].map {{ {} }}",
                    parse_operand_expression(operand, "$0")
                ),
            };
            writer.writeln(&format!("{storage} = Array({value})"));
            writer.writeln("__cli_position = __cli_positional.count");
            continue;
        }
        let take = |writer: &mut CodeWriter| {
            writer.writeln(&format!(
                "{storage} = {}",
                parse_operand_expression(operand, "__cli_positional[__cli_position]")
            ));
            writer.writeln("__cli_position += 1");
        };
        writer.writeln("if __cli_position < __cli_positional.count {");
        writer.indented(|writer| take(writer));
        writer.writeln("} else {");
        writer.indented(|writer| {
            if let Some(default) = &operand.default {
                let literal = if is_list(&operand.ty) {
                    format!("[{}]", default_literal(default))
                } else {
                    default_literal(default)
                };
                writer.writeln(&format!("{storage} = {literal}"));
            } else {
                writer.writeln(&format!(
                    "faberCliParseError(\"missing operand '{}'\")",
                    operand.binding
                ));
            }
        });
        writer.writeln("}");
    }
    if !has_rest {
        writer.writeln("if __cli_position < __cli_positional.count {");
        writer.indented(|writer| {
            writer.writeln(
                "faberCliParseError(\"unexpected operand '\\(__cli_positional[__cli_position])'\")",
            );
        });
        writer.writeln("}");
    }
}

/// Zero-initialized storage for every operand, declared before the scan.
fn emit_operand_declarations(operands: &[&CliOperand], writer: &mut CodeWriter) {
    for operand in operands {
        let ty = if operand.rest || is_list(&operand.ty) {
            let element = match operand.ty {
                CliType::Int | CliType::IntList => "Int",
                CliType::Float => "Double",
                CliType::Bool => "Bool",
                _ => "String",
            };
            format!("[{element}]")
        } else {
            match operand.ty {
                CliType::Int => "Int",
                CliType::Float => "Double",
                CliType::Bool => "Bool",
                _ => "String",
            }
            .to_owned()
        };
        writer.writeln(&format!("var __cli_{}: {ty}", operand.binding));
    }
}

/// The Racket-free literal of a default value in Swift source.
fn default_literal(default: &CliDefault) -> String {
    match default {
        CliDefault::Text(value) => write_swift_string(value),
        CliDefault::Integer(value) => format!("Int({value})"),
        CliDefault::Float(value) => format!("{value}"),
        CliDefault::Bool(value) => {
            if *value {
                "true".to_owned()
            } else {
                "false".to_owned()
            }
        }
        CliDefault::Nil | CliDefault::Expr(_) => "nil".to_owned(),
    }
}

/// The dispatcher: scan global options until the first command word, then
/// route the collected words to the longest matching path or alias, parse that
/// command's arguments, and call it. Ported from the Rust backend's
/// dispatcher: an absent command prints help and exits 2; an unknown command
/// prints `error: unknown command '<first>'` to stderr, then help, then exits
/// 2; a dispatched command ends the process with 0.
fn emit_dispatcher(
    program: &CliProgram,
    mut command_function: impl FnMut(&CliCommand) -> String,
    writer: &mut CodeWriter,
) {
    // Longest paths win so nested commands are tested before their prefixes.
    let mut commands: Vec<&CliCommand> = program.commands.iter().collect();
    commands.sort_by_key(|command| std::cmp::Reverse(command.path.len()));
    writer.writeln("func faberCliDispatch() -> Never {");
    writer.indented(|writer| {
        for option in &program.global_options {
            writer.writeln(&storage_declaration(option));
        }
        writer.writeln("var __cli_rest = Array(CommandLine.arguments.dropFirst())");
        writer.writeln("var __cli_words: [String] = []");
        writer.writeln("while !__cli_rest.isEmpty && __cli_words.isEmpty {");
        writer.indented(|writer| {
            writer.writeln("let arg = __cli_rest.removeFirst()");
            writer.writeln("if arg == \"--help\" || arg == \"-h\" {");
            writer.indented(|writer| {
                writer.writeln("faberCliHelp()");
                writer.writeln("exit(0)");
            });
            writer.writeln("}");
            if program.version.is_some() {
                writer.writeln("if arg == \"--version\" {");
                writer.indented(|writer| {
                    writer.writeln("faberCliVersion()");
                    writer.writeln("exit(0)");
                });
                writer.writeln("}");
            }
            writer.writeln("if arg.hasPrefix(\"--\") {");
            writer.indented(|writer| {
                emit_option_branch(
                    "--",
                    &program.global_options.iter().collect::<Vec<_>>(),
                    writer,
                );
            });
            writer.writeln("}");
            writer.writeln("if arg.count > 1 && arg.hasPrefix(\"-\") {");
            writer.indented(|writer| {
                emit_option_branch(
                    "-",
                    &program.global_options.iter().collect::<Vec<_>>(),
                    writer,
                );
            });
            writer.writeln("}");
            writer.writeln("__cli_words = [arg] + __cli_rest");
            writer.writeln("__cli_rest = []");
        });
        writer.writeln("}");
        writer.writeln("if __cli_words.isEmpty {");
        writer.indented(|writer| {
            writer.writeln("faberCliHelp()");
            writer.writeln("exit(2)");
        });
        writer.writeln("}");
        for command in &commands {
            let mut paths = vec![command.path.clone()];
            for alias in &command.aliases {
                paths.push(
                    alias
                        .split('/')
                        .filter(|part| !part.is_empty())
                        .map(str::to_owned)
                        .collect(),
                );
            }
            for path in paths {
                let parts: Vec<String> = path.iter().map(|part| write_swift_string(part)).collect();
                writer.writeln(&format!(
                    "if __cli_words.count >= {} && {} {{",
                    path.len(),
                    parts
                        .iter()
                        .enumerate()
                        .map(|(index, part)| format!("__cli_words[{index}] == {part}"))
                        .collect::<Vec<_>>()
                        .join(" && ")
                ));
                writer.indented(|writer| {
                    let name = command_function(command);
                    if command.args_binding.is_some() {
                        let mut parse_arguments =
                            format!("Array(__cli_words.dropFirst({}))", path.len());
                        for option in &program.global_options {
                            parse_arguments.push_str(", __cli_");
                            parse_arguments.push_str(&option.binding);
                        }
                        writer.writeln(&format!(
                            "let __cli_args = faberCliParse{}({})",
                            command_index(program, command),
                            parse_arguments
                        ));
                        // The call carries the command's `argumenta` label,
                        // exactly as the signature binds it.
                        writer.writeln(&format!(
                            "{name}({}: __cli_args)",
                            command.args_binding.as_deref().unwrap_or("args")
                        ));
                    } else {
                        writer.writeln(&format!("{name}()"));
                    }
                    writer.writeln("exit(0)");
                });
                writer.writeln("}");
            }
        }
        writer.writeln("fputs(\"error: unknown command '\\(__cli_words[0])'\\n\", stderr)");
        writer.writeln("faberCliHelp()");
        writer.writeln("exit(2)");
    });
    writer.writeln("}");
}

/// A command's 1-based parser index, matching the help names.
fn command_index(program: &CliProgram, command: &CliCommand) -> usize {
    program
        .commands
        .iter()
        .position(|candidate| candidate.function == command.function)
        .map_or(1, |position| position + 1)
}
