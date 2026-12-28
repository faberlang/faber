//! Go CLI source assembly around the ordinary HIR emitter.
//!
//! Input is one analyzed HIR module, its configured `GoCodegen` context, and the
//! matching normalized `CliProgram`. `cli_contract` owns shape qualification;
//! semantic analysis owns binding/type consistency. This file writes argument
//! records, help, argv parsers, and either entry-body glue or command dispatch,
//! then combines them with declarations and demanded runtime helpers/imports.
//! This is a separate assembly route, not a call to ordinary module generation:
//! command record names must be registered before HIR item emission, and helper
//! demand is collected afterward because HIR emission records runtime references.
//!
//! Qualification is repeated at the boundary so direct callers cannot bypass it.
//! Rejected metadata, item/statement errors, and deferred name errors return
//! `CodegenError` without returning partial text. Qualification does not prove
//! every parser combination yields valid Go. Command paths and bindings are
//! assumed normalized; generated-name collisions are not checked here. Concatenated
//! global/local operand lists must have at most one final rest operand; neither
//! this assembler nor shape qualification enforces that combined-list invariant.
//!
//! Emission only mutates emitter-local naming/temporary state and text buffers.
//! It does not read argv, print help, or exit the compiler process: those effects
//! belong to the generated program. Generated parse failures exit 2; help/version
//! exit 0. Single-command glue honors a fixed root exit; command dispatch exits
//! 0 after its handler and does not apply that root exit. `go/mod.rs` wraps the
//! returned source, and the product layer owns files and Go toolchain execution.

use super::capitalize;
use super::cli_contract::{GoCliQualification, qualify_go_cli};
use super::{GoCodegen, emit_go_import_block, prepend_runtime_helpers_from_needs};
use crate::cli::{
    CliCommand, CliDefault, CliExit, CliMode, CliOperand, CliOption, CliProgram, CliType,
};
use crate::hir::HirModule;
use radix_codegen_shared::names::{BindingKind, prefixed_binding_name};
use radix_codegen_shared::{CodeWriter, CodegenError};

// Parser-shape tests stay local to the assembly code; they do not all compile Go.

/// Qualify CLI metadata and assemble owned Go source using the supplied context.
///
/// The context's HIR/arenas and `program` must describe the same analyzed unit.
/// Qualification chooses single-command or subcommand assembly; absence of an HIR
/// entry suppresses generated `main` but not parser/declaration emission. Command
/// mode registers argument-record types in the context before emitting handlers.
/// The returned string owns a `package main` file, not a compiled artifact.
///
/// # Errors
///
/// Returns `go_cli_missing_program` for `NotCli`, or the first rejection's issue
/// plus all rejection surfaces. Immediate or deferred emitter errors propagate;
/// no partial source is returned. Context registrations and other emission state
/// are not transactionally rolled back on failure.
pub fn generate_cli_program(
    codegen: &GoCodegen<'_>,
    hir: &HirModule,
    program: &CliProgram,
) -> Result<String, CodegenError> {
    match qualify_go_cli(Some(program)) {
        GoCliQualification::SupportedNarrow { fixed_exit, .. } => {
            if program.mode == CliMode::Subcommand {
                emit_subcommand(codegen, hir, program)
            } else {
                emit_supported_narrow(codegen, hir, program, fixed_exit)
            }
        }
        GoCliQualification::NotCli => Err(CodegenError {
            message: "Go CLI emission requires a CLI program".to_owned(),
            args: vec![crate::diagnostics::DiagnosticArg::new(
                "issue",
                "go_cli_missing_program",
            )],
        }),
        GoCliQualification::Rejected(rejections) => {
            let first = rejections.first().map_or("go_cli_unsupported", |r| r.issue);
            let surfaces = rejections
                .iter()
                .map(|r| format!("{} ({})", r.issue, r.surface))
                .collect::<Vec<_>>()
                .join("; ");
            Err(CodegenError {
                message: format!("Go CLI surface rejected: {surfaces}"),
                args: vec![
                    crate::diagnostics::DiagnosticArg::new("issue", first),
                    crate::diagnostics::DiagnosticArg::new("surface", surfaces),
                ],
            })
        }
    }
}

/// Assemble a single-command parser and inline the HIR entry statements into `main`.
/// Globals precede root bindings in record/parser order. `fixed_exit == None` adds
/// no explicit exit unless the program itself carries a literal root status.
/// Requires prior qualification; propagates statement/item/deferred errors.
fn emit_supported_narrow(
    codegen: &GoCodegen<'_>,
    hir: &HirModule,
    program: &CliProgram,
    fixed_exit: Option<i64>,
) -> Result<String, CodegenError> {
    let operands = program
        .global_operands
        .iter()
        .chain(program.operands.iter())
        .collect::<Vec<_>>();
    let options = program
        .global_options
        .iter()
        .chain(program.options.iter())
        .collect::<Vec<_>>();

    let mut body = CodeWriter::new();
    emit_args_struct(&operands, &options, &mut body);
    body.newline();
    emit_parse_error(&mut body);
    body.newline();
    emit_help(program, &operands, &options, &mut body);
    body.newline();
    emit_parser(program, &operands, &options, &mut body);
    body.newline();

    for item in &hir.items {
        codegen.generate_item(item, &mut body)?;
        body.newline();
    }

    if let Some(entry) = &hir.entry {
        codegen.generate_frame_runtime(hir, &mut body)?;

        body.writeln("func main() {");
        let mut block_result = Ok(());
        let previous_temps = codegen.begin_block_temp_scope(entry);
        body.indented(|w| {
            // The parser record replaces the synthetic HIR argument local. Both
            // must use the same prefixed spelling so body references still resolve.
            let local = prefixed_binding_name(BindingKind::Local, program.entry_args.as_str());
            w.write(&local);
            w.writeln(" := parseCliArgsOrExit()");
            // Go rejects unused locals; body may ignore CLI args (true/false style).
            w.write("_ = ");
            w.writeln(&local);
            // Skip the synthetic `argumenta` local if present; args come from the parser.
            for stmt in &entry.statements {
                if is_cli_args_local(codegen, stmt, &program.entry_args) {
                    continue;
                }
                if let Err(err) = crate::stmt::generate_stmt(codegen, stmt, w, None) {
                    block_result = Err(err);
                    return;
                }
            }
            if let Some(code) = fixed_exit.or(match &program.exit {
                Some(CliExit::Fixed(code)) => Some(*code),
                _ => None,
            }) {
                w.write("os.Exit(");
                w.write(&code.to_string());
                w.writeln(")");
            }
        });
        // The closure cannot return through this function, so restore the outer
        // scope before propagating a statement error captured inside it.
        codegen.end_temp_scope(previous_temps);
        block_result?;
        body.writeln("}");
    }

    // Item and expression helpers can defer missing-name errors. Since this path
    // bypasses the ordinary module assembler, it must drain them before returning
    // source rather than leaking placeholder names as a successful artifact.
    if let Some(err) = codegen.take_deferred_error() {
        return Err(err);
    }

    let body = body.finish();
    let mut needs = crate::collect_go_needs(codegen, hir);
    // Parser/help/exit glue adds package demand beyond that discovered in the HIR.
    needs.record_cli_runtime_imports();
    // The HIR pass handles imports demanded by emitted items and statements.
    // CLI parser demand comes from the normalized bindings, not rendered text:
    // help strings and defaults can contain package-looking substrings.
    if cli_parser_uses_strconv(program) {
        needs.require_import("strconv");
    }
    let body = prepend_runtime_helpers_from_needs(&body, &needs);

    let mut w = CodeWriter::new();
    w.writeln("// Code generated by faber. DO NOT EDIT.");
    w.newline();
    w.writeln("package main");
    emit_go_import_block(needs.imports(), &codegen.target_import_lines(), &mut w);
    w.newline();
    w.write(&body);
    Ok(w.finish())
}

/// Whether the generated CLI parsers use numeric conversion helpers.
///
/// Import demand follows the same surfaces the parser emitters consume. Looking
/// for package-like text in generated Go is unsafe because help/default strings
/// may contain the same spelling without referring to a Go package.
fn cli_parser_uses_strconv(program: &CliProgram) -> bool {
    fn option_uses_strconv(option: &CliOption) -> bool {
        matches!(option.ty, CliType::Int | CliType::Float | CliType::IntList)
    }

    fn operand_uses_strconv(operand: &CliOperand) -> bool {
        matches!(operand.ty, CliType::Int | CliType::Float)
            || (operand.rest && operand.ty == CliType::IntList)
    }

    match program.mode {
        CliMode::SingleCommand => {
            program
                .global_options
                .iter()
                .chain(&program.options)
                .any(option_uses_strconv)
                || program
                    .global_operands
                    .iter()
                    .chain(&program.operands)
                    .any(operand_uses_strconv)
        }
        CliMode::Subcommand => {
            program.global_options.iter().any(option_uses_strconv)
                || program.commands.iter().any(|command| {
                    program
                        .global_options
                        .iter()
                        .chain(&command.options)
                        .any(option_uses_strconv)
                        || program
                            .global_operands
                            .iter()
                            .chain(&command.operands)
                            .any(operand_uses_strconv)
                })
        }
        CliMode::NotCli => false,
    }
}

/// Split a command segment at non-ASCII-alphanumeric boundaries for generated names.
/// This is separate from argv matching, which retains the original route segments.
/// Non-ASCII-only segments contribute no words, unlike the argv spelling itself.
fn command_path_words(part: &str) -> impl Iterator<Item = &str> {
    part.split(|ch: char| !ch.is_ascii_alphanumeric())
        .filter(|part| !part.is_empty())
}

/// Concatenate capitalized path words, using `Command` for an empty result.
/// This spelling is not injective; normalized command paths alone do not prevent
/// two commands from producing the same Go suffix.
fn command_suffix(command: &CliCommand) -> String {
    let suffix = command
        .path
        .iter()
        .flat_map(|part| command_path_words(part))
        .map(|word| {
            let mut chars = word.chars();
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

/// Argument-record name shared by handler signature registration and its parser.
/// Depends on the canonical path, not aliases, so every route to one handler uses
/// the same record. Caller normalization does not guarantee suffix uniqueness.
fn command_args_struct_name(command: &CliCommand) -> String {
    format!("CliArgs{}", command_suffix(command))
}

/// Borrow globals followed by this command's own bindings, preserving each order.
/// Root-local options/operands are not part of a command's argument record.
/// The caller must have marked global options with `global == true`; the generated
/// command parser uses that flag, rather than slice membership, to copy root values.
fn command_bindings<'a>(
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

/// Assemble per-command records/parsers and a root dispatcher instead of entry statements.
///
/// Register record names before emitting HIR items so command function signatures
/// use the same types as dispatcher calls. Globals parsed before the command are
/// copied into its record, and matching global options may occur again afterward.
/// Root fixed-exit metadata is not applied on this path, and the root HIR entry
/// statements are not emitted. Its presence only enables frame-runtime and `main`
/// emission. Item/runtime/deferred errors propagate; earlier context registrations
/// are not rolled back.
fn emit_subcommand(
    codegen: &GoCodegen<'_>,
    hir: &HirModule,
    program: &CliProgram,
) -> Result<String, CodegenError> {
    // Handler declarations are emitted later and need their record identities now.
    for command in &program.commands {
        codegen
            .set_cli_command_args_type(command.function_symbol, command_args_struct_name(command));
    }
    let globals = program.global_options.iter().collect::<Vec<_>>();

    let mut body = CodeWriter::new();
    emit_globals_struct(&globals, &mut body);
    body.newline();
    for command in &program.commands {
        let (options, operands) = command_bindings(program, command);
        emit_named_args_struct(
            &command_args_struct_name(command),
            &operands,
            &options,
            &mut body,
        );
        body.newline();
    }
    emit_parse_error(&mut body);
    body.newline();
    emit_root_help(program, &mut body);
    body.newline();
    for command in &program.commands {
        let (options, operands) = command_bindings(program, command);
        emit_command_help(program, command, &options, &operands, &mut body);
        body.newline();
        let suffix = command_suffix(command);
        let shape = ParserShape {
            signature: format!("parseCliArgs{suffix}(rawArgs []string, globals cliGlobals)"),
            struct_name: command_args_struct_name(command),
            from_os_args: false,
            help_fn: format!("printCliHelp{suffix}"),
            version: None,
        };
        emit_parser_fn(&shape, &operands, &options, &mut body);
        body.newline();
    }
    emit_dispatcher(codegen, program, &mut body);
    body.newline();

    for item in &hir.items {
        codegen.generate_item(item, &mut body)?;
        body.newline();
    }
    if hir.entry.is_some() {
        codegen.generate_frame_runtime(hir, &mut body)?;
        body.writeln("func main() {");
        body.indented(|w| w.writeln("dispatchCliOrExit()"));
        body.writeln("}");
    }

    if let Some(err) = codegen.take_deferred_error() {
        return Err(err);
    }
    let body = body.finish();
    let mut needs = crate::collect_go_needs(codegen, hir);
    needs.record_cli_runtime_imports();
    if cli_parser_uses_strconv(program) {
        needs.require_import("strconv");
    }
    let body = prepend_runtime_helpers_from_needs(&body, &needs);

    let mut w = CodeWriter::new();
    w.writeln("// Code generated by faber. DO NOT EDIT.");
    w.newline();
    w.writeln("package main");
    emit_go_import_block(needs.imports(), &codegen.target_import_lines(), &mut w);
    w.newline();
    w.write(&body);
    Ok(w.finish())
}

/// Record only global options so root parsing can carry their values into commands.
fn emit_globals_struct(globals: &[&CliOption], w: &mut CodeWriter) {
    w.writeln("type cliGlobals struct {");
    w.indented(|w| {
        for option in globals {
            w.write(&capitalize(&option.binding));
            w.write(" ");
            w.writeln(go_option_type(option));
        }
    });
    w.writeln("}");
}

/// Render root usage, global options, command paths/aliases, and help/version hints.
/// Text is supplied by the normalized model; the surrounding labels are fixed English.
fn emit_root_help(program: &CliProgram, w: &mut CodeWriter) {
    let mut lines = vec![format!("Usage: {} [OPTIONS] <COMMAND>", program.name)];
    if let Some(description) = &program.description {
        lines.push(String::new());
        lines.push(description.clone());
    }
    lines.extend(option_help_lines(
        "Global Options:",
        program.global_options.iter(),
    ));
    lines.push(String::new());
    lines.push("Commands:".to_owned());
    for command in &program.commands {
        let aliases = if command.aliases.is_empty() {
            String::new()
        } else {
            format!(" (alias: {})", command.aliases.join(", "))
        };
        lines.push(format!(
            "  {:<24}{}{}",
            command.path.join(" "),
            command.description.as_deref().unwrap_or(""),
            aliases
        ));
    }
    lines.extend(help_footer_lines(program.version.is_some()));
    emit_help_fn("printCliHelp", &lines, w);
}

/// Render command usage with globals plus local bindings; omit the root version hint.
fn emit_command_help(
    program: &CliProgram,
    command: &CliCommand,
    options: &[&CliOption],
    operands: &[&CliOperand],
    w: &mut CodeWriter,
) {
    let mut lines = vec![format!(
        "Usage: {} {}{}",
        program.name,
        command.path.join(" "),
        usage_suffix(options, operands)
    )];
    if let Some(description) = &command.description {
        lines.push(String::new());
        lines.push(description.clone());
    }
    lines.extend(option_help_lines("Options:", options.iter().copied()));
    lines.extend(operand_help_lines(operands));
    lines.extend(help_footer_lines(false));
    emit_help_fn(
        &format!("printCliHelp{}", command_suffix(command)),
        &lines,
        w,
    );
}

/// Emit root global-option parsing followed by ordered command/alias matching.
///
/// Parsing stops at the first non-option token. Commands are tried by descending
/// canonical path length, with each command's aliases immediately after its path;
/// aliases are not independently sorted by length. Equal-length canonical paths
/// retain model order. This root scanner does not handle the positional parser's
/// `--` separator; it only accepts global options before the command. Missing or
/// unknown commands print root help and exit 2. Successful handlers are followed
/// by exit 0, regardless of the root fixed-exit metadata.
fn emit_dispatcher(codegen: &GoCodegen<'_>, program: &CliProgram, w: &mut CodeWriter) {
    w.writeln("func dispatchCliOrExit() {");
    w.indented(|w| {
        w.writeln("globals := cliGlobals{}");
        for option in &program.global_options {
            if let Some(value) = go_option_default(option) {
                w.writeln(&format!(
                    "globals.{} = {value}",
                    capitalize(&option.binding)
                ));
            }
        }
        w.writeln("rawArgs := os.Args[1:]");
        w.writeln("commandParts := []string{}");
        w.writeln("for i := 0; i < len(rawArgs); i++ {");
        w.indented(|w| {
            w.writeln("arg := rawArgs[i]");
            w.writeln("if arg == \"--help\" || arg == \"-h\" {");
            w.indented(|w| {
                w.writeln("printCliHelp()");
                w.writeln("os.Exit(0)");
            });
            w.writeln("}");
            if let Some(version) = &program.version {
                w.writeln("if arg == \"--version\" {");
                w.indented(|w| {
                    println_line(w, version);
                    w.writeln("os.Exit(0)");
                });
                w.writeln("}");
            }
            let globals = program.global_options.iter().collect::<Vec<_>>();
            emit_option_arms(&globals, "globals", w);
            w.writeln("commandParts = append(commandParts, rawArgs[i:]...)");
            w.writeln("break");
        });
        w.writeln("}");
        w.writeln("if len(commandParts) == 0 {");
        w.indented(|w| {
            w.writeln("printCliHelp()");
            w.writeln("os.Exit(2)");
        });
        w.writeln("}");
        // Canonical nested commands must precede their prefixes. Aliases remain
        // attached to their command, so this does not globally order alias lengths.
        let mut commands = program.commands.iter().collect::<Vec<_>>();
        commands.sort_by_key(|command| std::cmp::Reverse(command.path.len()));
        for command in commands {
            let path: Vec<&str> = command.path.iter().map(String::as_str).collect();
            emit_dispatch_arm(codegen, command, &path, w);
            for alias in &command.aliases {
                let parts: Vec<&str> = alias.split('/').filter(|part| !part.is_empty()).collect();
                emit_dispatch_arm(codegen, command, &parts, w);
            }
        }
        w.writeln("fmt.Fprintln(os.Stderr, \"error: unknown command '\"+commandParts[0]+\"'\")");
        w.writeln("printCliHelp()");
        w.writeln("os.Exit(2)");
    });
    w.writeln("}");
}

/// Emit one exact path-prefix test and parse the remaining argv for its handler.
/// `parts` must be a nonempty normalized command or alias path. Matching consumes
/// that prefix only; the selected parser decides whether the suffix is valid.
/// Even a handler without an argument binding still runs its parser so malformed
/// operands cannot be ignored. Function lookup can defer a missing-name error;
/// enclosing assembly must drain it before returning source.
fn emit_dispatch_arm(
    codegen: &GoCodegen<'_>,
    command: &CliCommand,
    parts: &[&str],
    w: &mut CodeWriter,
) {
    use std::fmt::Write as _;

    let mut condition = format!("len(commandParts) >= {}", parts.len());
    for (index, part) in parts.iter().enumerate() {
        write!(
            condition,
            " && commandParts[{index}] == {}",
            go_string_literal(part)
        )
        .ok();
    }
    w.writeln(&format!("if {condition} {{"));
    w.indented(|w| {
        let function = codegen.function_go_name(command.function_symbol);
        let parse = format!(
            "parseCliArgs{}(commandParts[{}:], globals)",
            command_suffix(command),
            parts.len()
        );
        if command.args_binding.is_some() {
            w.writeln(&format!("{function}({parse})"));
        } else {
            // A handler ignoring its record must not bypass argv validation.
            w.writeln(&format!("_ = {parse}"));
            w.writeln(&format!("{function}()"));
        }
        w.writeln("os.Exit(0)");
    });
    w.writeln("}");
}

/// Use the conventional single-command record name expected by entry glue.
fn emit_args_struct(operands: &[&CliOperand], options: &[&CliOption], w: &mut CodeWriter) {
    emit_named_args_struct("CliArgs", operands, options, w);
}

/// Emit exported option fields before operand fields in model order.
/// Uppercasing bindings can merge distinct source names or expand Unicode; this
/// helper does not sanitize the resulting identifier or reserve it in a name catalog.
/// It assumes qualification and collision-free field spellings at its call sites.
fn emit_named_args_struct(
    name: &str,
    operands: &[&CliOperand],
    options: &[&CliOption],
    w: &mut CodeWriter,
) {
    w.writeln(&format!("type {name} struct {{"));
    w.indented(|w| {
        for option in options {
            w.write(&capitalize(&option.binding));
            w.write(" ");
            w.writeln(go_option_type(option));
        }
        for operand in operands {
            w.write(&capitalize(&operand.binding));
            w.write(" ");
            w.writeln(go_operand_type(operand));
        }
    });
    w.writeln("}");
}

/// Map a qualified option to its Go storage form, preserving absence for no-default values.
/// Flags use zero-value `bool`; defaulted scalars store values directly. Lists use
/// pointers to slices so no occurrence stays nil rather than looking like an empty list.
fn go_option_type(option: &CliOption) -> &'static str {
    match (&option.ty, option.flag) {
        (_, true) => "bool",
        (CliType::Int, false) if option.default.is_some() => "int",
        (CliType::Float, false) if option.default.is_some() => "float64",
        // No-default value options are the optional form: a nil-able pointer.
        (CliType::Int, false) => "*int",
        (CliType::Float, false) => "*float64",
        // A list option accumulates repeat occurrences into a pointed slice.
        (CliType::TextList, false) => "*[]string",
        (CliType::IntList, false) => "*[]int",
        (CliType::Text, false) if option.default.is_some() => "string",
        _ => "*string",
    }
}

/// Storage type for a qualified positional; `rest` changes a scalar to a slice.
/// The fallback is text-rest storage, relying on the qualifier to exclude other types.
/// CLI integers use the host-sized Go `int`, not a fixed-width storage declaration.
fn go_operand_type(operand: &CliOperand) -> &'static str {
    match (&operand.ty, operand.rest) {
        (CliType::Text, false) => "string",
        (CliType::Int, true) => "[]int",
        (CliType::Int, false) => "int",
        (CliType::Float, false) => "float64",
        (CliType::Float, true) => "[]float64",
        _ => "[]string",
    }
}

/// Generate the runtime failure helper: an English stderr prefix and status 2.
/// This writes source only; it does not emit a compiler diagnostic or terminate Rust.
fn emit_parse_error(w: &mut CodeWriter) {
    w.writeln("func cliParseError(message string) {");
    w.indented(|w| {
        w.writeln("fmt.Fprintln(os.Stderr, \"error:\", message)");
        w.writeln("os.Exit(2)");
    });
    w.writeln("}");
}

/// One `fmt.Println` of `text` as a Go string literal.
fn println_line(w: &mut CodeWriter, text: &str) {
    w.write("fmt.Println(");
    w.write(&go_string_literal(text));
    w.writeln(")");
}

/// Escape decoded text as a Go interpreted string literal without Faber unescaping.
/// Quotes, backslashes, whitespace controls, and non-printing Unicode are escaped;
/// printable Unicode is retained. Callers decode Faber literal payloads separately.
/// This must not use Rust debug formatting: its Unicode escape syntax is not Go's.
fn go_string_literal(text: &str) -> String {
    use std::fmt::Write as _;

    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\'' => out.push('\''),
            ch if ch.escape_debug().count() == 1 => out.push(ch),
            ch if u32::from(ch) <= 0xFFFF => {
                write!(out, "\\u{:04x}", u32::from(ch)).ok();
            }
            ch => {
                write!(out, "\\U{:08x}", u32::from(ch)).ok();
            }
        }
    }
    out.push('"');
    out
}

/// Render help metavariables in operand order, with optional/rest brackets.
/// Returns an empty string for no bindings; otherwise includes one leading space.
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

/// Join declared short/long names and append a value placeholder for non-flags.
/// This is help text, not Go field spelling or parser matching syntax.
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
        label.push_str(match option.ty {
            CliType::Int | CliType::IntList => "<NUMERUS>",
            CliType::Float => "<FRACTUS>",
            CliType::Bool => "<BIVALENS>",
            CliType::Bytes => "<OCTETI>",
            _ => "<TEXTUS>",
        });
    }
    label
}

/// Operand help label, using an ellipsis for rest without usage-line brackets.
fn operand_label(operand: &CliOperand) -> String {
    if operand.rest {
        format!("{}...", operand.binding)
    } else {
        operand.binding.clone()
    }
}

/// The lines of an `Options:`-style section (heading, then one line per
/// option), preceded by a blank line; nothing for an empty list.
fn option_help_lines<'a>(
    heading: &str,
    options: impl IntoIterator<Item = &'a CliOption>,
) -> Vec<String> {
    let options: Vec<_> = options.into_iter().collect();
    if options.is_empty() {
        return Vec::new();
    }
    let mut lines = vec![String::new(), heading.to_owned()];
    for option in options {
        lines.push(format!(
            "  {:<24}{}",
            option_label(option),
            option.description.as_deref().unwrap_or("")
        ));
    }
    lines
}

/// Operand section in model order, or no lines when no operands are declared.
fn operand_help_lines(operands: &[&CliOperand]) -> Vec<String> {
    if operands.is_empty() {
        return Vec::new();
    }
    let mut lines = vec![String::new(), "Operands:".to_owned()];
    for operand in operands {
        lines.push(format!(
            "  {:<24}{}",
            operand_label(operand),
            operand.description.as_deref().unwrap_or("")
        ));
    }
    lines
}

/// Built-in help hint and, for a versioned root, its version hint.
fn help_footer_lines(include_version: bool) -> Vec<String> {
    let mut lines = vec![
        String::new(),
        "  -h, --help              Print help".to_owned(),
    ];
    if include_version {
        lines.push("      --version           Print version".to_owned());
    }
    lines
}

/// Emit one print per help line; blank strings deliberately produce blank lines.
/// Nonempty text passes through Go string escaping rather than source interpolation.
fn emit_help_fn(name: &str, lines: &[String], w: &mut CodeWriter) {
    w.write("func ");
    w.write(name);
    w.writeln("() {");
    w.indented(|w| {
        for line in lines {
            if line.is_empty() {
                w.writeln("fmt.Println()");
            } else {
                println_line(w, line);
            }
        }
    });
    w.writeln("}");
}

/// Compose single-command usage, optional description, binding sections, and hints.
fn emit_help(
    program: &CliProgram,
    operands: &[&CliOperand],
    options: &[&CliOption],
    w: &mut CodeWriter,
) {
    let mut lines = vec![format!(
        "Usage: {}{}",
        program.name,
        usage_suffix(options, operands)
    )];
    if let Some(description) = &program.description {
        lines.push(String::new());
        lines.push(description.clone());
    }
    lines.extend(option_help_lines("Options:", options.iter().copied()));
    lines.extend(operand_help_lines(operands));
    lines.extend(help_footer_lines(program.version.is_some()));
    emit_help_fn("printCliHelp", &lines, w);
}

/// How one generated parser reads its input and names its pieces.
struct ParserShape<'a> {
    /// Function name and parameter list, e.g. `parseCliArgsOrExit()`.
    signature: String,
    /// Argument-record result type; must match the declaration registered for the handler.
    struct_name: String,
    /// The single-command parser reads `os.Args`; a command parser is handed
    /// its slice and the global options parsed before the command.
    from_os_args: bool,
    /// Help function used when this parser sees `-h` or `--help`.
    help_fn: String,
    /// Root version text; `None` means this parser does not recognize `--version`.
    version: Option<&'a String>,
}

/// Configure the shared parser generator for `os.Args[1:]` and the `CliArgs` result.
fn emit_parser(
    program: &CliProgram,
    operands: &[&CliOperand],
    options: &[&CliOption],
    w: &mut CodeWriter,
) {
    let shape = ParserShape {
        signature: "parseCliArgsOrExit()".to_owned(),
        struct_name: "CliArgs".to_owned(),
        from_os_args: true,
        help_fn: "printCliHelp".to_owned(),
        version: program.version.as_ref(),
    };
    emit_parser_fn(&shape, operands, options, w);
}

/// Emit argv collection followed by typed positional assignment for one record.
///
/// The generated `--` branch ends option interpretation; otherwise options may
/// appear between positionals. Flags/help/version are recognized before positional
/// assignment. Non-rest operands are required. The combined input list must have
/// at most one final rest operand; this helper groups non-rest operands first and
/// retains only the last rest binding if the caller violates that assumption.
/// Missing/extra/invalid values use `cliParseError`. This helper does not requalify
/// bindings or check the generated source with Go.
fn emit_parser_fn(
    shape: &ParserShape<'_>,
    operands: &[&CliOperand],
    options: &[&CliOption],
    w: &mut CodeWriter,
) {
    w.write("func ");
    w.write(&shape.signature);
    w.write(" ");
    w.writeln(&format!("{} {{", shape.struct_name));
    w.indented(|w| {
        w.writeln(&format!("args := {}{{}}", shape.struct_name));
        for option in options {
            if !shape.from_os_args && option.global {
                // Preserve root-parsed values rather than resetting command defaults.
                w.writeln(&format!(
                    "args.{field} = globals.{field}",
                    field = capitalize(&option.binding)
                ));
            } else if let Some(value) = go_option_default(option) {
                w.write("args.");
                w.write(&capitalize(&option.binding));
                w.write(" = ");
                w.writeln(&value);
            }
        }
        for operand in operands {
            if operand.rest {
                w.write("args.");
                w.write(&capitalize(&operand.binding));
                w.writeln(" = []string{}");
            }
        }
        w.writeln("positional := []string{}");
        if shape.from_os_args {
            w.writeln("rawArgs := os.Args[1:]");
        }
        w.writeln("for i := 0; i < len(rawArgs); i++ {");
        w.indented(|w| {
            w.writeln("arg := rawArgs[i]");
            w.writeln("if arg == \"--\" {");
            w.indented(|w| {
                w.writeln("positional = append(positional, rawArgs[i+1:]...)");
                w.writeln("break");
            });
            w.writeln("}");
            w.writeln("if arg == \"--help\" || arg == \"-h\" {");
            w.indented(|w| {
                w.writeln(&format!("{}()", shape.help_fn));
                w.writeln("os.Exit(0)");
            });
            w.writeln("}");
            if let Some(version) = shape.version {
                w.writeln("if arg == \"--version\" {");
                w.indented(|w| {
                    println_line(w, version);
                    w.writeln("os.Exit(0)");
                });
                w.writeln("}");
            }
            emit_option_arms(options, "args", w);
            w.writeln("positional = append(positional, arg)");
        });
        w.writeln("}");
        // Positional assignment happens after option scanning so value-taking
        // options do not consume operand slots; rest receives the remaining suffix.
        let mut rest = None;
        let mut required = Vec::new();
        for operand in operands {
            if operand.rest {
                rest = Some(*operand);
            } else {
                required.push(*operand);
            }
        }
        for (idx, operand) in required.iter().enumerate() {
            w.write("if len(positional) <= ");
            w.write(&idx.to_string());
            w.writeln(" {");
            w.indented(|w| {
                w.write("cliParseError(\"missing operand '");
                w.write(&operand.binding);
                w.writeln("'\")");
            });
            w.writeln("}");
            let field = format!("args.{}", capitalize(&operand.binding));
            let src = format!("positional[{idx}]");
            emit_operand_set(operand, &field, &src, w);
        }
        if let Some(rest) = rest {
            let field = format!("args.{}", capitalize(&rest.binding));
            w.write(&field);
            w.write(" = ");
            let start = required.len().to_string();
            match rest.ty {
                CliType::Int => {
                    w.writeln(&format!("make([]int, 0, len(positional)-{start}))"));
                    w.writeln(&format!("for _, item := range positional[{start}:] {{"));
                    w.indented(|w| {
                        w.writeln("parsed, err := strconv.ParseInt(item, 10, 64)");
                        w.writeln("if err != nil {");
                        w.indented(|w| {
                            w.writeln(&format!("cliParseError(\"invalid signatus value '\" + item + \"' for operand '{}'\")", rest.binding));
                        });
                        w.writeln("}");
                        w.writeln(&format!("{field} = append({field}, int(parsed))"));
                    });
                    w.writeln("}");
                }
                CliType::Float => {
                    w.writeln(&format!("make([]float64, 0, len(positional)-{start}))"));
                    w.writeln(&format!("for _, item := range positional[{start}:] {{"));
                    w.indented(|w| {
                        w.writeln("parsed, err := strconv.ParseFloat(item, 64)");
                        w.writeln("if err != nil {");
                        w.indented(|w| {
                            w.writeln(&format!("cliParseError(\"invalid fractus value '\" + item + \"' for operand '{}'\")", rest.binding));
                        });
                        w.writeln("}");
                        w.writeln(&format!("{field} = append({field}, parsed)"));
                    });
                    w.writeln("}");
                }
                _ => {
                    w.write("positional[");
                    w.write(&start);
                    w.writeln(":]");
                }
            }
        } else {
            w.write("if len(positional) > ");
            w.write(&required.len().to_string());
            w.writeln(" {");
            w.indented(|w| {
                w.writeln(&format!(
                    "cliParseError(\"unexpected operand '\" + positional[{}] + \"'\")",
                    required.len()
                ));
            });
            w.writeln("}");
        }
        w.writeln("return args");
    });
    w.writeln("}");
}

/// Go initializer for an admitted non-flag default, or `None` for zero/nil initialization.
/// Text defaults contain Faber escapes and are decoded before Go quoting. Flags
/// always return `None`, even when metadata supplies an explicit default. This
/// helper does not validate default/type compatibility; qualification owns that
/// decision for non-flags before assembly reaches this code.
fn go_option_default(option: &CliOption) -> Option<String> {
    if option.flag {
        return None;
    }
    match (&option.ty, option.default.as_ref()?) {
        (CliType::Text, CliDefault::Text(text)) => Some(go_string_literal(
            &radix_codegen_shared::unescape_faber_text(text),
        )),
        (CliType::Int, CliDefault::Integer(value)) => Some(value.to_string()),
        (CliType::Float, CliDefault::Float(value)) => Some(format!("{value:?}")),
        (CliType::Float, CliDefault::Integer(value)) => Some(format!("{value}.0")),
        _ => None,
    }
}

/// Generate long-option and exact short-option matches inside an argv loop.
///
/// Long values may follow `=` or occupy the next argument; short values must use
/// the next argument, even when that value starts with a dash. Short clusters or
/// attached values are not decomposed. Any unmatched dash-prefixed token except
/// `-` is an unknown option, so negative positionals need the surrounding parser's
/// `--` escape. Callers must provide `arg`, `i`, `rawArgs`, and the record named by
/// `recv` in the generated scope.
fn emit_option_arms(options: &[&CliOption], recv: &str, w: &mut CodeWriter) {
    w.writeln("if strings.HasPrefix(arg, \"--\") {");
    w.indented(|w| {
        w.writeln("name, inline, hasInline := arg, \"\", false");
        w.writeln("if cut := strings.Index(arg, \"=\"); cut >= 0 {");
        w.indented(|w| w.writeln("name, inline, hasInline = arg[:cut], arg[cut+1:], true"));
        w.writeln("}");
        w.writeln("_, _ = inline, hasInline");
        w.writeln("switch name {");
        for option in options {
            let Some(long) = &option.long else { continue };
            w.write(&format!("case {:?}:", format!("--{long}")));
            w.newline();
            w.indented(|w| emit_option_setter(option, "name", recv, w));
        }
        w.writeln("default:");
        w.indented(|w| w.writeln("cliParseError(\"unknown option '\" + arg + \"'\")"));
        w.writeln("}");
        w.writeln("continue");
    });
    w.writeln("}");
    w.writeln("if len(arg) > 1 && strings.HasPrefix(arg, \"-\") {");
    w.indented(|w| {
        w.writeln("hasInline := false");
        w.writeln("inline := \"\"");
        w.writeln("_, _ = hasInline, inline");
        w.writeln("switch arg {");
        for option in options {
            let Some(short) = &option.short else { continue };
            w.write(&format!("case {:?}:", format!("-{short}")));
            w.newline();
            w.indented(|w| emit_option_setter(option, "arg", recv, w));
        }
        w.writeln("default:");
        w.indented(|w| w.writeln("cliParseError(\"unknown option '\" + arg + \"'\")"));
        w.writeln("}");
        w.writeln("continue");
    });
    w.writeln("}");
}

/// Emit an option case body using the enclosing loop's inline/next-value state.
/// Flags set true without inspecting an inline value. Scalars replace previous
/// occurrences; lists append and allocate their pointed slice on first use.
/// Numeric conversion failures and missing values call the status-2 helper.
/// Integers parse as signed 64-bit decimal before casting to Go `int`; floats use
/// Go's 64-bit parser. This code does not add a host-`int` range check after parsing.
fn emit_option_setter(option: &CliOption, label: &str, recv: &str, w: &mut CodeWriter) {
    let field = format!("{recv}.{}", capitalize(&option.binding));
    if option.flag {
        w.writeln(&format!("{field} = true"));
        return;
    }
    w.writeln("raw := inline");
    w.writeln("if !hasInline {");
    w.indented(|w| {
        w.writeln("i++");
        w.writeln("if i >= len(rawArgs) {");
        w.indented(|w| {
            w.writeln(&format!("cliParseError(\"missing value for \" + {label})"));
        });
        w.writeln("}");
        w.writeln("raw = rawArgs[i]");
    });
    w.writeln("}");
    match option.ty {
        CliType::IntList => {
            w.writeln("parsed, err := strconv.ParseInt(raw, 10, 64)");
            w.writeln("if err != nil {");
            w.indented(|w| {
                w.writeln(&format!(
                    "cliParseError(\"invalid signatus value '\" + raw + \"' for option '{}'\")",
                    option.binding
                ))
            });
            w.writeln("}");
            w.writeln(&format!("if {field} == nil {{ {field} = &[]int{{}} }}"));
            w.writeln(&format!("(*{field}) = append(*{field}, int(parsed))"));
        }
        CliType::TextList => {
            w.writeln(&format!("if {field} == nil {{ {field} = &[]string{{}} }}"));
            w.writeln(&format!("(*{field}) = append(*{field}, raw)"));
        }
        CliType::Int => {
            w.writeln("parsed, err := strconv.ParseInt(raw, 10, 64)");
            w.writeln("if err != nil {");
            w.indented(|w| {
                w.writeln(&format!(
                    "cliParseError(\"invalid signatus value '\" + raw + \"' for option '{}'\")",
                    option.binding
                ))
            });
            w.writeln("}");
            if option.default.is_some() {
                w.writeln(&format!("{field} = int(parsed)"));
            } else {
                w.writeln(&format!("stored := int(parsed); {field} = &stored"));
            }
        }
        CliType::Float => {
            w.writeln("parsed, err := strconv.ParseFloat(raw, 64)");
            w.writeln("if err != nil {");
            w.indented(|w| {
                w.writeln(&format!(
                    "cliParseError(\"invalid fractus value '\" + raw + \"' for option '{}'\")",
                    option.binding
                ))
            });
            w.writeln("}");
            if option.default.is_some() {
                w.writeln(&format!("{field} = parsed"));
            } else {
                w.writeln(&format!("stored := parsed; {field} = &stored"));
            }
        }
        _ => {
            if option.default.is_some() {
                w.writeln(&format!("{field} = raw"));
            } else {
                w.writeln(&format!("stored := raw; {field} = &stored"));
            }
        }
    }
}

/// Recognize the uninitialized synthetic entry-argument local by source spelling.
/// Parser glue supplies that value; retaining its HIR declaration would duplicate
/// the Go local. Initialized locals are never skipped, even with the same name.
fn is_cli_args_local(
    codegen: &GoCodegen<'_>,
    stmt: &crate::hir::HirStatement,
    entry_args: &str,
) -> bool {
    use crate::hir::HirStatementKind;
    let HirStatementKind::Local(local) = &stmt.kind else {
        return false;
    };
    if local.init.is_some() {
        return false;
    }
    codegen.resolve_symbol(local.name) == entry_args
}

/// Store one required positional into its typed field; number and float
/// operands parse decimal integers or Go 64-bit floats and exit 2 on a malformed
/// value. `field` and `src` are already-rendered Go expressions, not source names;
/// the caller supplies a qualified operand and the surrounding parser's scope.
fn emit_operand_set(operand: &CliOperand, field: &str, src: &str, w: &mut CodeWriter) {
    let parse = match operand.ty {
        CliType::Int => "strconv.ParseInt({src}, 10, 64)",
        CliType::Float => "strconv.ParseFloat({src}, 64)",
        _ => {
            w.writeln(&format!("{field} = {src}"));
            return;
        }
    };
    // Isolate parsed/err so successive numeric operands can reuse short declarations.
    w.writeln("{");
    w.indented(|w| {
        w.writeln(&format!("parsed, err := {}", parse.replace("{src}", src)));
        w.writeln("if err != nil {");
        w.indented(|w| {
            w.writeln(&format!(
                "cliParseError(\"invalid {} value '\" + {src} + \"' for operand '{}'\")",
                if operand.ty == CliType::Int {
                    "signatus"
                } else {
                    "fractus"
                },
                operand.binding
            ));
        });
        w.writeln("}");
        if operand.ty == CliType::Int {
            w.writeln(&format!("{field} = int(parsed)"));
        } else {
            w.writeln(&format!("{field} = parsed"));
        }
    });
    w.writeln("}");
}
