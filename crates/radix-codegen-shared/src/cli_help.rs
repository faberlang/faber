//! The one renderer of a Faber program's generated `--help` text, and the rule that decides when
//! a command line asks for it.
//!
//! Every route that prints help (the Rust emitter's generated parser, the Cranelift run route and
//! the Cranelift native build) takes its lines from here, so the text cannot drift between
//! targets. Lines are plain data: braces, quotes and backslashes in a description print
//! verbatim and are never a format string. Rendering and detection are pure; nothing here
//! prints, exits or reads the process environment.
//!
//! Help requests follow the generated Rust parser: `--help` or `-h` ask for help, `--` ends the
//! search, and the value of a value-taking option is data even when it spells `--help`. A
//! subcommand program asks for root help when the request falls in the global option prefix, and
//! for a command's help when it follows the command path.

use crate::cli_ir::{CliCommand, CliMode, CliOperand, CliOption, CliProgram, CliType};

/// Width of the label column shared by options, operands and commands.
const LABEL_WIDTH: usize = 24;

/// Help for a single-command root over its merged options and operands.
///
/// `options` and `operands` are the global entries followed by the root's own, in declaration order.
#[must_use]
pub fn single_command_help_lines(
    program: &CliProgram,
    options: &[&CliOption],
    operands: &[&CliOperand],
) -> Vec<String> {
    let mut lines = vec![format!(
        "Usage: {}{}",
        program.name,
        usage_suffix(options, operands)
    )];
    push_description(&mut lines, program.description.as_deref());
    push_option_block(&mut lines, "Options:", options.iter().copied());
    push_operand_block(&mut lines, operands);
    push_footer(&mut lines, program.version.is_some());
    lines
}

/// Help for the root of a subcommand program: global options and the command list.
#[must_use]
pub fn subcommand_root_help_lines(program: &CliProgram) -> Vec<String> {
    let mut lines = vec![format!("Usage: {} [OPTIONS] <COMMAND>", program.name)];
    push_description(&mut lines, program.description.as_deref());
    push_option_block(&mut lines, "Global Options:", program.global_options.iter());
    lines.push(String::new());
    lines.push("Commands:".to_owned());
    for command in &program.commands {
        let aliases = if command.aliases.is_empty() {
            String::new()
        } else {
            format!(" (alias: {})", command.aliases.join(", "))
        };
        lines.push(format!(
            "  {:<LABEL_WIDTH$}{}{}",
            command.path.join(" "),
            command.description.as_deref().unwrap_or(""),
            aliases
        ));
    }
    push_footer(&mut lines, program.version.is_some());
    lines
}

/// Help for one command of a subcommand program over its merged options and operands.
#[must_use]
pub fn command_help_lines(
    program: &CliProgram,
    command: &CliCommand,
    options: &[&CliOption],
    operands: &[&CliOperand],
) -> Vec<String> {
    let mut lines = vec![format!(
        "Usage: {} {}{}",
        program.name,
        command.path.join(" "),
        usage_suffix(options, operands)
    )];
    push_description(&mut lines, command.description.as_deref());
    push_option_block(&mut lines, "Options:", options.iter().copied());
    push_operand_block(&mut lines, operands);
    push_footer(&mut lines, false);
    lines
}

/// The options and operands a command's help and parser see: the globals, then its own.
#[must_use]
pub fn command_bindings<'a>(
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

/// The root help of any CLI program as one text without a trailing newline.
///
/// A program that is not a CLI has no help and returns `None`.
#[must_use]
pub fn root_help_text(program: &CliProgram) -> Option<String> {
    let lines = match program.mode {
        CliMode::NotCli => return None,
        CliMode::SingleCommand => {
            let (options, operands) = single_bindings(program);
            single_command_help_lines(program, &options, &operands)
        }
        CliMode::Subcommand => subcommand_root_help_lines(program),
    };
    Some(lines.join("\n"))
}

/// The help text a command line asks for, or `None` when it asks for none.
///
/// `argumenta` excludes the program name. The text has no trailing newline; printing it with a
/// line terminator matches the generated Rust parser, which prints help to stdout and exits 0.
#[must_use]
pub fn requested_help_text(program: &CliProgram, argumenta: &[String]) -> Option<String> {
    match program.mode {
        CliMode::NotCli => None,
        CliMode::SingleCommand => {
            let (options, operands) = single_bindings(program);
            asks_for_help(&options, argumenta)
                .then(|| single_command_help_lines(program, &options, &operands).join("\n"))
        }
        CliMode::Subcommand => subcommand_requested_help(program, argumenta),
    }
}

/// Return the root version when requested before a command or end-of-options marker.
#[must_use]
pub fn requested_version_text(program: &CliProgram, arguments: &[String]) -> Option<String> {
    if matches!(program.mode, CliMode::NotCli) {
        return None;
    }
    let version = program.version.as_ref()?;
    let options: Vec<&CliOption> = program
        .global_options
        .iter()
        .chain(program.options.iter())
        .collect();
    let mut index = 0;
    while let Some(argument) = arguments.get(index) {
        if argument == "--version" {
            return Some(version.clone());
        }
        if argument == "--" {
            break;
        }
        if let Some(width) = option_width(&options, argument) {
            index += width;
        } else if argument.starts_with('-') && argument != "-" {
            break;
        } else if matches!(program.mode, CliMode::Subcommand) {
            break;
        } else {
            index += 1;
        }
    }
    None
}

/// Root options and operands: the globals followed by the root's own.
fn single_bindings(program: &CliProgram) -> (Vec<&CliOption>, Vec<&CliOperand>) {
    (
        program
            .global_options
            .iter()
            .chain(program.options.iter())
            .collect(),
        program
            .global_operands
            .iter()
            .chain(program.operands.iter())
            .collect(),
    )
}

/// Walk the global option prefix, then the command path, and answer root or command help.
fn subcommand_requested_help(program: &CliProgram, argumenta: &[String]) -> Option<String> {
    let globals: Vec<&CliOption> = program.global_options.iter().collect();
    let mut index = 0;
    while let Some(argument) = argumenta.get(index) {
        if is_help(argument) {
            return Some(subcommand_root_help_lines(program).join("\n"));
        }
        if let Some(width) = option_width(&globals, argument) {
            index += width;
            continue;
        }
        break;
    }
    let parts = argumenta.get(index..)?;
    if parts.is_empty() {
        return None;
    }
    // Longest paths win, as in the generated dispatcher.
    let mut commands: Vec<&CliCommand> = program.commands.iter().collect();
    commands.sort_by_key(|command| std::cmp::Reverse(command.path.len()));
    for command in commands {
        let paths =
            std::iter::once(command.path.clone()).chain(command.aliases.iter().map(|alias| {
                alias
                    .split('/')
                    .filter(|part| !part.is_empty())
                    .map(str::to_owned)
                    .collect()
            }));
        for path in paths {
            if path.is_empty() || parts.len() < path.len() || parts[..path.len()] != path[..] {
                continue;
            }
            let (options, operands) = command_bindings(program, command);
            return asks_for_help(&options, &parts[path.len()..])
                .then(|| command_help_lines(program, command, &options, &operands).join("\n"));
        }
    }
    None
}

/// Whether the arguments ask for help: a `--help` or `-h` before `--`, outside option values.
fn asks_for_help(options: &[&CliOption], argumenta: &[String]) -> bool {
    let mut index = 0;
    while let Some(argument) = argumenta.get(index) {
        if argument == "--" {
            return false;
        }
        if is_help(argument) {
            return true;
        }
        index += option_width(options, argument).unwrap_or(1);
    }
    false
}

fn is_help(argument: &str) -> bool {
    argument == "--help" || argument == "-h"
}

/// How many arguments a declared option occupies at `argument`, or `None` when it is no option.
///
/// A value-taking option spelled without an inline `=value` also consumes the next argument.
fn option_width(options: &[&CliOption], argument: &str) -> Option<usize> {
    let (name, inline) = if let Some(long) = argument.strip_prefix("--") {
        match long.split_once('=') {
            Some((name, _)) => (name, true),
            None => (long, false),
        }
    } else {
        (
            argument.strip_prefix('-').filter(|name| !name.is_empty())?,
            false,
        )
    };
    let long = argument.starts_with("--");
    let option = options.iter().find(|option| {
        let spelled = if long { &option.long } else { &option.short };
        spelled.as_deref() == Some(name)
    })?;
    Some(if option.flag || inline { 1 } else { 2 })
}

fn push_description(lines: &mut Vec<String>, description: Option<&str>) {
    if let Some(description) = description {
        lines.push(String::new());
        lines.push(description.to_owned());
    }
}

fn push_option_block<'a>(
    lines: &mut Vec<String>,
    heading: &str,
    options: impl IntoIterator<Item = &'a CliOption>,
) {
    let options: Vec<_> = options.into_iter().collect();
    if options.is_empty() {
        return;
    }
    lines.push(String::new());
    lines.push(heading.to_owned());
    for option in options {
        lines.push(format!(
            "  {:<LABEL_WIDTH$}{}",
            option_label(option),
            option.description.as_deref().unwrap_or("")
        ));
    }
}

fn push_operand_block(lines: &mut Vec<String>, operands: &[&CliOperand]) {
    if operands.is_empty() {
        return;
    }
    lines.push(String::new());
    lines.push("Operands:".to_owned());
    for operand in operands {
        lines.push(format!(
            "  {:<LABEL_WIDTH$}{}",
            operand_label(operand),
            operand.description.as_deref().unwrap_or("")
        ));
    }
}

fn push_footer(lines: &mut Vec<String>, include_version: bool) {
    lines.push(String::new());
    lines.push("  -h, --help              Print help".to_owned());
    if include_version {
        lines.push("      --version           Print version".to_owned());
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

#[cfg(test)]
#[path = "cli_help_test.rs"]
mod tests;
