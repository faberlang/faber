//! Build the checked CLI entry record from argv captured by the native process shim.

use radix_runtime_contract::clif_cli::{Field, Kind, Source, decode, decode_native_dispatch};
use radix_runtime_contract::trap::TrapKind;

use crate::arena::Arena;
use crate::list::list_new_from;
use crate::text::text_new;
use crate::values::{
    __faber_clif_v1_record_new, __faber_clif_v1_record_set, Record, TAG_BITS, TAG_BOOL, TAG_FLOAT,
    TAG_INT, TAG_LIST, TAG_OPT, TAG_TEXT, present_box,
};

type Cell = (i32, i64);

/// Parse the captured argv using the compiler's checked descriptor and return an arena-owned record.
/// Invalid input exits before control reaches the program body.
///
/// # Safety
/// `arena` must be the current live run arena, and `descriptor` must address `length` readable
/// bytes of the compiler-owned CLI descriptor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_cli_entry_record(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
) -> *mut Record {
    unsafe { record(arena, descriptor, length, false) }
}

/// Construct a record after consuming the selected command token.
///
/// # Safety
/// The arena and descriptor must satisfy the entry-record contract.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_cli_subcommand_record(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
) -> *mut Record {
    unsafe { record(arena, descriptor, length, true) }
}

fn format_cli_error_with_usage(message: &str, usage: Option<&str>) -> String {
    match usage {
        Some(usage) => format!("{message}\n{usage}"),
        None => message.to_owned(),
    }
}

fn format_cli_error(message: &str) -> String {
    let usage = crate::cli_usage();
    format_cli_error_with_usage(message, usage.as_deref())
}

fn root_program_name(usage: &str) -> Option<&str> {
    usage
        .strip_prefix("Usage: ")?
        .split_whitespace()
        .next()
        .filter(|name| !name.is_empty())
}

fn format_subcommand_usage(root_usage: &str, command: &str, fields: &[Field<'_>]) -> String {
    let Some(program) = root_program_name(root_usage) else {
        return root_usage.to_owned();
    };
    let mut parts = Vec::new();
    if fields
        .iter()
        .any(|field| matches!(field.source, Source::Option { .. }))
    {
        parts.push("[OPTIONS]".to_owned());
    }
    for field in fields {
        if let Source::Operand { rest } = field.source {
            if rest {
                parts.push(format!("[{}...]", field.name));
            } else if field.default.is_some() {
                parts.push(format!("[{}]", field.name));
            } else {
                parts.push(format!("<{}>", field.name));
            }
        }
    }
    if parts.is_empty() {
        format!("Usage: {program} {command}")
    } else {
        format!("Usage: {program} {command} {}", parts.join(" "))
    }
}

fn record_usage(subcommand_name: Option<&str>, fields: &[Field<'_>]) -> Option<String> {
    let root_usage = crate::cli_usage()?;
    Some(match subcommand_name {
        Some(command) => format_subcommand_usage(&root_usage, command, fields),
        None => root_usage,
    })
}

fn trap_cli_error_with_usage(message: &str, usage: Option<&str>) -> ! {
    crate::exit_trap(
        &format_cli_error_with_usage(message, usage),
        TrapKind::CliOperand,
    );
}

fn trap_cli_error(message: &str) -> ! {
    crate::exit_trap(&format_cli_error(message), TrapKind::CliOperand);
}

unsafe fn record(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
    subcommand: bool,
) -> *mut Record {
    let Some(fields) = usize::try_from(length)
        .ok()
        .and_then(|length| {
            std::str::from_utf8(unsafe { std::slice::from_raw_parts(descriptor, length) }).ok()
        })
        .and_then(decode)
    else {
        crate::exact_trap("invalid native CLI descriptor");
    };
    let mut argv = crate::with_arguments(<[String]>::to_vec);
    let matched_command = if subcommand {
        let index =
            command_index(&argv, &fields).unwrap_or_else(|message| trap_cli_error(&message));
        let token = argv.remove(index);
        Some(crate::cli_command().unwrap_or(token))
    } else {
        None
    };
    let cells = parse(arena, &fields, &argv).unwrap_or_else(|message| {
        let usage = record_usage(matched_command.as_deref(), &fields);
        trap_cli_error_with_usage(&message, usage.as_deref())
    });
    // Anonymous-record slots are sorted by field name; writes retain declaration/display order.
    let mut order: Vec<_> = (0..fields.len()).collect();
    order.sort_unstable_by_key(|index| fields[*index].name);
    let mut slots = vec![0; fields.len()];
    for (slot, index) in (0_i64..).zip(order) {
        slots[index] = slot;
    }
    let record = unsafe { __faber_clif_v1_record_new(arena, text_new(arena, b""), 0) };
    for ((field, (tag, bits)), slot) in fields.iter().zip(cells).zip(slots) {
        let name = text_new(arena, field.name.as_bytes());
        unsafe { __faber_clif_v1_record_set(arena, record, slot, name, tag, bits) };
    }
    record
}

fn scalar(arena: *const Arena, field: &Field<'_>, text: &str) -> Result<Cell, String> {
    let role = match field.source {
        Source::Option { .. } => "option",
        Source::Operand { .. } => "operand",
    };
    let kind = match field.kind {
        Kind::Text => "textus",
        Kind::Int => "signatus",
        Kind::Float => "fractus",
        Kind::Bool => "bivalens",
        Kind::Bytes => "bytes",
    };
    let invalid = || format!("invalid {kind} value '{text}' for {role} '{}'", field.name);
    Ok(match field.kind {
        Kind::Text => (TAG_TEXT, text_new(arena, text.as_bytes()) as i64),
        Kind::Int => (TAG_INT, text.parse().map_err(|_| invalid())?),
        Kind::Float => (
            TAG_FLOAT,
            i64::from_ne_bytes(text.parse::<f64>().map_err(|_| invalid())?.to_ne_bytes()),
        ),
        Kind::Bool => (
            TAG_BOOL,
            i64::from(text.parse::<bool>().map_err(|_| invalid())?),
        ),
        Kind::Bytes => {
            let cells: Vec<_> = text
                .bytes()
                .map(|byte| (TAG_BITS, i64::from(byte)))
                .collect();
            (TAG_LIST, list_new_from(arena, &cells) as i64)
        }
    })
}

fn parse(arena: *const Arena, fields: &[Field<'_>], argv: &[String]) -> Result<Vec<Cell>, String> {
    let has_options = fields
        .iter()
        .any(|field| matches!(field.source, Source::Option { .. }));
    let mut values = vec![None; fields.len()];
    let mut positionals = Vec::new();
    let mut args = argv.iter().map(String::as_str);
    while let Some(argument) = args.next() {
        if argument == "--" {
            positionals.extend(args);
            break;
        }
        if has_options && argument.starts_with('-') && argument.len() > 1 {
            let Some((index, field, flag, inline)) = match_option(argument, fields) else {
                return Err(format!("unknown option '{argument}'"));
            };
            values[index] = Some(if flag {
                (TAG_BOOL, 1)
            } else {
                let text = inline
                    .or_else(|| args.next())
                    .ok_or_else(|| format!("missing value for {argument}"))?;
                scalar(arena, field, text)?
            });
        } else {
            positionals.push(argument);
        }
    }
    let mut operands = positionals.into_iter();
    let cells = fields
        .iter()
        .zip(values)
        .map(|(field, supplied)| {
            let default = || {
                field
                    .default
                    .map(|text| scalar(arena, field, text))
                    .transpose()
            };
            match field.source {
                Source::Option { flag, .. } => {
                    let value = match supplied {
                        Some(value) => Some(value),
                        None => default()?,
                    };
                    if !flag && field.default.is_none() {
                        Ok((TAG_OPT, present_box(arena, value) as i64))
                    } else {
                        value
                            .ok_or_else(|| format!("missing default for CLI option {}", field.name))
                    }
                }
                Source::Operand { rest: true } => {
                    let items = operands
                        .by_ref()
                        .map(|text| scalar(arena, field, text))
                        .collect::<Result<Vec<_>, _>>()?;
                    Ok((TAG_LIST, list_new_from(arena, &items) as i64))
                }
                Source::Operand { rest: false } => {
                    if let Some(text) = operands.next() {
                        scalar(arena, field, text)
                    } else {
                        default()?.ok_or_else(|| format!("missing operand '{}'", field.name))
                    }
                }
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(extra) = operands.next() {
        return Err(format!("unexpected operand '{extra}'"));
    }
    Ok(cells)
}

fn match_option<'a, 'b>(
    argument: &'a str,
    fields: &'b [Field<'b>],
) -> Option<(usize, &'b Field<'b>, bool, Option<&'a str>)> {
    let (long_form, spelling, inline) = if let Some(long) = argument.strip_prefix("--") {
        let (name, inline) = long
            .split_once('=')
            .map_or((long, None), |(name, value)| (name, Some(value)));
        (true, name, inline)
    } else if let Some(short) = argument.strip_prefix('-')
        && !short.is_empty()
    {
        (false, short, None)
    } else {
        return None;
    };
    fields.iter().enumerate().find_map(|(index, field)| {
        let Source::Option { short, long, flag } = field.source else {
            return None;
        };
        let name = if long_form { long } else { short };
        (!name.is_empty() && name == spelling).then_some((index, field, flag, inline))
    })
}

/// Select the subcommand named by the first program argument from the compiler's route descriptor.
/// Returns the command's zero-based index; missing or unknown commands exit with a usage trap.
///
/// # Safety
/// `descriptor` must address `length` readable bytes of the compiler-owned route descriptor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_cli_dispatch(
    _arena: *const Arena,
    descriptor: *const u8,
    length: i64,
) -> i64 {
    let Some((globals, commands)) = usize::try_from(length)
        .ok()
        .and_then(|length| {
            std::str::from_utf8(unsafe { std::slice::from_raw_parts(descriptor, length) }).ok()
        })
        .and_then(decode_native_dispatch)
    else {
        crate::exact_trap("invalid native CLI route descriptor");
    };
    let idx = crate::with_arguments(|argv| select(&commands, &globals, argv))
        .unwrap_or_else(|message| trap_cli_error(&message));
    if let Some(canonical) = usize::try_from(idx)
        .ok()
        .and_then(|index| commands.get(index))
        .and_then(|tokens| tokens.first().copied())
    {
        crate::set_cli_command(canonical);
    }
    idx
}

fn command_index(argv: &[String], fields: &[Field<'_>]) -> Result<usize, String> {
    let mut index = 0;
    while index < argv.len() {
        let arg = &argv[index];
        if !arg.starts_with('-') || arg == "-" {
            return Ok(index);
        }
        if arg == "--" {
            return (index + 1 < argv.len())
                .then_some(index + 1)
                .ok_or_else(|| "expected a command".to_owned());
        }
        let Some((_, _, flag, inline)) = match_option(arg, fields) else {
            return Err(format!("unknown option '{arg}'"));
        };
        if !flag && inline.is_none() && index + 1 >= argv.len() {
            return Err(format!("missing value for {arg}"));
        }
        index += if !flag && inline.is_none() { 2 } else { 1 };
    }
    Err("expected a command".to_owned())
}

fn select(commands: &[Vec<&str>], globals: &[Field<'_>], argv: &[String]) -> Result<i64, String> {
    let index = command_index(argv, globals).map_err(|message| {
        if message != "expected a command" {
            return message;
        }
        let names: Vec<&str> = commands
            .iter()
            .filter_map(|tokens| tokens.first().copied())
            .collect();
        format!("expected a command: {}", names.join(", "))
    })?;
    let route = &argv[index];
    commands
        .iter()
        .position(|tokens| tokens.contains(&route.as_str()))
        .ok_or_else(|| format!("unknown CLI command {route:?}"))
        .and_then(|index| {
            i64::try_from(index).map_err(|_| "too many native CLI commands".to_owned())
        })
}

#[cfg(test)]
#[path = "cli_entry_test.rs"]
mod tests;
