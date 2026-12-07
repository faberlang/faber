//! Build the checked CLI entry record from argv captured by the native process shim.

use radix_runtime_contract::clif_cli::{Field, Kind, Source, decode};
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
    let Some(fields) = usize::try_from(length)
        .ok()
        .and_then(|length| {
            std::str::from_utf8(unsafe { std::slice::from_raw_parts(descriptor, length) }).ok()
        })
        .and_then(decode)
    else {
        crate::exact_trap("invalid native CLI descriptor");
    };
    let cells = parse(arena, &fields, crate::arguments())
        .unwrap_or_else(|message| crate::exit_trap(&message, TrapKind::CliOperand));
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
    let invalid = || format!("invalid CLI value {text:?} for {}", field.name);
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
            let (long_form, spelling, inline) = if let Some(long) = argument.strip_prefix("--") {
                let (name, inline) = long
                    .split_once('=')
                    .map_or((long, None), |(name, value)| (name, Some(value)));
                (true, name, inline)
            } else {
                (false, &argument[1..], None)
            };
            let Some((index, field, flag)) =
                fields.iter().enumerate().find_map(|(index, field)| {
                    let Source::Option { short, long, flag } = field.source else {
                        return None;
                    };
                    let name = if long_form { long } else { short };
                    (!name.is_empty() && name == spelling).then_some((index, field, flag))
                })
            else {
                return Err(format!("unknown CLI option {argument:?}"));
            };
            values[index] = Some(if flag {
                (TAG_BOOL, 1)
            } else {
                let text = inline
                    .or_else(|| args.next())
                    .ok_or_else(|| format!("missing value for CLI option {argument:?}"))?;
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
                        default()?
                            .ok_or_else(|| format!("missing required CLI operand {}", field.name))
                    }
                }
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    if let Some(extra) = operands.next() {
        return Err(format!("unexpected CLI positional argument {extra:?}"));
    }
    Ok(cells)
}
