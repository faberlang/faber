//! Carry the checked single-command descriptor into native process lowering, without argv values.

use radix_module::cli::{CliCommand, CliDefault, CliOption, CliProgram, CliType};
use radix_module::runtime_contract::clif_cli::{
    Field, Kind, RECORD_PROVIDER, Source, encode_native_dispatch,
};

use super::{AnalyzedProgramNode, Interner, Symbol, TypeId, cli_operand_consumes_many};

pub(super) fn plan(
    unit: &mut AnalyzedProgramNode,
    cli: &CliProgram,
) -> Option<(TypeId, Symbol, Symbol)> {
    let ty = super::cli_plan::entry_cli_args_type(unit)?;
    let mut descriptor = String::new();
    let interner = &mut unit.analysis.interner;
    for option in cli.global_options.iter().chain(&cli.options) {
        encode_option_field(interner, option, &mut descriptor);
    }
    for operand in cli.global_operands.iter().chain(&cli.operands) {
        let default = default_text(operand.default.as_ref());
        Field {
            name: interner.resolve(operand.binding_symbol),
            kind: kind(&operand.ty),
            source: Source::Operand {
                rest: cli_operand_consumes_many(operand),
            },
            default: default.as_deref(),
        }
        .encode(&mut descriptor);
    }
    Some((
        ty,
        interner.intern(RECORD_PROVIDER),
        interner.intern(&descriptor),
    ))
}

/// Encode the global options and subcommand routes a native entry dispatches on.
pub(super) fn route_descriptor<'a>(
    interner: &Interner,
    cli: &CliProgram,
    commands: impl IntoIterator<Item = &'a [String]>,
) -> String {
    let mut globals = String::new();
    for option in &cli.global_options {
        encode_option_field(interner, option, &mut globals);
    }
    let mut descriptor = String::new();
    encode_native_dispatch(&mut descriptor, &globals, commands);
    descriptor
}

/// Descriptor for one same-unit command's argument record: global options, command options,
/// global operands, then command operands. Defaults follow the root-entry rule.
pub(super) fn command_descriptor(
    interner: &Interner,
    cli: &CliProgram,
    command: &CliCommand,
) -> String {
    let mut descriptor = String::new();
    for option in cli.global_options.iter().chain(&command.options) {
        encode_option_field(interner, option, &mut descriptor);
    }
    for operand in cli.global_operands.iter().chain(&command.operands) {
        let default = default_text(operand.default.as_ref());
        Field {
            name: interner.resolve(operand.binding_symbol),
            kind: kind(&operand.ty),
            source: Source::Operand {
                rest: cli_operand_consumes_many(operand),
            },
            default: default.as_deref(),
        }
        .encode(&mut descriptor);
    }
    descriptor
}

/// Encode one option field. Check planning validates default values and uses false for
/// non-boolean flag defaults.
fn encode_option_field(interner: &Interner, option: &CliOption, output: &mut String) {
    let default = if option.flag {
        Some(matches!(option.default, Some(CliDefault::Bool(true))).to_string())
    } else {
        default_text(option.default.as_ref())
    };
    Field {
        name: interner.resolve(option.binding_symbol),
        kind: kind(&option.ty),
        source: Source::Option {
            short: option.short.as_deref().unwrap_or_default(),
            long: option.long.as_deref().unwrap_or_default(),
            flag: option.flag,
        },
        default: default.as_deref(),
    }
    .encode(output);
}

fn kind(ty: &CliType) -> Kind {
    match ty {
        CliType::Text | CliType::Unknown | CliType::TextList => Kind::Text,
        CliType::Int | CliType::IntList => Kind::Int,
        CliType::Float => Kind::Float,
        CliType::Bool => Kind::Bool,
        CliType::Bytes => Kind::Bytes,
    }
}

fn default_text(default: Option<&CliDefault>) -> Option<String> {
    match default? {
        CliDefault::Text(value) => Some(value.clone()),
        CliDefault::Integer(value) => Some(value.to_string()),
        CliDefault::Float(value) => Some(value.to_string()),
        CliDefault::Bool(value) => Some(value.to_string()),
        CliDefault::Nil | CliDefault::Expr(_) => None,
    }
}
