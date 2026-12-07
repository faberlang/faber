//! Carry the checked single-command descriptor into native process lowering, without argv values.

use radix_module::cli::{CliDefault, CliProgram, CliType};
use radix_module::runtime_contract::clif_cli::{Field, Kind, RECORD_PROVIDER, Source};

use super::{AnalyzedProgramNode, Symbol, TypeId, cli_operand_consumes_many};

pub(super) fn plan(
    unit: &mut AnalyzedProgramNode,
    cli: &CliProgram,
) -> Option<(TypeId, Symbol, Symbol)> {
    let ty = super::cli_plan::entry_cli_args_type(unit)?;
    let mut descriptor = String::new();
    let interner = &mut unit.analysis.interner;
    for option in cli.global_options.iter().chain(&cli.options) {
        // Check planning validates default values and uses false for non-boolean flag defaults.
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
        .encode(&mut descriptor);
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
