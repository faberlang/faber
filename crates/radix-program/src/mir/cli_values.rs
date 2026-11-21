//! Convert package CLI declarations and argv text into MIR argument-record values.
//!
//! `cli_plan` owns planning order and option scanning; this module supplies command-record
//! assembly, positional conversion, declaration support predicates, route lookup, and constant exit
//! inspection. Inputs are analyzed CLI descriptors with binding text resolved by the owning
//! interner. Output field symbols, string constants, and aggregate type IDs belong to the
//! destination analysis; the package lowerer must remap them when combining analyses. Command
//! records group global options, command options, global operands, and command operands in that
//! order, preserving declaration order within each group.
//!
//! Callers check the supported declaration surface before conversion: some low-level helpers return
//! `None` without diagnostics for unsupported types. Other failures append file-scoped package
//! diagnostics and stop that record's planning. Interners and type tables may grow before failure;
//! no mutation is rolled back. Check-only placeholders are not user defaults or parsed argv values.
//! This module neither acquires process arguments nor reads files, executes programs, renders
//! diagnostics, or exits a process. `cli_bind` supplies the separate FMIR-text image-runtime
//! rebinding path; accepting a value here does not imply that narrower path supports it.

use super::cli_plan::cli_option_default_field;
use super::{
    AnalyzedProgram, AnalyzedProgramNode, CliCommand, CliDefault, CliExit, CliOperand, CliOption,
    CliRecordFieldsByType, CliType, Diagnostic, HashMap, MirConstant, MirOperand,
    MirRuntimeRecordField, MirRuntimeRecordValue, MirType, ModuleId, Path, PlannedCliOperand,
    PlannedCliOption, Primitive, Symbol, TypeId, command_cli_args_type, parse_cli_arguments,
    planned_cli_operands, planned_cli_options,
};

/// Result of planning one command's argument record.
///
/// A command may require no record when it has no args binding or fields; a present record can
/// itself have an empty field list. Refusal remains the enclosing `Option`'s `None`.
pub(super) enum CliCommandRecordPlan {
    /// No argument record is needed for this command.
    NoRecord,
    /// The command requires this analysis-local argument record.
    Record(CliRecordFieldsByType),
}

/// Assemble a selected command's args record from parsed options and post-route positionals.
///
/// The caller provides supported declarations, destination-owned `global_fields`, and global
/// operand binding text resolved in its source analysis. Global operands precede command-local
/// operands; command options are parsed here, after global options were handled by `cli_plan`.
/// Values and field names are interned/typed in `unit`. In particular, callers mounting a command
/// from another module must reconstruct `global_fields` in that destination, not copy symbols or
/// aggregate type IDs from the entry analysis. This helper does not validate the record's shape.
///
/// Returns `None` on refusal, `Some(NoRecord)` when no args binding and no fields require a record,
/// or `Some(Record(map))` with exactly one command-local record type, even when its field list is
/// empty. The command function symbol must belong to this unit's interner. Mutations are not rolled
/// back.
pub(super) fn plan_cli_command_records(
    unit: &mut AnalyzedProgramNode,
    command: &CliCommand,
    argumenta: &[String],
    global_fields: Vec<MirRuntimeRecordField>,
    global_operands: &[PlannedCliOperand<'_>],
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<CliCommandRecordPlan> {
    let mut operands = global_operands.to_vec();
    operands.extend(planned_cli_operands(
        &unit.analysis.interner,
        command.operands.iter(),
    ));
    let options = planned_cli_options(&unit.analysis.interner, command.options.iter());
    let parsed = parse_cli_arguments(unit, &options, argumenta, diagnostics)?;
    let mut fields = global_fields;
    fields.extend(parsed.option_fields);
    fields.extend(cli_operand_record_fields(
        unit,
        &operands,
        &parsed.positionals,
        diagnostics,
        MissingOperandPolicy::Reject,
    )?);
    let Some(_args_binding) = &command.args_binding else {
        if !fields.is_empty() {
            diagnostics.push(not_yet_cli_diagnostic(
                &unit.path,
                "CLI argument records",
            ));
            return None;
        }
        return Some(CliCommandRecordPlan::NoRecord);
    };
    let Some(record_ty) = command_cli_args_type(unit, command) else {
        diagnostics.push(not_yet_cli_diagnostic(
            &unit.path,
            "CLI argument records",
        ));
        return None;
    };
    Some(CliCommandRecordPlan::Record(HashMap::from([(
        record_ty, fields,
    )])))
}

/// Build a command record for check-only lowering without consuming or validating argv.
///
/// Global and command options use declared defaults, false flags, or `Nil`; operands use defaults
/// or typed placeholders. Names are re-interned in `unit`, which must own the command's function
/// symbol and HIR args type. The caller supplies already-supported declarations.
///
/// Returns `None` on conversion/record refusal (normally with diagnostics), `Some(NoRecord)` when
/// no binding and no fields require a record, or `Some(Record(map))` otherwise. No command
/// dispatch is chosen, and type/interner extensions are not rolled back on failure.
pub(super) fn plan_cli_command_records_check(
    unit: &mut AnalyzedProgramNode,
    command: &CliCommand,
    global_options: &[PlannedCliOption<'_>],
    global_operands: &[PlannedCliOperand<'_>],
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<CliCommandRecordPlan> {
    let mut operands = global_operands.to_vec();
    operands.extend(planned_cli_operands(
        &unit.analysis.interner,
        command.operands.iter(),
    ));
    let mut fields = global_options
        .iter()
        .map(|option| cli_option_default_field(unit, option, diagnostics))
        .collect::<Option<Vec<_>>>()?;
    fields.extend(
        planned_cli_options(&unit.analysis.interner, command.options.iter())
            .iter()
            .map(|option| cli_option_default_field(unit, option, diagnostics))
            .collect::<Option<Vec<_>>>()?,
    );
    fields.extend(cli_operand_record_fields(
        unit,
        &operands,
        &[],
        diagnostics,
        MissingOperandPolicy::Check,
    )?);
    let Some(_args_binding) = &command.args_binding else {
        if !fields.is_empty() {
            diagnostics.push(not_yet_cli_diagnostic(
                &unit.path,
                "CLI argument records",
            ));
            return None;
        }
        return Some(CliCommandRecordPlan::NoRecord);
    };
    let Some(record_ty) = command_cli_args_type(unit, command) else {
        diagnostics.push(not_yet_cli_diagnostic(
            &unit.path,
            "CLI argument records",
        ));
        return None;
    };
    Some(CliCommandRecordPlan::Record(HashMap::from([(
        record_ty, fields,
    )])))
}

/// Policy for a scalar positional operand with neither an argument nor a declared default.
///
/// Rest/list operands are handled first and become empty aggregates when no tokens remain; this
/// policy does not impose a minimum list length.
#[derive(Clone, Copy)]
pub(super) enum MissingOperandPolicy {
    /// Parsing supplied arguments: a missing required operand refuses the
    /// surface with `package_mir_cli_surface_unsupported`.
    Reject,
    /// `faber check --lower` has no argv, so a typed placeholder stands in for
    /// the value the runner will supply.
    Check,
}

/// Consume positional tokens in declaration order and produce destination-owned record fields.
///
/// Callers must first check default compatibility and ensure any rest/list operand is final. Such
/// an operand consumes all remaining tokens, including none; a single byte operand consumes one token
/// as bytes. Rest/list consumption bypasses defaults and the missing-value policy even on empty
/// input. Scalars prefer argv, then a declared default, then the selected missing-value policy.
///
/// An empty declaration/token pair succeeds with an empty field list. Extra tokens or a required
/// missing scalar append a surface diagnostic and return `None`; parse/default failures append
/// their specific diagnostic. Unsupported low-level conversions may return `None` silently.
/// Values and names may already have been interned or typed when a later operand refuses; the
/// partially built field vector is discarded, but diagnostics and arena extensions remain. This
/// routine does not scan options or remove `--`: `argumenta` must already be positional tokens.
pub(super) fn cli_operand_record_fields(
    unit: &mut AnalyzedProgramNode,
    operands: &[PlannedCliOperand<'_>],
    argumenta: &[String],
    diagnostics: &mut Vec<Diagnostic>,
    missing: MissingOperandPolicy,
) -> Option<Vec<MirRuntimeRecordField>> {
    let mut index = 0;
    let mut fields = Vec::new();
    for operand in operands {
        let value = if cli_operand_consumes_many(operand.operand) {
            // An empty rest is still a supplied list value, not a missing scalar. Keep this before
            // default/placeholder selection so both parsed and check-only plans get empty lists.
            let raw = argumenta[index..].iter().collect::<Vec<_>>();
            index = argumenta.len();
            cli_operand_list_value(unit, operand, raw, diagnostics)?
        } else if let Some(value) = argumenta.get(index) {
            index += 1;
            if matches!(operand.operand.ty, CliType::Octeti) {
                cli_bytes_operand_value(unit, value)
            } else {
                MirRuntimeRecordValue::Operand(cli_operand_value(
                    unit,
                    operand,
                    value,
                    diagnostics,
                )?)
            }
        } else if let Some(default) = &operand.operand.default {
            MirRuntimeRecordValue::Operand(cli_default_operand_value(
                unit,
                operand,
                default,
                diagnostics,
            )?)
        } else if matches!(missing, MissingOperandPolicy::Check) {
            cli_operand_placeholder_record_value(unit, operand)?
        } else {
            push_cli_operand_missing_diagnostic(unit, operand, diagnostics);
            return None;
        };
        fields.push(MirRuntimeRecordField {
            name: unit.analysis.interner.intern(&operand.binding_name),
            value,
        });
    }
    if argumenta.get(index).is_some() {
        diagnostics.push(not_yet_cli_diagnostic(
            &unit.path,
            "CLI argument parsing",
        ));
        return None;
    }
    Some(fields)
}

/// Whether an operand consumes the entire remaining positional slice.
///
/// Explicit rest operands and text/integer list types do; a non-rest byte list is one token's
/// UTF-8 bytes. This does not check that the operand is final or that its default is supported.
pub(super) fn cli_operand_consumes_many(operand: &CliOperand) -> bool {
    operand.rest || matches!(operand.ty, CliType::ListaTextus | CliType::ListaNumerus)
}

/// Typed stand-in for an operand whose argv value only exists at run time.
///
/// A text-shaped scalar takes the `__fmir_runtime_arg__` sentinel; numeric and boolean scalars use
/// zero and false. Rest/list/byte operands use an empty array of their record type. The
/// sentinel has no special execution semantics here: check planning must not be confused with a
/// parsed run. Extends the unit's type table/interner. All current CLI types return `Some`; empty
/// arrays still carry their semantic type, including the nested-list type for rest bytes.
pub(super) fn cli_operand_placeholder_record_value(
    unit: &mut AnalyzedProgramNode,
    operand: &PlannedCliOperand<'_>,
) -> Option<MirRuntimeRecordValue> {
    let list = if operand.operand.rest
        || matches!(
            operand.operand.ty,
            CliType::ListaTextus | CliType::ListaNumerus | CliType::Octeti
        ) {
        Some(cli_record_type(
            &mut unit.analysis.types,
            &operand.operand.ty,
            operand.operand.rest,
        ))
    } else {
        None
    };
    if let Some(list_ty) = list {
        // Empty arrays need no row payload even for nested byte lists: the semantic type retains
        // the nesting that actual argv conversion expresses with `MirRuntimeRecordValue::Rows`.
        return Some(MirRuntimeRecordValue::Array {
            ty: MirType::semantic(list_ty),
            items: Vec::new(),
        });
    }
    let constant = match operand.operand.ty {
        CliType::Textus | CliType::Ignotum => {
            MirConstant::String(unit.analysis.interner.intern("__fmir_runtime_arg__"))
        }
        CliType::Numerus => MirConstant::Int(0),
        CliType::Fractus => MirConstant::Float(0.0),
        CliType::Bivalens => MirConstant::Bool(false),
        CliType::Octeti | CliType::ListaTextus | CliType::ListaNumerus => return None,
    };
    Some(MirRuntimeRecordValue::Operand(MirOperand::Constant(
        constant,
    )))
}

/// Convert one scalar positional token to a MIR constant using its declared CLI type.
///
/// Text/unknown values are escaped as literal payloads before destination interning. Integers,
/// floats, and booleans use Rust's `i64`, `f64`, and `bool` parsers; boolean spellings are `true`
/// and `false`. Numeric/boolean parse failures append an operand diagnostic and return `None`.
/// Bytes and list kinds return `None` without diagnostics; callers must use their aggregate paths.
/// The helper does not enforce any stricter numeric domain than the host parser.
pub(super) fn cli_operand_value(
    unit: &mut AnalyzedProgramNode,
    operand: &PlannedCliOperand<'_>,
    value: &str,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<MirOperand> {
    let constant = match &operand.operand.ty {
        CliType::Textus | CliType::Ignotum => {
            let payload = text_literal_payload(value);
            MirConstant::String(unit.analysis.interner.intern(&payload))
        }
        CliType::Numerus => {
            if let Ok(value) = value.parse::<i64>() {
                MirConstant::Int(value)
            } else {
                push_cli_operand_parse_diagnostic(unit, operand, "numerus", value, diagnostics);
                return None;
            }
        }
        CliType::Fractus => {
            if let Ok(value) = value.parse::<f64>() {
                MirConstant::Float(value)
            } else {
                push_cli_operand_parse_diagnostic(unit, operand, "fractus", value, diagnostics);
                return None;
            }
        }
        CliType::Bivalens => {
            if let Ok(value) = value.parse::<bool>() {
                MirConstant::Bool(value)
            } else {
                push_cli_operand_parse_diagnostic(unit, operand, "bivalens", value, diagnostics);
                return None;
            }
        }
        CliType::Octeti | CliType::ListaTextus | CliType::ListaNumerus => return None,
    };
    Some(MirOperand::Constant(constant))
}

/// Encode a byte operand as the argument's raw UTF-8 bytes, without text-literal escaping.
///
/// The array uses the unit's list-of-bytes semantic type. Unsigned integer constants carry each byte
/// pattern; the aggregate type supplies the element interpretation. Empty text yields an empty
/// list.
fn cli_bytes_operand_value(unit: &mut AnalyzedProgramNode, value: &str) -> MirRuntimeRecordValue {
    let ty = unit.analysis.types.octeti_list();
    let items = value
        .bytes()
        .map(|byte| MirOperand::Constant(MirConstant::UInt(u64::from(byte))))
        .collect();
    MirRuntimeRecordValue::Array {
        ty: MirType::semantic(ty),
        items,
    }
}

/// Convert the remaining argv tokens to an aggregate of the operand's record type.
///
/// Callers supply a supported final rest/list operand; `Octeti` specifically requires `rest`, so
/// the allocated type has the nested-list shape expected by rows. Its type is allocated in the
/// unit's arena; text payloads are interned there. Byte operands produce rows, one raw UTF-8 byte
/// vector per token; other kinds produce a flat array using `cli_operand_list_item_value`. Empty
/// input gives an empty aggregate. Returns `None` on an element conversion failure, with any
/// diagnostic from that helper; earlier interning/type allocation remains in place.
pub(super) fn cli_operand_list_value(
    unit: &mut AnalyzedProgramNode,
    operand: &PlannedCliOperand<'_>,
    values: Vec<&String>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<MirRuntimeRecordValue> {
    let ty = cli_record_type(
        &mut unit.analysis.types,
        &operand.operand.ty,
        operand.operand.rest,
    );
    if matches!(operand.operand.ty, CliType::Octeti) {
        let rows = values
            .into_iter()
            .map(|value| {
                value
                    .bytes()
                    .map(|byte| MirOperand::Constant(MirConstant::UInt(u64::from(byte))))
                    .collect()
            })
            .collect();
        return Some(MirRuntimeRecordValue::Rows {
            ty: MirType::semantic(ty),
            rows,
        });
    }
    let items = values
        .into_iter()
        .map(|value| cli_operand_list_item_value(unit, operand, value, diagnostics))
        .collect::<Option<Vec<_>>>()?;
    Some(MirRuntimeRecordValue::Array {
        ty: MirType::semantic(ty),
        items,
    })
}

/// Convert one element of a rest/list operand, not the aggregate itself.
///
/// Text/unknown/text-list kinds produce escaped, interned strings; integer/integer-list, float,
/// and boolean kinds use their host scalar parsers. Parse failures append an operand diagnostic.
/// Bytes return `None` silently because their nested row construction belongs to the list helper.
pub(super) fn cli_operand_list_item_value(
    unit: &mut AnalyzedProgramNode,
    operand: &PlannedCliOperand<'_>,
    value: &str,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<MirOperand> {
    match &operand.operand.ty {
        CliType::Textus | CliType::Ignotum | CliType::ListaTextus => {
            let payload = text_literal_payload(value);
            Some(MirOperand::Constant(MirConstant::String(
                unit.analysis.interner.intern(&payload),
            )))
        }
        CliType::Numerus | CliType::ListaNumerus => {
            if let Ok(value) = value.parse::<i64>() {
                Some(MirOperand::Constant(MirConstant::Int(value)))
            } else {
                push_cli_operand_parse_diagnostic(unit, operand, "numerus", value, diagnostics);
                None
            }
        }
        CliType::Fractus => {
            if let Ok(value) = value.parse::<f64>() {
                Some(MirOperand::Constant(MirConstant::Float(value)))
            } else {
                push_cli_operand_parse_diagnostic(unit, operand, "fractus", value, diagnostics);
                None
            }
        }
        CliType::Bivalens => {
            if let Ok(value) = value.parse::<bool>() {
                Some(MirOperand::Constant(MirConstant::Bool(value)))
            } else {
                push_cli_operand_parse_diagnostic(unit, operand, "bivalens", value, diagnostics);
                None
            }
        }
        CliType::Octeti => None,
    }
}

/// Convert an explicitly supplied option value into a destination-owned scalar or byte array.
///
/// Text is escaped as a literal payload and interned; numbers and booleans use Rust scalar parsers.
/// Bytes use the token's raw UTF-8 bytes and an analysis-local list type. Parse failures append an
/// option diagnostic and return `None`; list types return `None` without a diagnostic. The parser
/// handles boolean flags separately, so this helper does not interpret option presence.
pub(super) fn cli_option_value(
    unit: &mut AnalyzedProgramNode,
    option: &PlannedCliOption<'_>,
    value: &str,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<MirRuntimeRecordValue> {
    let constant = match &option.option.ty {
        CliType::Textus | CliType::Ignotum => {
            let payload = text_literal_payload(value);
            MirConstant::String(unit.analysis.interner.intern(&payload))
        }
        CliType::Numerus => {
            if let Ok(value) = value.parse::<i64>() {
                MirConstant::Int(value)
            } else {
                push_cli_option_parse_diagnostic(unit, option, "numerus", value, diagnostics);
                return None;
            }
        }
        CliType::Fractus => {
            if let Ok(value) = value.parse::<f64>() {
                MirConstant::Float(value)
            } else {
                push_cli_option_parse_diagnostic(unit, option, "fractus", value, diagnostics);
                return None;
            }
        }
        CliType::Bivalens => {
            if let Ok(value) = value.parse::<bool>() {
                MirConstant::Bool(value)
            } else {
                push_cli_option_parse_diagnostic(unit, option, "bivalens", value, diagnostics);
                return None;
            }
        }
        CliType::Octeti => return Some(cli_bytes_operand_value(unit, value)),
        CliType::ListaTextus | CliType::ListaNumerus => return None,
    };
    Some(MirRuntimeRecordValue::Operand(MirOperand::Constant(
        constant,
    )))
}

/// Convert a declared scalar operand default, diagnosing a type/default mismatch.
///
/// The destination unit owns any interned text. Returns `None` after appending the operand-default
/// issue when `cli_default_value` cannot represent the pair; this does not synthesize list
/// defaults.
pub(super) fn cli_default_operand_value(
    unit: &mut AnalyzedProgramNode,
    operand: &PlannedCliOperand<'_>,
    default: &CliDefault,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<MirOperand> {
    cli_default_value(unit, &operand.operand.ty, default).or_else(|| {
        push_cli_operand_default_diagnostic(unit, operand, diagnostics);
        None
    })
}

/// Represent a supported type/default pair as a scalar MIR constant.
///
/// Text/unknown accepts text, integer accepts integer, float accepts float or an integer cast to
/// `f64`, and boolean accepts boolean. The integer-to-float cast can lose precision. Text is
/// escaped and interned in the unit; unsupported pairs, including all aggregate defaults, return
/// `None` without diagnostics. Callers choose whether to diagnose that absence.
pub(super) fn cli_default_value(
    unit: &mut AnalyzedProgramNode,
    ty: &CliType,
    default: &CliDefault,
) -> Option<MirOperand> {
    let constant = match (ty, default) {
        (CliType::Textus | CliType::Ignotum, CliDefault::Text(value)) => {
            let payload = text_literal_payload(value);
            MirConstant::String(unit.analysis.interner.intern(&payload))
        }
        (CliType::Numerus, CliDefault::Integer(value)) => MirConstant::Int(*value),
        (CliType::Fractus, CliDefault::Float(value)) => MirConstant::Float(*value),
        (CliType::Fractus, CliDefault::Integer(value)) => MirConstant::Float(*value as f64),
        (CliType::Bivalens, CliDefault::Bool(value)) => MirConstant::Bool(*value),
        _ => return None,
    };
    Some(MirOperand::Constant(constant))
}

/// Append a file-scoped operand parse refusal, naming the binding in the `operand` argument.
///
/// Uses issue `package_mir_cli_surface_unsupported` and surface `CLI operand parse`. The raw value
/// and expected type are message details only; no source span is available for argv text.
pub(super) fn push_cli_operand_parse_diagnostic(
    unit: &AnalyzedProgramNode,
    operand: &PlannedCliOperand<'_>,
    ty: &str,
    value: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let name = operand.binding_name.as_str();
    diagnostics.push(
        crate::package_diagnostic_error(format!(
            "package MIR could not parse CLI operand `{name}` value `{value}` as {ty}; use compiled package execution for this surface"
        ))
        .with_file(unit.path.display().to_string())
        .with_arg("issue", "package_mir_cli_surface_unsupported")
        .with_arg("surface", "CLI operand parse")
        .with_arg("operand", name),
    );
}

/// Append a file-scoped option parse refusal, naming the binding in the `option` argument.
///
/// Uses issue `package_mir_cli_surface_unsupported` and surface `CLI option parse`. Expected type
/// and raw value appear only in the message; this does not render or emit the diagnostic.
pub(super) fn push_cli_option_parse_diagnostic(
    unit: &AnalyzedProgramNode,
    option: &PlannedCliOption<'_>,
    ty: &str,
    value: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let name = option.binding_name.as_str();
    diagnostics.push(
        crate::package_diagnostic_error(format!(
            "package MIR could not parse CLI option `{name}` value `{value}` as {ty}; use compiled package execution for this surface"
        ))
        .with_file(unit.path.display().to_string())
        .with_arg("issue", "package_mir_cli_surface_unsupported")
        .with_arg("surface", "CLI option parse")
        .with_arg("option", name),
    );
}

/// Append an unsupported option-default diagnostic with the option's binding name.
///
/// Uses issue `package_mir_cli_option_default_unsupported`, not the generic CLI-surface issue.
/// The diagnostic is file-scoped and does not attempt to recover a default or attach a source span.
pub(super) fn push_cli_option_default_diagnostic(
    unit: &AnalyzedProgramNode,
    option: &PlannedCliOption<'_>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let name = option.binding_name.as_str();
    diagnostics.push(
        crate::package_diagnostic_error(format!(
            "package MIR does not yet support CLI option `{name}` default value; use compiled package execution for this surface"
        ))
        .with_file(unit.path.display().to_string())
        .with_arg("issue", "package_mir_cli_option_default_unsupported")
        .with_arg("option", name),
    );
}

/// Append an unsupported operand-default diagnostic with the operand's binding name.
///
/// Uses issue `package_mir_cli_operand_default_unsupported`. The diagnostic is file-scoped; callers
/// stop record planning rather than replacing an incompatible default with a guessed value.
pub(super) fn push_cli_operand_default_diagnostic(
    unit: &AnalyzedProgramNode,
    operand: &PlannedCliOperand<'_>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let name = operand.binding_name.as_str();
    diagnostics.push(
        crate::package_diagnostic_error(format!(
            "package MIR does not yet support CLI operand `{name}` default value; use compiled package execution for this surface"
        ))
        .with_file(unit.path.display().to_string())
        .with_arg("issue", "package_mir_cli_operand_default_unsupported")
        .with_arg("operand", name),
    );
}

/// Append a required-positional refusal with the missing operand's binding name.
///
/// Uses issue `package_mir_cli_surface_unsupported` and surface `CLI operand value`. Rest/list
/// emptiness is not diagnosed here; callers invoke this only for a missing scalar without a
/// default.
pub(super) fn push_cli_operand_missing_diagnostic(
    unit: &AnalyzedProgramNode,
    operand: &PlannedCliOperand<'_>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let name = operand.binding_name.as_str();
    diagnostics.push(
        crate::package_diagnostic_error(format!(
            "package MIR expected CLI operand `{name}` but no value was provided; use compiled package execution for this surface"
        ))
        .with_file(unit.path.display().to_string())
        .with_arg("issue", "package_mir_cli_surface_unsupported")
        .with_arg("surface", "CLI operand value")
        .with_arg("operand", name),
    );
}

/// Whether any command-local option fails the package-MIR support predicate.
///
/// An empty option list returns false. This is a declaration check only, with no diagnostics,
/// argv parsing, args-record validation, or global-option checks.
pub(super) fn command_has_unsupported_options(command: &CliCommand) -> bool {
    command
        .options
        .iter()
        .any(|option| !is_package_mir_supported_option(option))
}

/// A borrowed command declaration and the argv prefix length of its selected route.
///
/// This records route selection only; remaining arguments have not yet been checked or converted.
pub(super) struct MatchedCliCommand<'a> {
    /// Declaration that owns the matched canonical path or alias, in the input command slice.
    pub(super) command: &'a CliCommand,
    /// Number of argv tokens used by the route, not by options/operands; zero for an empty route.
    pub(super) consumed: usize,
}

/// Select the longest case-sensitive command path or alias matching an argv prefix.
///
/// The stable length sort preserves declaration/route order for equal-length matches; canonical
/// paths precede aliases of the same command. Empty routes match any argv and consume zero tokens.
/// Returns `None` when no route matches. The returned count excludes command operands/options.
/// Matching knows nothing about option declarations or `--`; callers must first separate the
/// global option prefix. It does not require argv to end at the route boundary.
pub(super) fn matching_cli_command<'a>(
    commands: &'a [CliCommand],
    argumenta: &[String],
) -> Option<MatchedCliCommand<'a>> {
    let mut routes = commands
        .iter()
        .flat_map(|command| {
            command_routes(command)
                .into_iter()
                .map(move |route| (command, route))
        })
        .collect::<Vec<_>>();
    routes.sort_by_key(|(_, route)| std::cmp::Reverse(route.len()));
    routes
        .into_iter()
        .find(|(_, route)| cli_route_matches(route, argumenta))
        .map(|(command, route)| MatchedCliCommand {
            command,
            consumed: route.len(),
        })
}

/// Return a command's canonical path followed by its slash-separated aliases.
///
/// Route order is preserved for equal-length matching. Alias components borrow their original
/// strings; empty slash components are removed, unlike the already-structured canonical path.
/// Even a command with no aliases contributes its canonical route, which may be empty.
pub(super) fn command_routes(command: &CliCommand) -> Vec<Vec<&str>> {
    std::iter::once(command.path.iter().map(String::as_str).collect::<Vec<_>>())
        .chain(command.aliases.iter().map(|alias| alias_path(alias)))
        .collect()
}

/// Split an alias on `/`, discarding empty components without trimming or case folding.
///
/// Leading, trailing, and repeated slashes do not create route components. An empty/all-slash alias
/// returns an empty route; route matching itself treats that as a zero-token prefix.
pub(super) fn alias_path(alias: &str) -> Vec<&str> {
    alias.split('/').filter(|part| !part.is_empty()).collect()
}

/// Whether argv starts with every route component, using exact case-sensitive text equality.
///
/// Remaining tokens are left for command planning. An empty route matches even empty argv; a
/// shorter argv slice never matches a nonempty route. Neither input is changed.
pub(super) fn cli_route_matches(route: &[&str], argumenta: &[String]) -> bool {
    argumenta.len() >= route.len()
        && route
            .iter()
            .enumerate()
            .all(|(index, part)| argumenta[index] == *part)
}

/// Locate the package analysis that owns a command declaration.
///
/// A present `module_path` selects the first non-entry node whose CLI metadata has the same command
/// path and function text; the path value itself is not compared. Otherwise use the declared entry
/// ID or the first entry-marked node. `None` means no owner/entry was found; a declared entry ID is
/// returned without validating membership. No source files are read or module imports resolved.
pub(super) fn command_unit_id(package: &AnalyzedProgram, command: &CliCommand) -> Option<ModuleId> {
    if command.module_path.is_some() {
        return package.nodes.iter().find_map(|(id, unit)| {
            (!unit.is_entry
                && unit.analysis.cli_program.as_ref().is_some_and(|program| {
                    program.commands.iter().any(|candidate| {
                        candidate.path == command.path && candidate.function == command.function
                    })
                }))
            .then(|| id.clone())
        });
    }
    package.entry.clone().or_else(|| {
        package
            .nodes
            .iter()
            .find(|(_, unit)| unit.is_entry)
            .map(|(id, _)| id.clone())
    })
}

/// Find the unit-local command with the same path and function text as a package command.
///
/// Returns `None` when CLI metadata or a matching declaration is absent. This recovers symbols
/// owned by the destination unit rather than reusing root-analysis function symbols. It does not
/// compare aliases, module paths, or record shapes.
pub(super) fn command_in_unit<'a>(
    unit: &'a AnalyzedProgramNode,
    command: &CliCommand,
) -> Option<&'a CliCommand> {
    unit.analysis
        .cli_program
        .as_ref()?
        .commands
        .iter()
        .find(|candidate| candidate.path == command.path && candidate.function == command.function)
}

/// Check defaults and positional layout for a complete operand sequence.
///
/// Global and command operands must be passed together in consumption order. Any rest operand or
/// explicit text/integer list must be final; a single byte list need not be. Empty input returns
/// false. Only declaration shape is checked, not argv arity, parsing, or record-type availability;
/// no diagnostics are produced.
pub(super) fn has_unsupported_package_mir_operands<'a>(
    operands: impl IntoIterator<Item = &'a CliOperand>,
) -> bool {
    let operands = operands.into_iter().collect::<Vec<_>>();
    operands.iter().enumerate().any(|(index, operand)| {
        !is_package_mir_supported_operand(operand, index + 1 == operands.len())
    })
}

/// Whether a positional declaration has a supported default and consumption position.
///
/// Rest operands of any CLI type and implicit text/integer lists require `is_final`; other scalars
/// and a single byte list may appear earlier. This does not check argv or require a value/default.
pub(super) fn is_package_mir_supported_operand(operand: &CliOperand, is_final: bool) -> bool {
    if !is_package_mir_supported_operand_default(operand) {
        return false;
    }
    if operand.rest {
        return is_final;
    }
    if matches!(operand.ty, CliType::ListaTextus | CliType::ListaNumerus) {
        return is_final;
    }
    true
}

/// Whether an operand has no default or a supported scalar type/default pair.
///
/// Aggregate/byte defaults are rejected by `is_package_mir_scalar_default`. This predicate does not
/// inspect the operand's rest bit: a scalar default on a rest declaration can pass here, but list
/// consumption never uses it. Positional-layout validation is a separate check.
pub(super) fn is_package_mir_supported_operand_default(operand: &CliOperand) -> bool {
    // `is_package_mir_scalar_default` already rejects byte operands and the list
    // types, so no separate list/byte exclusion is needed here.
    operand
        .default
        .as_ref()
        .is_none_or(|default| is_package_mir_scalar_default(&operand.ty, default))
}

/// Recognize exactly the scalar default pairs that `cli_default_value` can construct.
///
/// Text/unknown accepts text, integer accepts integer, float accepts float or integer, and boolean
/// accepts boolean. Bytes and list types accept no defaults. This only checks the pair's variants,
/// not numeric finiteness or integer-to-float precision.
pub(super) fn is_package_mir_scalar_default(ty: &CliType, default: &CliDefault) -> bool {
    matches!(
        (ty, default),
        (CliType::Textus | CliType::Ignotum, CliDefault::Text(_))
            | (CliType::Numerus, CliDefault::Integer(_))
            | (
                CliType::Fractus,
                CliDefault::Float(_) | CliDefault::Integer(_)
            )
            | (CliType::Bivalens, CliDefault::Bool(_))
    )
}

/// Whether an option fits the package-MIR flag or scalar-value representation.
///
/// Flags must be boolean; this branch does not validate their default variant. The option-default
/// constructor in `cli_plan` uses false for a flag with a missing or non-boolean default. Non-flags
/// use the scalar-option predicate, including bytes without defaults and excluding text/integer
/// lists. Option spelling uniqueness and args-record availability are checked elsewhere.
pub(super) fn is_package_mir_supported_option(option: &CliOption) -> bool {
    if option.flag {
        return matches!(&option.ty, CliType::Bivalens);
    }
    is_package_mir_scalar_option(option)
}

/// Whether absence is represented by a nullable field: a non-flag without a default.
///
/// Flags always have a boolean value, and declared defaults make value options non-nullable.
/// This predicate does not itself check whether the option's type/default is supported.
pub(super) fn cli_option_is_nullable(option: &CliOption) -> bool {
    option.default.is_none() && !option.flag
}

/// Whether a value option has a supported scalar/byte type and compatible optional default.
///
/// Text, unknown, integer, float, boolean, and bytes are accepted, but only scalar pairs can have
/// defaults. List types are rejected. The flag bit and spelling/argv rules are not considered here.
pub(super) fn is_package_mir_scalar_option(option: &CliOption) -> bool {
    matches!(
        &option.ty,
        CliType::Textus
            | CliType::Ignotum
            | CliType::Numerus
            | CliType::Fractus
            | CliType::Bivalens
            | CliType::Octeti
    ) && option
        .default
        .as_ref()
        .is_none_or(|default| is_package_mir_scalar_default(&option.ty, default))
}

/// Allocate the semantic field type for a CLI value in the supplied analysis arena.
///
/// Unknown is text; scalar rest operands become arrays. Bytes are represented as a byte list, with one more array
/// layer for rest bytes. Explicit text/integer lists already are arrays, so `rest` adds no further
/// layer for those kinds. This returns the non-nullable value type; option wrapping is the caller's
/// responsibility. The type table may grow; no interner, layout, or diagnostic is involved.
pub(super) fn cli_record_type(
    types: &mut radix_module::semantic::TypeTable,
    ty: &CliType,
    rest: bool,
) -> TypeId {
    let base = match ty {
        CliType::Textus | CliType::Ignotum => Primitive::Textus,
        CliType::Numerus => Primitive::Numerus,
        CliType::Fractus => Primitive::Fractus,
        CliType::Bivalens => Primitive::Bivalens,
        CliType::Octeti => {
            let bytes = types.octeti_list();
            return if rest { types.array(bytes) } else { bytes };
        }
        CliType::ListaTextus => {
            let text = types.primitive(Primitive::Textus);
            return types.array(text);
        }
        CliType::ListaNumerus => {
            let number = types.primitive(Primitive::Numerus);
            return types.array(number);
        }
    };
    let base = types.primitive(base);
    if rest { types.array(base) } else { base }
}

/// Escape argv/default text for storage as a MIR string-literal payload, without surrounding
/// quotes.
///
/// Escapes backslash, double quote, newline, carriage return, and tab; other Unicode characters
/// are copied unchanged. An empty input returns an empty string. This encodes literal data rather
/// than interpreting user-provided escapes; byte operands deliberately bypass it.
pub(super) fn text_literal_payload(text: &str) -> String {
    let mut escaped = String::new();
    for ch in text.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            '\n' => escaped.push_str("\\n"),
            '\r' => escaped.push_str("\\r"),
            '\t' => escaped.push_str("\\t"),
            _ => escaped.push(ch),
        }
    }
    escaped
}

/// A valid CLI surface package MIR has not implemented yet: construct, but do not emit, a file-scoped error.
///
/// The package error code is `PKG001`; named arguments contain issue
/// `package_mir_cli_surface_unsupported` and the supplied `surface`. The path is display text only:
/// no file read, source span, or MIR phase is added. An empty surface is retained unchanged.
pub(super) fn not_yet_cli_diagnostic(path: &Path, surface: &str) -> Diagnostic {
    crate::package_diagnostic_error(format!(
        "package MIR does not yet support {surface}; use compiled package execution for this surface"
    ))
    .with_file(path.display().to_string())
    .with_arg("issue", "package_mir_cli_surface_unsupported")
    .with_arg("surface", surface)
}

/// Inspect a CLI exit declaration for a provable signed 32-bit constant, without execution.
///
/// `None` means no exit declaration or no constant result: dynamic bindings/expressions,
/// out-of-range fixed integers, unrelated objects, and missing/nonconstant record fields all take
/// that path. No diagnostic is appended. The MIR entry tail and execution boundary handle evaluated
/// exits instead.
///
/// A field folds only when its object text equals the resolved args binding and a matching record
/// field holds an integer constant that fits `i32`; the first such value wins. `args_name` and
/// field symbols must belong to the unit's interner. Without an args symbol the object is compared
/// against empty text, not an inferred binding. This helper neither validates the expression nor
/// changes process status.
pub(super) fn package_mir_cli_exit_code(
    exit: Option<&CliExit>,
    args_name: Option<Symbol>,
    fields: &[MirRuntimeRecordField],
    unit: &AnalyzedProgramNode,
    _diagnostics: &mut Vec<Diagnostic>,
) -> Option<i32> {
    let Some(exit) = exit else {
        return None;
    };
    match exit {
        CliExit::Fixed(code) => i32::try_from(*code).ok(),
        CliExit::Field { object, field } => {
            let args_name = args_name.map_or("", |symbol| unit.analysis.interner.resolve(symbol));
            if object != args_name {
                return None;
            }
            fields.iter().find_map(|record_field| {
                let name = unit.analysis.interner.resolve(record_field.name);
                (name == field).then(|| package_mir_runtime_record_i32(&record_field.value))?
            })
        }
        CliExit::Binding(_) | CliExit::Unsupported => None,
    }
}

/// Extract a signed integer constant only when its value fits `i32`.
///
/// Returns `None` for arrays/rows, nonconstant operands, all other constant kinds, or an
/// out-of-range integer. It neither coerces other numeric kinds nor wraps or diagnoses an
/// out-of-range value.
pub(super) fn package_mir_runtime_record_i32(value: &MirRuntimeRecordValue) -> Option<i32> {
    let MirRuntimeRecordValue::Operand(MirOperand::Constant(MirConstant::Int(value))) = value
    else {
        return None;
    };
    i32::try_from(*value).ok()
}
