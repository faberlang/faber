//! Plan package CLI records and dispatch before MIR lowering, and import semantic types between
//! analysis arenas during package merging. CLI metadata comes from semantic analysis; this module
//! does not discover declarations or execute command bodies. Scalar and aggregate value conversion
//! lives in `cli_values`, and MIR construction in `lower`.
//!
//! The `driver` supplies a qualified, error-free analyzed program and a planning mode: parse
//! supplied arguments, build check-only placeholders, or bind a checked native process descriptor.
//! Results contain record fields keyed by source path and analysis-local `TypeId`, optional command
//! dispatch/type rewrites, and an optional constant exit code. Field symbols and types belong to the owning analysis until the
//! package lowerer remaps them.
//!
//! Cross-analysis imports require matching source type/resolver/interner data and target-owned
//! remap destinations. Build nominal maps before source lowering mutates that analysis. Import
//! caches are specific to one source/target pair and mapping context; importing is not semantic
//! validation.
//!
//! Planning appends diagnostics for unsupported CLI surfaces and returns them to the driver rather
//! than running a fallback. Missing entry/CLI metadata can produce an empty plan; several internal
//! lookups return `None` without a diagnostic, so callers must supply coherent analyzed state.
//! Interners and type tables may grow even on failure; there is no rollback. This module performs
//! no file I/O, process launch, argument acquisition, or diagnostic rendering.

use super::cli_values::{CliCommandRecordPlan, plan_cli_command_records_check};
use super::{
    AnalyzedProgram, AnalyzedProgramNode, BTreeSet, CliCommand, CliDefault, CliDispatchPlan,
    CliEntryRecords, CliMode, CliOperand, CliOption, CliPackagePlan, CliPlanningMode, CliProgram,
    CliRecordFieldsByType, CliRecordTypeRewrite, DefId, Diagnostic, HashMap, HirItemKind,
    HirStatementKind, IndexExpr, InterfaceLibraryIdentity, InterfaceNominalKind, Interner,
    MirConstant, MirOperand, MirRuntimeRecordField, MirRuntimeRecordValue, MissingOperandPolicy,
    ModuleId, NativeCliDispatch, PlannedCliOperand, PlannedCliOption, Resolver, Symbol, SymbolKind,
    Type, TypeId, TypeTable, cli_default_value, cli_operand_consumes_many,
    cli_operand_record_fields, cli_option_is_nullable, cli_option_value, cli_record_type,
    command_has_unsupported_options, command_in_unit, command_unit_id,
    has_unsupported_package_mir_operands, is_package_mir_supported_option, matching_cli_command,
    not_yet_cli_diagnostic, package_mir_cli_exit_code, plan_cli_command_records,
    push_cli_option_default_diagnostic,
};
use radix_module::driver::AnalyzedModule;
use radix_module::file_interface::{FileExportKind, FileInterface};
use radix_module::hir::HirModule;
use std::collections::HashSet;

#[cfg(test)]
#[path = "cli_usage_test.rs"]
mod usage_tests;

#[cfg(all(test, feature = "mir-clif", feature = "private-tests"))]
#[path = "cli_plan_test.rs"]
mod tests;

/// Collect nominal export names for the source-module identity fallback.
///
/// Only struct, enum, and interface exports participate; aliases, functions, and constants do not.
/// The sorted, deduplicated names do not themselves prove that an export is declared in this file:
/// callers combine them with the resolver's per-nominal home identity.
pub(super) fn exported_nominal_names(interface: &FileInterface) -> BTreeSet<String> {
    interface
        .exports
        .values()
        .filter_map(|export| match &export.kind {
            FileExportKind::Struct(_) | FileExportKind::Enum(_) | FileExportKind::Interface(_) => {
                Some(export.name.clone())
            }
            FileExportKind::Function(_)
            | FileExportKind::TypeAlias(_)
            | FileExportKind::Const(..) => None,
        })
        .collect()
}

/// The help or version text requested of the entry's `@ cli` program, if any.
///
/// The request rule and the text come from the shared help renderer, so every route prints what
/// the generated Rust parser prints. A package with no entry, no CLI surface, or no help request
/// yields `None`; analysis is not rechecked here and nothing is planned, parsed or lowered.
pub(super) fn cli_help_request(package: &AnalyzedProgram, argumenta: &[String]) -> Option<String> {
    let entry_id = program_entry_id(package)?;
    let cli_program = package
        .nodes
        .get(&entry_id)?
        .analysis
        .cli_program
        .as_ref()?;
    let ir = radix_module::codegen::cli_ir::to_cli_ir(cli_program);
    radix_codegen_shared::cli_help::requested_help_text(&ir, argumenta)
        .or_else(|| radix_codegen_shared::cli_help::requested_version_text(&ir, argumenta))
}

/// Select the declared package entry, or the first node marked as an entry.
///
/// Returns `None` when neither exists. A declared ID is not checked for node membership here;
/// callers that need its analysis must look it up in the same program.
fn program_entry_id(package: &AnalyzedProgram) -> Option<ModuleId> {
    package.entry.clone().or_else(|| {
        package
            .nodes
            .iter()
            .find(|(_, node)| node.is_entry)
            .map(|(id, _)| id.clone())
    })
}

/// Build the CLI inputs that package lowering will consume, without executing the program.
///
/// `package` must have passed analysis diagnostics and target qualification in `driver`.
/// `argumenta` is already acquired by the caller and is used only in parsed mode. Check mode
/// creates typed stand-ins without choosing a subcommand. Native process mode validates the root
/// declaration but leaves binding and exit evaluation to runtime. No entry or no entry CLI
/// metadata yields a default plan.
///
/// Record types and symbols remain local to their path's analysis; cross-module dispatch also
/// carries rewrites into the entry analysis. Interners/types may be extended even on failure.
///
/// # Errors
/// Returns accumulated diagnostics for unsupported surfaces, argument/default conversion failures,
/// and unmatched or unresolved commands. Missing internal lookup data can instead leave plan
/// components absent without diagnostics; coherent analyzed input is a caller obligation.
pub(super) fn plan_cli_package(
    package: &mut AnalyzedProgram,
    argumenta: &[String],
    mode: CliPlanningMode,
) -> Result<CliPackagePlan, Vec<Diagnostic>> {
    let mut plan = CliPackagePlan::default();
    let mut diagnostics = Vec::new();
    let Some(entry_id) = program_entry_id(package) else {
        return Ok(plan);
    };
    let Some(cli_program) = package
        .nodes
        .get(&entry_id)
        .and_then(|node| node.analysis.cli_program.clone())
    else {
        return Ok(plan);
    };
    plan.uses_cli_runtime = true;
    plan.native_help = radix_module::codegen::cli_ir::native_entry_help(&cli_program);

    match cli_program.mode {
        CliMode::SingleCommand => {
            // The entry node was found above through `cli_program`.
            let Some(entry_node) = package.nodes.get_mut(&entry_id) else {
                return Ok(plan);
            };
            let planned = if mode != CliPlanningMode::Parsed {
                plan_cli_root_entry_check(entry_node, &cli_program, &mut diagnostics)
            } else {
                plan_cli_root_entry(entry_node, &cli_program, argumenta, &mut diagnostics)
            };
            if let Some((records, exit_code)) = planned {
                if mode == CliPlanningMode::NativeProcess {
                    plan.native_cli_record = super::native_cli::plan(entry_node, &cli_program);
                } else {
                    plan.exit_code = exit_code;
                    plan.entry_records.insert(entry_node.path.clone(), records);
                }
            }
        }
        CliMode::Subcommand => {
            if mode == CliPlanningMode::NativeProcess {
                plan_native_cli_dispatch(
                    package,
                    &cli_program,
                    &entry_id,
                    &mut plan,
                    &mut diagnostics,
                );
            } else if mode == CliPlanningMode::Check {
                if let Some(entry_records) =
                    plan_cli_subcommand_check(package, &cli_program, &mut diagnostics)
                {
                    plan.entry_records = entry_records;
                }
            } else {
                plan.dispatch = plan_cli_subcommand(
                    package,
                    &cli_program,
                    argumenta,
                    &mut plan.entry_records,
                    &mut diagnostics,
                );
            }
        }
        CliMode::NotCli => {}
    }

    if diagnostics
        .iter()
        .any(|diagnostic| diagnostic.issue() == Some("cli_argument_error"))
    {
        let ir = radix_module::codegen::cli_ir::to_cli_ir(&cli_program);
        let usage = if matches!(cli_program.mode, CliMode::Subcommand) {
            program_entry_id(package)
                .and_then(|id| package.nodes.get(&id))
                .and_then(|node| {
                    let options = planned_cli_options(
                        &node.analysis.interner,
                        cli_program.global_options.iter(),
                    );
                    let mut index = 0;
                    while let Some(argument) = argumenta.get(index) {
                        if argument == "--" {
                            index += 1;
                            break;
                        }
                        let (name, long, inline) = if let Some(name) = argument.strip_prefix("--") {
                            let (name, inline) = name
                                .split_once('=')
                                .map_or((name, false), |(name, _)| (name, true));
                            (name, true, inline)
                        } else if let Some(name) = argument.strip_prefix('-') {
                            (name, false, false)
                        } else {
                            break;
                        };
                        let Some(option) = options.iter().find(|option| {
                            if long {
                                option.option.long.as_deref() == Some(name)
                            } else {
                                option.option.short.as_deref() == Some(name)
                            }
                        }) else {
                            break;
                        };
                        index += if option.option.flag || inline { 1 } else { 2 };
                    }
                    matching_cli_command(
                        &cli_program.commands,
                        argumenta.get(index..).unwrap_or_default(),
                    )
                })
                .and_then(|matched| {
                    ir.commands
                        .iter()
                        .find(|command| command.path == matched.command.path)
                })
                .map(|command| {
                    let (options, operands) =
                        radix_codegen_shared::cli_help::command_bindings(&ir, command);
                    radix_codegen_shared::cli_help::command_help_lines(
                        &ir, command, &options, &operands,
                    )
                    .remove(0)
                })
        } else {
            None
        };
        let usage = usage.or_else(|| {
            radix_codegen_shared::cli_help::root_help_text(&ir)
                .and_then(|text| text.lines().next().map(str::to_owned))
        });
        if let Some(usage) = usage {
            for diagnostic in &mut diagnostics {
                if diagnostic.issue() == Some("cli_argument_error") {
                    diagnostic.message.push_str(&format!("\n{usage}"));
                    diagnostic
                        .args
                        .push(radix_module::diagnostics::DiagnosticArg {
                            name: "usage",
                            value: usage.clone(),
                        });
                }
            }
        }
    }
    if diagnostics.is_empty() {
        Ok(plan)
    } else {
        Err(diagnostics)
    }
}

pub(super) fn plan_cli_root_entry(
    unit: &mut AnalyzedProgramNode,
    cli_program: &CliProgram,
    argumenta: &[String],
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<(CliRecordFieldsByType, Option<i32>)> {
    let diagnostic_count = diagnostics.len();
    if !cli_program.commands.is_empty() {
        diagnostics.push(not_yet_cli_diagnostic(
            &unit.path,
            "CLI subcommand dispatch",
        ));
    }
    if cli_program
        .global_options
        .iter()
        .chain(&cli_program.options)
        .any(|option| !is_package_mir_supported_option(option))
    {
        diagnostics.push(not_yet_cli_diagnostic(
            &unit.path,
            "CLI options beyond root boolean flags and scalar values",
        ));
    }
    let declared_operands = cli_program
        .global_operands
        .iter()
        .chain(&cli_program.operands)
        .collect::<Vec<_>>();
    if has_unsupported_package_mir_operands(declared_operands.iter().copied()) {
        diagnostics.push(not_yet_cli_diagnostic(
            &unit.path,
            "CLI operands beyond supported positional values",
        ));
    }
    if diagnostics.len() != diagnostic_count {
        return None;
    }
    let options = planned_cli_options(
        &unit.analysis.interner,
        cli_program
            .global_options
            .iter()
            .chain(&cli_program.options),
    );
    let operands = planned_cli_operands(&unit.analysis.interner, declared_operands.into_iter());
    let parsed = parse_cli_arguments(unit, &options, &operands, argumenta, diagnostics)?;
    let mut fields = parsed.option_fields;
    fields.extend(cli_operand_record_fields(
        unit,
        &operands,
        &parsed.positionals,
        diagnostics,
        MissingOperandPolicy::Reject,
    )?);
    finish_cli_root_entry(unit, cli_program, fields, diagnostics)
}

/// `faber check --lower` planning for a single-command root entry.
///
/// The argv is a runtime question, so this path uses the same declaration gate as
/// `plan_cli_root_entry` but never parses arguments: options take defaults, false, or `Nil`, and
/// operands take their declared default or a typed placeholder. Returns analysis-local records and
/// an optional constant exit, or `None` with diagnostics for an unsupported declaration/default or
/// missing required record type. Allocation/interner changes remain on failure.
pub(super) fn plan_cli_root_entry_check(
    unit: &mut AnalyzedProgramNode,
    cli_program: &CliProgram,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<(CliRecordFieldsByType, Option<i32>)> {
    let diagnostic_count = diagnostics.len();
    if !cli_program.commands.is_empty() {
        diagnostics.push(not_yet_cli_diagnostic(
            &unit.path,
            "CLI subcommand dispatch",
        ));
    }
    if cli_program
        .global_options
        .iter()
        .chain(&cli_program.options)
        .any(|option| !is_package_mir_supported_option(option))
    {
        diagnostics.push(not_yet_cli_diagnostic(
            &unit.path,
            "CLI options beyond root boolean flags and scalar values",
        ));
    }
    let declared_operands = cli_program
        .global_operands
        .iter()
        .chain(&cli_program.operands)
        .collect::<Vec<_>>();
    if has_unsupported_package_mir_operands(declared_operands.iter().copied()) {
        diagnostics.push(not_yet_cli_diagnostic(
            &unit.path,
            "CLI operands beyond supported positional values",
        ));
    }
    if diagnostics.len() != diagnostic_count {
        return None;
    }
    let options = planned_cli_options(
        &unit.analysis.interner,
        cli_program
            .global_options
            .iter()
            .chain(&cli_program.options),
    );
    let mut fields = options
        .iter()
        .map(|option| cli_option_default_field(unit, option, diagnostics))
        .collect::<Option<Vec<_>>>()?;
    let operands = planned_cli_operands(&unit.analysis.interner, declared_operands.into_iter());
    fields.extend(cli_operand_record_fields(
        unit,
        &operands,
        &[],
        diagnostics,
        MissingOperandPolicy::Check,
    )?);
    finish_cli_root_entry(unit, cli_program, fields, diagnostics)
}

/// Attach completed root fields to the analyzed args-local type and inspect a constant exit.
///
/// A missing record type is acceptable only for empty fields, yielding an empty map. Otherwise it
/// appends a record-surface diagnostic and returns `None`. A present type is used as-is, even for
/// empty fields; the optional exit code distinguishes a known constant from a runtime result.
fn finish_cli_root_entry(
    unit: &mut AnalyzedProgramNode,
    cli_program: &CliProgram,
    fields: Vec<MirRuntimeRecordField>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<(CliRecordFieldsByType, Option<i32>)> {
    let args_name = unit.analysis.hir.entry_args_name;
    let Some(record_ty) = entry_cli_args_type(unit) else {
        if !fields.is_empty() {
            diagnostics.push(not_yet_cli_diagnostic(&unit.path, "CLI argument records"));
            return None;
        }
        let exit_code =
            package_mir_cli_exit_code(cli_program.exit.as_ref(), None, &[], unit, diagnostics);
        return Some((HashMap::new(), exit_code));
    };
    let exit_code = package_mir_cli_exit_code(
        cli_program.exit.as_ref(),
        args_name,
        &fields,
        unit,
        diagnostics,
    );
    Some((HashMap::from([(record_ty, fields)]), exit_code))
}

/// Option field values plus positional tokens left for operand or command planning.
///
/// Fields use the destination unit's symbols; positional strings are owned copies of argv tokens.
/// This is parser output, not proof that positional arity or command routing is valid.
pub(super) struct ParsedCliArguments {
    /// One value per declared option in declaration order, including defaults or `Nil` for absence.
    pub(super) option_fields: Vec<MirRuntimeRecordField>,
    /// Whether each option was explicitly supplied.
    pub(super) supplied: Vec<bool>,
    /// Full-mode positional tokens, or the unparsed suffix in leading mode; excludes the delimiter
    /// when `--` caused parsing to stop. Empty means no positional tokens remain.
    pub(super) positionals: Vec<String>,
    /// Original argv prefix length for destination-analysis reparsing. Full mode reports all
    /// tokens; leading mode excludes a stopping `--`, and reports zero when there are no declared
    /// options.
    pub(super) consumed: usize,
}

/// Pair option declarations with owned binding text from their source interner, in input order.
///
/// The interner must own each `binding_symbol`. Owning the spelling lets another analysis re-intern
/// it without interpreting a source-local symbol in the wrong arena; declarations stay borrowed.
pub(super) fn planned_cli_options<'a>(
    interner: &Interner,
    options: impl Iterator<Item = &'a CliOption>,
) -> Vec<PlannedCliOption<'a>> {
    options
        .map(|option| PlannedCliOption {
            option,
            binding_name: interner.resolve(option.binding_symbol).to_owned(),
        })
        .collect()
}

/// Pair operand declarations with owned binding text from their source interner, in input order.
///
/// The interner must own each `binding_symbol`. The owned spelling can cross analysis boundaries;
/// the borrowed declaration still supplies CLI type, default, and rest posture.
pub(super) fn planned_cli_operands<'a>(
    interner: &Interner,
    operands: impl Iterator<Item = &'a CliOperand>,
) -> Vec<PlannedCliOperand<'a>> {
    operands
        .map(|operand| PlannedCliOperand {
            operand,
            binding_name: interner.resolve(operand.binding_symbol).to_owned(),
        })
        .collect()
}

/// Parse options throughout argv and retain positional tokens in their original order.
///
/// Requires supported declarations and binding names prepared from the owning source interner.
/// Unknown options, missing option values, unsupported defaults, or invalid values append a
/// diagnostic and return `None`. Successful values use the destination unit's interner/type table.
/// A `--` delimiter ends option recognition, including when no options are declared.
pub(super) fn parse_cli_arguments(
    unit: &mut AnalyzedProgramNode,
    options: &[PlannedCliOption<'_>],
    operands: &[PlannedCliOperand<'_>],
    argumenta: &[String],
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<ParsedCliArguments> {
    parse_cli_arguments_with_mode(unit, options, operands, argumenta, diagnostics, false)
}

/// Parse only the global option prefix, leaving the command route and its arguments as a suffix.
///
/// Uses the same conversions and diagnostic failures as `parse_cli_arguments`. The first positional
/// or `--` ends prefix parsing. `consumed` locates the original argv prefix to reparse in a mounted
/// command's analysis; the delimiter itself is excluded from that count.
pub(super) fn parse_leading_cli_options(
    unit: &mut AnalyzedProgramNode,
    options: &[PlannedCliOption<'_>],
    argumenta: &[String],
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<ParsedCliArguments> {
    parse_cli_arguments_with_mode(unit, options, &[], argumenta, diagnostics, true)
}

/// Parse supported long/short option spellings into declaration-ordered record fields.
///
/// `stop_at_first_positional` selects prefix parsing for subcommand dispatch; otherwise options may
/// appear between positionals. Long values accept `--name=value` or a following token; short values
/// use a following token and short names are matched whole, not expanded as flag bundles. Repeated
/// options overwrite the same field, so the last occurrence wins. Flags become true on presence,
/// even when a long spelling includes an inline payload.
///
/// Defaults are constructed before parsing, allowing invalid defaults to refuse even an explicitly
/// supplied option. `--` ends option recognition. Returns `None` with a diagnostic for option
/// match/value/default failures; previously interned values remain in the unit.
pub(super) fn parse_cli_arguments_with_mode(
    unit: &mut AnalyzedProgramNode,
    options: &[PlannedCliOption<'_>],
    operands: &[PlannedCliOperand<'_>],
    argumenta: &[String],
    diagnostics: &mut Vec<Diagnostic>,
    stop_at_first_positional: bool,
) -> Option<ParsedCliArguments> {
    if options.is_empty() && stop_at_first_positional {
        // `--` ends option parsing even when none are declared. Leading mode
        // stops at the first argument, so only a leading `--` is consumed.
        let mut positionals = argumenta.to_vec();
        if let Some(end) = argumenta.iter().position(|argument| argument == "--")
            && (!stop_at_first_positional || end == 0)
        {
            positionals.remove(end);
        }
        return Some(ParsedCliArguments {
            option_fields: Vec::new(),
            supplied: Vec::new(),
            positionals,
            consumed: if stop_at_first_positional {
                0
            } else {
                argumenta.len()
            },
        });
    }

    // Keep a slot for every declared option, including absent nullable values, so repeated options
    // replace values without changing the record's field order.
    let mut option_fields = options
        .iter()
        .map(|option| cli_option_default_field(unit, option, diagnostics))
        .collect::<Option<Vec<_>>>()?;
    let mut positionals = Vec::new();
    let mut supplied = vec![false; options.len()];

    let mut argument_index = 0;
    while argument_index < argumenta.len() {
        let argument = &argumenta[argument_index];
        // Preserve dash-leading operands after the explicit end-of-options marker instead of
        // trying to reinterpret them as option names.
        if argument == "--" {
            positionals.extend(argumenta[argument_index + 1..].iter().cloned());
            return Some(ParsedCliArguments {
                option_fields,
                supplied,
                positionals,
                consumed: if stop_at_first_positional {
                    argument_index
                } else {
                    argumenta.len()
                },
            });
        }
        if let Some(name) = argument.strip_prefix("--") {
            let (name, inline_value) = name
                .split_once('=')
                .map(|(name, value)| (name, Some(value.to_owned())))
                .unwrap_or((name, None));
            let Some(option_index) = options
                .iter()
                .position(|option| option.option.long.as_deref() == Some(name))
            else {
                push_cli_option_match_diagnostic(unit, argument, diagnostics);
                return None;
            };
            let option = &options[option_index];
            supplied[option_index] = true;
            if option.option.flag {
                option_fields[option_index].value =
                    MirRuntimeRecordValue::Operand(MirOperand::Constant(MirConstant::Bool(true)));
                argument_index += 1;
                continue;
            }
            let raw = if let Some(value) = inline_value {
                value
            } else {
                argument_index += 1;
                let Some(value) = argumenta.get(argument_index) else {
                    push_cli_option_missing_value_diagnostic(unit, argument, diagnostics);
                    return None;
                };
                value.clone()
            };
            option_fields[option_index].value = cli_option_value(unit, option, &raw, diagnostics)?;
            argument_index += 1;
            continue;
        }
        if let Some(name) = argument.strip_prefix('-')
            && !name.is_empty()
            && !(operands
                .iter()
                .enumerate()
                .find(|(index, operand)| {
                    *index == positionals.len()
                        || (*index < positionals.len()
                            && cli_operand_consumes_many(operand.operand))
                })
                .is_some_and(|(_, operand)| {
                    matches!(
                        operand.operand.ty,
                        super::CliType::Int | super::CliType::IntList
                    )
                })
                && name.bytes().all(|byte| byte.is_ascii_digit())
                && !options
                    .iter()
                    .any(|option| option.option.short.as_deref() == Some(name)))
        {
            let Some(option_index) = options
                .iter()
                .position(|option| option.option.short.as_deref() == Some(name))
            else {
                push_cli_option_match_diagnostic(unit, argument, diagnostics);
                return None;
            };
            let option = &options[option_index];
            supplied[option_index] = true;
            if option.option.flag {
                option_fields[option_index].value =
                    MirRuntimeRecordValue::Operand(MirOperand::Constant(MirConstant::Bool(true)));
                argument_index += 1;
                continue;
            }
            argument_index += 1;
            let Some(raw) = argumenta.get(argument_index) else {
                push_cli_option_missing_value_diagnostic(unit, argument, diagnostics);
                return None;
            };
            option_fields[option_index].value = cli_option_value(unit, option, raw, diagnostics)?;
            argument_index += 1;
            continue;
        }
        if stop_at_first_positional {
            return Some(ParsedCliArguments {
                option_fields,
                supplied,
                positionals: argumenta[argument_index..].to_vec(),
                consumed: argument_index,
            });
        }
        positionals.push(argument.clone());
        argument_index += 1;
    }

    Some(ParsedCliArguments {
        option_fields,
        supplied,
        positionals,
        consumed: argumenta.len(),
    })
}

/// Construct an absent option's field in the destination analysis.
///
/// Flags use their boolean default, or false for any other/missing default. A non-flag with no
/// default becomes `Nil`, representing a nullable field rather than a missing record field.
/// Other defaults use the supported scalar conversion, returning `None` with an option-default
/// diagnostic on mismatch. The field name and any text payload are interned in `unit`.
pub(super) fn cli_option_default_field(
    unit: &mut AnalyzedProgramNode,
    option: &PlannedCliOption<'_>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<MirRuntimeRecordField> {
    let value = if option.option.flag {
        let value = match &option.option.default {
            Some(CliDefault::Bool(value)) => *value,
            _ => false,
        };
        MirOperand::Constant(MirConstant::Bool(value))
    } else {
        let Some(default) = &option.option.default else {
            return Some(MirRuntimeRecordField {
                name: unit.analysis.interner.intern(&option.binding_name),
                value: MirRuntimeRecordValue::Operand(MirOperand::Constant(MirConstant::Nil)),
            });
        };
        cli_default_value(unit, &option.option.ty, default).or_else(|| {
            push_cli_option_default_diagnostic(unit, option, diagnostics);
            None
        })?
    };
    Some(MirRuntimeRecordField {
        name: unit.analysis.interner.intern(&option.binding_name),
        value: MirRuntimeRecordValue::Operand(value),
    })
}

/// Append a file-scoped refusal for an unrecognized option token.
///
/// The token is included in the usage message; argv has no source span.
pub(super) fn push_cli_option_match_diagnostic(
    unit: &AnalyzedProgramNode,
    option: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    diagnostics.push(
        crate::package_diagnostic_error(format!("unknown option '{option}'"))
            .with_file(unit.path.display().to_string())
            .with_arg("issue", "cli_argument_error")
            .with_arg("option", option)
            .with_arg("exit_class", "usage"),
    );
}

/// Append a file-scoped refusal for an option lacking its following value.
///
/// The spelling is included in the usage message; parsing stops after this diagnostic.
pub(super) fn push_cli_option_missing_value_diagnostic(
    unit: &AnalyzedProgramNode,
    option: &str,
    diagnostics: &mut Vec<Diagnostic>,
) {
    diagnostics.push(
        crate::package_diagnostic_error(format!("missing value for {option}"))
            .with_file(unit.path.display().to_string())
            .with_arg("issue", "cli_argument_error")
            .with_arg("option", option)
            .with_arg("exit_class", "usage"),
    );
}

/// Choose a command from argv and build root/command records plus a lowering dispatch target.
///
/// Checks the shared supported surface, parses global options only before the route, and chooses
/// the longest matching command path or alias. Global positional operands precede command operands
/// in the post-route arguments. Mounted commands reparse the global option prefix in their own
/// analysis, so all field symbols and text payloads use the destination interner.
///
/// Updates `entry_records` with analysis-local record types and returns an optional rewrite for a
/// mounted command's record into the entry arena. Returns `None` on diagnosed surface/argument/
/// command failures or silently on missing internal entry/node data. Mutations to records, type
/// tables, and interners are not transactional; callers must discard the plan on diagnostics.
pub(super) fn plan_cli_subcommand(
    package: &mut AnalyzedProgram,
    cli_program: &CliProgram,
    argumenta: &[String],
    entry_records: &mut CliEntryRecords,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<CliDispatchPlan> {
    let entry_path = package.spec.entry.clone();
    if !subcommand_cli_surface_supported(cli_program, &entry_path, diagnostics) {
        return None;
    }

    let entry_id = program_entry_id(package)?;
    let global_options = planned_cli_options(
        &package.nodes.get(&entry_id)?.analysis.interner,
        cli_program.global_options.iter(),
    );
    let global_operands = planned_cli_operands(
        &package.nodes.get(&entry_id)?.analysis.interner,
        cli_program.global_operands.iter(),
    );
    // Only the leading prefix belongs to the root parser; scanning the whole argv here would
    // mistake command-local option names for undeclared global options.
    let parsed_globals = parse_leading_cli_options(
        package.nodes.get_mut(&entry_id)?,
        &global_options,
        argumenta,
        diagnostics,
    )?;
    let command_argumenta = parsed_globals.positionals;

    let Some(command_match) = matching_cli_command(&cli_program.commands, &command_argumenta)
    else {
        diagnostics.push(
            crate::package_diagnostic_error(format!(
                "unknown command '{}'",
                command_argumenta.join(" ")
            ))
            .with_file(entry_path.display().to_string())
            .with_arg("issue", "cli_argument_error")
            .with_arg("exit_class", "usage"),
        );
        return None;
    };
    let command_args = &command_argumenta[command_match.consumed..];
    let command = command_match.command;
    let Some(unit_id) = command_unit_id(package, command) else {
        diagnostics.push(
            crate::package_diagnostic_error(format!(
                "package MIR could not resolve CLI command module for `{}`",
                command.path.join(" ")
            ))
            .with_file(entry_path.display().to_string()),
        );
        return None;
    };
    let target_command = command_in_unit(package.nodes.get(&unit_id)?, command)
        .cloned()
        .unwrap_or_else(|| command.clone());
    let entry_args_ty = package.nodes.get(&entry_id).and_then(entry_cli_args_type);
    if let Some(args_ty) = entry_args_ty {
        let mut entry_fields = parsed_globals.option_fields.clone();
        let entry_options = planned_cli_options(
            &package.nodes.get(&entry_id)?.analysis.interner,
            cli_program
                .global_options
                .iter()
                .chain(command.options.iter()),
        );
        let entry_operands = planned_cli_operands(
            &package.nodes.get(&entry_id)?.analysis.interner,
            cli_program
                .global_operands
                .iter()
                .chain(command.operands.iter()),
        );
        let parsed_command = parse_cli_arguments(
            package.nodes.get_mut(&entry_id)?,
            &entry_options,
            &entry_operands,
            command_args,
            diagnostics,
        )?;
        for index in 0..global_options.len() {
            if parsed_command.supplied[index] {
                entry_fields[index] = parsed_command.option_fields[index].clone();
            }
        }
        let global_operand_args_len =
            cli_operand_consumed_len(&global_operands, &parsed_command.positionals);
        entry_fields.extend(cli_operand_record_fields(
            package.nodes.get_mut(&entry_id)?,
            &global_operands,
            &parsed_command.positionals[..global_operand_args_len],
            diagnostics,
            MissingOperandPolicy::Reject,
        )?);
        if !entry_fields.is_empty() {
            entry_records
                .entry(package.nodes.get(&entry_id)?.path.clone())
                .or_default()
                .insert(args_ty, entry_fields);
        }
    }
    let mut record_type_rewrite = selected_command_record_type_rewrite(
        package,
        &unit_id,
        &target_command,
        &global_options,
        &global_operands,
    );
    let unit = package.nodes.get_mut(&unit_id)?;
    let unit_path = unit.path.clone();
    let global_fields = if unit_id == entry_id {
        parsed_globals.option_fields
    } else {
        let global_argumenta = &argumenta[..parsed_globals.consumed];
        parse_cli_arguments(unit, &global_options, &[], global_argumenta, diagnostics)?
            .option_fields
    };
    let record_fields = match plan_cli_command_records(
        unit,
        &target_command,
        command_args,
        global_fields,
        &global_options,
        &global_operands,
        diagnostics,
    )? {
        CliCommandRecordPlan::NoRecord => None,
        CliCommandRecordPlan::Record(fields) => Some(fields),
    };
    // Runtime aggregate values carry their own types in addition to the record's field types.
    // Import those as well, or byte/rest-list construction would retain command-local arena IDs.
    if let (Some(rewrite), Some(fields)) = (&mut record_type_rewrite, &record_fields) {
        add_cli_runtime_field_type_rewrites(package, &unit_id, &entry_id, rewrite, fields);
    }
    if let Some(fields) = record_fields {
        entry_records
            .entry(unit_path.clone())
            .or_default()
            .extend(fields);
    }

    Some(CliDispatchPlan {
        unit_path,
        function: target_command.function_symbol,
        record_type_rewrite,
    })
}

/// Plan a native process entry that dispatches one same-unit subcommand at runtime.
///
/// Applies the shared subcommand surface and default-validation gates. Each command with an args
/// binding contributes a field descriptor keyed by its command function symbol; the route
/// descriptor lists global options and every command's spelling and aliases in declaration order.
/// Nested routes, mounted commands, unsupported defaults, and commands whose record type is
/// missing are refused by name.
fn plan_native_cli_dispatch(
    package: &mut AnalyzedProgram,
    cli_program: &CliProgram,
    entry_id: &ModuleId,
    plan: &mut CliPackagePlan,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let entry_path = package.spec.entry.clone();
    if !subcommand_cli_surface_supported(cli_program, &entry_path, diagnostics) {
        return;
    }
    if cli_program
        .commands
        .iter()
        .any(|command| command.path.len() != 1)
    {
        diagnostics.push(not_yet_cli_diagnostic(
            &entry_path,
            "nested CLI command routes in native dispatch",
        ));
        return;
    }
    if cli_program
        .commands
        .iter()
        .any(|command| command_unit_id(package, command).as_ref() != Some(entry_id))
    {
        diagnostics.push(not_yet_cli_diagnostic(
            &entry_path,
            "mounted CLI command records in native dispatch",
        ));
        return;
    }
    if plan_cli_subcommand_check(package, cli_program, diagnostics).is_none() {
        return;
    }
    let Some(entry) = package.nodes.get_mut(entry_id) else {
        return;
    };
    let subcommand_provider = entry
        .analysis
        .interner
        .intern(radix_module::runtime_contract::clif_cli::SUBCOMMAND_RECORD_PROVIDER);
    for command in &cli_program.commands {
        if command.args_binding.is_none() {
            continue;
        }
        let Some(record_ty) = command_cli_args_type(entry, command) else {
            diagnostics.push(not_yet_cli_diagnostic(&entry_path, "CLI argument records"));
            return;
        };
        let descriptor =
            super::native_cli::command_descriptor(&entry.analysis.interner, cli_program, command);
        let descriptor = entry.analysis.interner.intern(&descriptor);
        plan.native_cli_records.insert(
            command.function_symbol,
            (record_ty, subcommand_provider, descriptor),
        );
    }
    let routes = cli_program
        .commands
        .iter()
        .map(|command| {
            let mut tokens = command.path.clone();
            tokens.extend(command.aliases.iter().cloned());
            tokens
        })
        .collect::<Vec<_>>();
    let route_descriptor = super::native_cli::route_descriptor(
        &entry.analysis.interner,
        cli_program,
        routes.iter().map(Vec::as_slice),
    );
    plan.native_cli_dispatch = Some(NativeCliDispatch {
        provider: entry
            .analysis
            .interner
            .intern(radix_module::runtime_contract::clif_cli::DISPATCH_PROVIDER),
        route: entry.analysis.interner.intern(&route_descriptor),
        commands: cli_program
            .commands
            .iter()
            .map(|command| command.function.clone())
            .collect(),
    });
}

/// `faber check --lower` planning for a subcommand root entry.
///
/// Uses the same declaration gate as `plan_cli_subcommand` but never parses argv or matches a
/// command. Global options use defaults, false, or `Nil`; operands use defaults/placeholders. Each
/// command declaring an args binding gets its own analysis-local record. No dispatch is installed:
/// semantic CLI analysis requires the subcommand root body to be empty.
///
/// Returns `None` on diagnosed surface/default/record failures or missing internal node lookups;
/// returns a possibly empty path/type-keyed record map otherwise. Unlike parsed dispatch, this path
/// does not create the selected-command type rewrite. Interner/type changes remain on failure.
pub(super) fn plan_cli_subcommand_check(
    package: &mut AnalyzedProgram,
    cli_program: &CliProgram,
    diagnostics: &mut Vec<Diagnostic>,
) -> Option<CliEntryRecords> {
    let entry_path = package.spec.entry.clone();
    if !subcommand_cli_surface_supported(cli_program, &entry_path, diagnostics) {
        return None;
    }

    let entry_id = program_entry_id(package)?;
    let global_options = planned_cli_options(
        &package.nodes.get(&entry_id)?.analysis.interner,
        cli_program.global_options.iter(),
    );
    let global_operands = planned_cli_operands(
        &package.nodes.get(&entry_id)?.analysis.interner,
        cli_program.global_operands.iter(),
    );
    let mut entry_records = CliEntryRecords::new();

    let entry_unit = package.nodes.get_mut(&entry_id)?;
    let mut entry_fields = global_options
        .iter()
        .map(|option| cli_option_default_field(entry_unit, option, diagnostics))
        .collect::<Option<Vec<_>>>()?;
    entry_fields.extend(cli_operand_record_fields(
        entry_unit,
        &global_operands,
        &[],
        diagnostics,
        MissingOperandPolicy::Check,
    )?);
    if let Some(record_ty) = entry_cli_args_type(entry_unit)
        && !entry_fields.is_empty()
    {
        entry_records
            .entry(entry_unit.path.clone())
            .or_default()
            .insert(record_ty, entry_fields);
    }

    for command in &cli_program.commands {
        // A command with no args binding takes no argument record; planning the
        // global fields for it would trip the `CLI argument records` rejection.
        if command.args_binding.is_none() {
            continue;
        }
        let Some(unit_id) = command_unit_id(package, command) else {
            diagnostics.push(
                crate::package_diagnostic_error(format!(
                    "package MIR could not resolve CLI command module for `{}`",
                    command.path.join(" ")
                ))
                .with_file(entry_path.display().to_string()),
            );
            return None;
        };
        let target_command = command_in_unit(package.nodes.get(&unit_id)?, command)
            .cloned()
            .unwrap_or_else(|| command.clone());
        let unit = package.nodes.get_mut(&unit_id)?;
        let unit_path = unit.path.clone();
        let record_fields = plan_cli_command_records_check(
            unit,
            &target_command,
            &global_options,
            &global_operands,
            diagnostics,
        )?;
        if let CliCommandRecordPlan::Record(fields) = record_fields {
            entry_records.entry(unit_path).or_default().extend(fields);
        }
    }

    Some(entry_records)
}

/// Validate the subcommand CLI surface this planner can dispatch, pushing one
/// unsupported-surface diagnostic for each part it cannot. Returns `false`
/// when any diagnostic was pushed.
fn subcommand_cli_surface_supported(
    cli_program: &CliProgram,
    entry_path: &std::path::Path,
    diagnostics: &mut Vec<Diagnostic>,
) -> bool {
    let diagnostic_count = diagnostics.len();
    if cli_program
        .global_options
        .iter()
        .any(|option| !is_package_mir_supported_option(option))
    {
        diagnostics.push(not_yet_cli_diagnostic(
            entry_path,
            "CLI global options beyond boolean flags and scalar values",
        ));
    }
    // Dispatch invokes a command rather than the root body, so root-local fields and a root exit
    // cannot be supplied by this command-record path.
    if !cli_program.options.is_empty() {
        diagnostics.push(not_yet_cli_diagnostic(
            entry_path,
            "root-local CLI options in subcommand mode",
        ));
    }
    if cli_program.commands.iter().any(|command| {
        has_unsupported_package_mir_operands(
            cli_program
                .global_operands
                .iter()
                .chain(command.operands.iter()),
        )
    }) {
        diagnostics.push(not_yet_cli_diagnostic(
            entry_path,
            "CLI command operands beyond supported positional values",
        ));
    }
    if !cli_program.operands.is_empty() {
        diagnostics.push(not_yet_cli_diagnostic(
            entry_path,
            "root-local CLI operands in subcommand mode",
        ));
    }
    if cli_program.exit.is_some() {
        diagnostics.push(not_yet_cli_diagnostic(entry_path, "CLI exit expressions"));
    }
    if cli_program
        .commands
        .iter()
        .any(command_has_unsupported_options)
    {
        diagnostics.push(not_yet_cli_diagnostic(
            entry_path,
            "CLI command options beyond boolean flags and scalar values",
        ));
    }
    diagnostics.len() == diagnostic_count
}

/// Count the available positional prefix consumed by an operand declaration list.
///
/// Each scalar consumes at most one supplied token; a rest/list operand consumes the entire
/// remaining slice. Defaults and missing-required diagnostics are deliberately left to value
/// planning. The returned count never exceeds `argumenta.len()`.
pub(super) fn cli_operand_consumed_len(
    operands: &[PlannedCliOperand<'_>],
    argumenta: &[String],
) -> usize {
    let mut consumed = 0;
    for operand in operands {
        if cli_operand_consumes_many(operand.operand) {
            return argumenta.len();
        }
        if consumed < argumenta.len() {
            consumed += 1;
        }
    }
    consumed
}

/// Build a mounted command's complete CLI record shape in the entry analysis.
///
/// The source record type comes from the command's HIR function. Field types are constructed in
/// global-option, command-option, global-operand, command-operand order; the resulting record type
/// is name-keyed, not an ordered field vector. Nullable non-flag options are wrapped in an option
/// type. Field names are re-interned into the entry, and field/record types allocated there.
/// Returns `None` for same-analysis dispatch or missing entry, command node, or args type, without
/// diagnostics. A rewrite pair uses a command-local source ID and an entry-local destination ID.
pub(super) fn selected_command_record_type_rewrite(
    package: &mut AnalyzedProgram,
    unit_id: &ModuleId,
    command: &CliCommand,
    global_options: &[PlannedCliOption<'_>],
    global_operands: &[PlannedCliOperand<'_>],
) -> Option<CliRecordTypeRewrite> {
    let entry_id = program_entry_id(package)?;
    if &entry_id == unit_id {
        return None;
    }
    let unit = package.nodes.get(unit_id)?;
    let from = command_cli_args_type(unit, command)?;
    let field_names = global_options
        .iter()
        .map(|option| {
            (
                option.binding_name.clone(),
                option.option.ty.clone(),
                false,
                cli_option_is_nullable(option.option),
            )
        })
        .chain(command.options.iter().map(|option| {
            let name = unit
                .analysis
                .interner
                .resolve(option.binding_symbol)
                .to_owned();
            (
                name,
                option.ty.clone(),
                false,
                cli_option_is_nullable(option),
            )
        }))
        .chain(global_operands.iter().map(|operand| {
            (
                operand.binding_name.clone(),
                operand.operand.ty.clone(),
                operand.operand.rest,
                false,
            )
        }))
        .chain(command.operands.iter().map(|operand| {
            let name = unit
                .analysis
                .interner
                .resolve(operand.binding_symbol)
                .to_owned();
            (name, operand.ty.clone(), operand.rest, false)
        }))
        .collect::<Vec<_>>();
    let entry = package.nodes.get_mut(&entry_id)?;
    let mut fields = Vec::new();
    for (name, ty, rest, nullable) in field_names {
        let symbol = entry.analysis.interner.intern(&name);
        let mut ty = cli_record_type(&mut entry.analysis.types, &ty, rest);
        if nullable {
            ty = entry.analysis.types.option(ty);
        }
        fields.push((symbol, ty));
    }
    let to = entry.analysis.types.record(fields);
    Some(CliRecordTypeRewrite {
        types: vec![(from, to)],
    })
}

/// Extend a mounted command's rewrite with aggregate types carried by its runtime field values.
///
/// Imports from `unit_id` into `entry_id`, using fields whose type IDs belong to the source unit.
/// Same-unit dispatch and missing nodes are no-ops. The source node is temporarily removed to
/// permit disjoint borrows, then restored on all normal return paths; target types may grow.
pub(super) fn add_cli_runtime_field_type_rewrites(
    package: &mut AnalyzedProgram,
    unit_id: &ModuleId,
    entry_id: &ModuleId,
    rewrite: &mut CliRecordTypeRewrite,
    fields_by_type: &CliRecordFieldsByType,
) {
    if unit_id == entry_id {
        return;
    }
    // Temporarily move the unit out so its type table can be borrowed
    // immutably alongside the entry's mutable type table; it is restored below
    // and on the not-found early return.
    let Some(source) = package.nodes.remove(unit_id) else {
        return;
    };
    let Some(entry) = package.nodes.get_mut(entry_id) else {
        package.nodes.insert(unit_id.clone(), source);
        return;
    };
    let mut imported = HashMap::new();
    add_runtime_field_type_rewrites(
        &source.analysis.types,
        &mut entry.analysis.types,
        rewrite,
        fields_by_type,
        &mut imported,
    );
    package.nodes.insert(unit_id.clone(), source);
}

/// Import explicit array/row value types and append nontrivial source-to-target rewrites.
///
/// `fields_by_type` and cache keys use `source_types`; cache values and rewrite destinations use
/// `target_types`. Scalar operands carry no explicit type here and need no entry. Record keys are
/// visited in numerical order to keep target allocation independent of hash iteration. Reuse the
/// cache only for this source/target pair; invalid source IDs panic through the type-table lookup.
pub(super) fn add_runtime_field_type_rewrites(
    source_types: &TypeTable,
    target_types: &mut TypeTable,
    rewrite: &mut CliRecordTypeRewrite,
    fields_by_type: &CliRecordFieldsByType,
    imported: &mut HashMap<TypeId, TypeId>,
) {
    // Importing interns into the target type table: walk the std `HashMap`
    // in type-id order, never in its per-process seeded order.
    let mut locals: Vec<_> = fields_by_type.iter().collect();
    locals.sort_by_key(|(ty, _)| ty.0);
    for (_, fields) in locals {
        for field in fields {
            if let MirRuntimeRecordValue::Array { ty, .. }
            | MirRuntimeRecordValue::Rows { ty, .. } = &field.value
            {
                let source = ty.semantic_id();
                let target = import_semantic_type(source_types, target_types, source, imported);
                push_type_rewrite(&mut rewrite.types, source, target);
            }
        }
    }
}

/// Append a rewrite only when its numeric IDs differ and its source is not already present.
///
/// The first mapping for a source wins, even if a later destination differs. This helper compares
/// IDs only: callers establish their arena meanings and apply any separate package import remap.
pub(super) fn push_type_rewrite(
    rewrites: &mut Vec<(TypeId, TypeId)>,
    source: TypeId,
    target: TypeId,
) {
    if source == target || rewrites.iter().any(|(existing, _)| *existing == source) {
        return;
    }
    rewrites.push((source, target));
}

/// Import a type into another arena without nominal or interner remapping.
///
/// Uses `import_semantic_type_with_nominal` with no context. Source symbols and definition IDs are
/// retained, so callers must already have compatible identities or use the context-aware importer.
/// The cache belongs exclusively to this source/target pair and is populated for recursively
/// imported types. The target may grow; no diagnostic or validation is produced.
///
/// # Panics
/// Panics for out-of-bounds source types or visited indices, including nested references.
pub(crate) fn import_semantic_type(
    source: &TypeTable,
    target: &mut TypeTable,
    ty: TypeId,
    imported: &mut HashMap<TypeId, TypeId>,
) -> TypeId {
    import_semantic_type_with_nominal(source, target, ty, imported, None)
}

/// Cross-analysis identity and symbol maps used while importing into the entry type table.
///
/// A source nominal and the consumer's imported view should share one target semantic type. Build
/// `nominal_map` from the coherent source resolver and module identity before source lowering
/// mutates them. All destination types belong to the target table, and all destination symbols to
/// its companion interner. Missing map entries retain the individual import arm's fallback; this
/// carrier does not validate map completeness or identity consistency.
pub(super) struct NominalImportContext<'a> {
    /// Source nominal `DefId` → unified entry `TypeId`.
    pub nominal_map: &'a HashMap<DefId, TypeId>,
    /// Source nominal/variant `DefId` → merged destination, so interned nominal types
    /// carry the same `DefId` as remapped aggregates and projections.
    pub def_remap: &'a HashMap<DefId, DefId>,
    /// Source nominal `DefId` → (kind, export name). Intern falls back to
    /// `shared_nominals` so leftover unions unify by name instead of minting
    /// a colliding `Type::Enum(source-local DefId)`.
    pub source_names: &'a HashMap<DefId, (InterfaceNominalKind, String)>,
    /// Previously interned sibling/library nominals keyed by (kind, name).
    pub shared_nominals: &'a HashMap<(InterfaceNominalKind, String), TypeId>,
    /// Source param symbol → merged-interner symbol. Param symbols are
    /// interner-local; without the by-name re-intern a generic size literal
    /// (`Param("2")`) lands as the merged interner's unrelated symbol and
    /// forwarded type args on merged generic calls garble.
    pub param_symbols: &'a HashMap<Symbol, Symbol>,
    /// Source record field-name symbol → merged-interner symbol. Record
    /// field identities live in the type arena (`Type::Record`), not in a
    /// validation metadata map, so the import re-interns them by name —
    /// after package text remapping the merged program's record aggregates
    /// and field projections carry merged-interner symbols, and a record
    /// imported with source-local symbols would fail re-validation with
    /// unknown/missing field diagnostics.
    pub record_field_symbols: &'a HashMap<Symbol, Symbol>,
}

/// Pre-intern every `Type::Param` and `IndexExpr::Param` symbol of a source
/// type table into the merged interner. Symbols are local to their interner,
/// so even numerically equal source and target symbols require text lookup.
///
/// The source table and interner must come from the same analysis. Returns source-to-target
/// symbols; an empty map means neither arena contained parameters. Only the target interner is
/// mutated.
pub(super) fn intern_param_symbols(
    source_types: &TypeTable,
    source_interner: &Interner,
    target_interner: &mut Interner,
) -> HashMap<Symbol, Symbol> {
    let mut map = HashMap::new();
    let mut intern_by_name =
        |symbol: Symbol| -> Symbol { target_interner.intern(source_interner.resolve(symbol)) };
    for index in 0..source_types.type_count() {
        let type_index = u32::try_from(index).unwrap_or(u32::MAX);
        match source_types.get(TypeId(type_index)) {
            Type::Param(symbol) => {
                let remapped = intern_by_name(*symbol);
                map.insert(*symbol, remapped);
            }
            Type::Applied(_, args) => {
                for arg in args {
                    if let radix_types::AppliedArg::Policy(
                        radix_types::GenericPolicyArg::Policy(symbol)
                        | radix_types::GenericPolicyArg::Param(symbol),
                    ) = arg
                    {
                        let remapped = intern_by_name(*symbol);
                        map.insert(*symbol, remapped);
                    }
                }
            }
            _ => {}
        }
    }
    // Shape dims (`tensor<f32, [D, Q]>`) are index params, a separate symbol
    // population from type params; remap both by name.
    for index in 0..source_types.index_count() {
        let index_id = u32::try_from(index).unwrap_or(u32::MAX);
        if let IndexExpr::Param(symbol) =
            source_types.get_index(radix_module::semantic::IndexId(index_id))
        {
            let remapped = intern_by_name(*symbol);
            map.insert(*symbol, remapped);
        }
    }
    map
}

/// Pre-intern every `Type::Record` field-name symbol of a source type table
/// into the merged interner; the import's `Type::Record` arm then re-interns
/// field names through this map so imported records validate against the
/// text-remapped merged program.
///
/// Source symbols must belong to `source_interner`. Returns a source-to-target symbol map (empty
/// for no records), mutating only the target interner; repeated field names share one target
/// symbol.
pub(super) fn intern_record_field_symbols(
    source_types: &TypeTable,
    source_interner: &Interner,
    target_interner: &mut Interner,
) -> HashMap<Symbol, Symbol> {
    let mut map = HashMap::new();
    for index in 0..source_types.type_count() {
        let type_index = u32::try_from(index).unwrap_or(u32::MAX);
        let Type::Record(fields) = source_types.get(TypeId(type_index)) else {
            continue;
        };
        for name in fields.keys() {
            let remapped = target_interner.intern(source_interner.resolve(*name));
            map.insert(*name, remapped);
        }
    }
    map
}

/// Build source nominal `DefId` to entry `TypeId` mappings before source lowering.
///
/// Inputs must describe one source analysis; `source_identity == None` means no module identity is
/// available. Resolver-owned home identities take precedence over the source identity, which is
/// used only for names in `source_exports`. Lookup tries the canonical imported key, the name
/// fallback, then `shared_nominals`. Missing source symbols and unmatched unknown-module nominals
/// are omitted, leaving later importing to use its definition remap or unchanged-definition
/// fallback. The entry interner is cloned for lookup, so neither analysis is mutated.
///
/// # Errors
/// Returns a message if all lookups fail for a nominal whose home identity the entry resolver
/// knows. `lower` turns this into a `package_mir_nominal_identity_unknown` diagnostic. A successful
/// map may be partial; it does not prove that every nominal resolved by a canonical key.
///
/// `source_declared` names the nominals the source module declares itself (see
/// [`declared_nominal_defs`]). One of those that the module does not export is private to it: no
/// other module can name it, so it never maps by name to a same-named nominal elsewhere and keeps
/// its own identity. An empty set leaves every nominal eligible for the name fallbacks.
pub(super) fn build_nominal_remap(
    source_types: &TypeTable,
    source_interner: &Interner,
    source_resolver: &Resolver,
    source_identity: Option<&InterfaceLibraryIdentity>,
    source_exports: &BTreeSet<String>,
    source_declared: &HashSet<DefId>,
    entry: &AnalyzedModule,
    shared_nominals: &HashMap<(InterfaceNominalKind, String), TypeId>,
) -> Result<HashMap<DefId, TypeId>, String> {
    let mut map = HashMap::new();
    let mut target_interner = entry.interner.clone();
    for index in 0..source_types.type_count() {
        let type_index = u32::try_from(index).unwrap_or(u32::MAX);
        let kind = match source_types.get(TypeId(type_index)) {
            Type::Struct(def_id) => Some((*def_id, InterfaceNominalKind::Struct)),
            Type::Enum(def_id) => Some((*def_id, InterfaceNominalKind::Enum)),
            Type::Interface(def_id) => Some((*def_id, InterfaceNominalKind::Interface)),
            _ => None,
        };
        let Some((def_id, kind)) = kind else {
            continue;
        };
        if map.contains_key(&def_id) {
            continue;
        }
        let Some(symbol) = source_resolver.get_symbol(def_id) else {
            continue;
        };
        let name_text = source_interner.resolve(symbol.name);
        if source_declared.contains(&def_id) && !source_exports.contains(name_text) {
            continue;
        }
        let name = target_interner.intern(name_text);
        let home_identity = source_resolver.nominal_module_identity(def_id).or_else(|| {
            source_exports
                .contains(name_text)
                .then(|| source_identity.cloned())
                .flatten()
        });
        if let Some(entry_ty) = entry
            .resolver
            .imported_nominal_type_by_identity(kind, home_identity.as_ref(), name)
            .or_else(|| fallback_entry_nominal_type(entry, kind, name, name_text))
            .or_else(|| shared_nominals.get(&(kind, name_text.to_owned())).copied())
        {
            map.insert(def_id, entry_ty);
        } else if home_identity
            .as_ref()
            .is_some_and(|identity| entry.resolver.canonical_identity_known(identity))
        {
            return Err(format!(
                "identity-bearing nominal `{name_text}` (kind {kind:?}) from module `{}` is not known to the entry analysis; it must not retain a source-local identity",
                home_identity
                    .as_ref()
                    .map(InterfaceLibraryIdentity::display_key)
                    .unwrap_or_default(),
            ));
        }
    }
    Ok(map)
}

/// Build source-to-entry enum-variant `DefId` mappings through their parent enums.
///
/// Resolve each parent by module identity and export name, then by the nominal name/shared
/// fallback; resolve its child in the entry resolver by variant name. A parent that only the
/// shared-nominal fallback knows has no resolver children, so its child resolves through
/// `shared_variants` instead (see [`record_shared_variants`]), keeping one destination per
/// `(enum, variant)` spelling across every unit that interns that enum. Source symbols and resolver
/// must agree, and shared type IDs must belong to `entry.types`. Missing symbols or unmatched enums
/// with unknown home identities are omitted. Lookups clone the entry interner and do not mutate
/// either analysis.
///
/// # Errors
/// Returns a message when a known home identity cannot resolve the parent enum or its named child.
/// `lower` reports it as `package_mir_variant_identity_unknown`; success may still be a partial
/// map.
///
/// The second map carries each resolved parent enum's source `DefId` to the entry's. An enum that
/// the source analysis never interned as a type has no `nominal_map` entry, yet its variants'
/// parent metadata still has to land on the entry's enum. The third map carries each source
/// variant's parent and `(enum spelling, variant spelling)` for the shared-variant record.
pub(super) fn build_variant_remap(
    source_interner: &Interner,
    source_resolver: &Resolver,
    source_identity: Option<&InterfaceLibraryIdentity>,
    source_exports: &BTreeSet<String>,
    entry: &AnalyzedModule,
    shared_nominals: &HashMap<(InterfaceNominalKind, String), TypeId>,
    shared_variants: &HashMap<((InterfaceNominalKind, String), String), DefId>,
) -> Result<VariantRemaps, String> {
    let mut remaps = VariantRemaps::default();
    let mut target_interner = entry.interner.clone();
    for (variant_def, enum_def) in source_resolver.variant_parents_all() {
        let Some(variant_symbol) = source_resolver.get_symbol(variant_def) else {
            continue;
        };
        let Some(enum_symbol) = source_resolver.get_symbol(enum_def) else {
            continue;
        };
        let enum_name_text = source_interner.resolve(enum_symbol.name);
        let variant_name_text = source_interner.resolve(variant_symbol.name);
        remaps.names.insert(
            variant_def,
            (
                enum_def,
                enum_name_text.to_owned(),
                variant_name_text.to_owned(),
            ),
        );
        let enum_name = target_interner.intern(enum_name_text);
        let enum_home = source_resolver
            .nominal_module_identity(enum_def)
            .or_else(|| {
                source_exports
                    .contains(enum_name_text)
                    .then(|| source_identity.cloned())
                    .flatten()
            });
        let identity_known = enum_home
            .as_ref()
            .is_some_and(|identity| entry.resolver.canonical_identity_known(identity));
        // `true` only when the shared-nominal fallback supplied the parent: such a parent
        // has no resolver children, so the child comes from the shared-variant record.
        let (entry_enum_def, shared_parent) = match entry
            .resolver
            .imported_nominal_def_id(InterfaceNominalKind::Enum, enum_home.as_ref(), enum_name)
            .or_else(|| {
                fallback_entry_nominal_type(
                    entry,
                    InterfaceNominalKind::Enum,
                    enum_name,
                    enum_name_text,
                )
                .and_then(|ty| match entry.types.get(ty) {
                    Type::Enum(def) => Some(*def),
                    _ => None,
                })
            }) {
            Some(def) => (def, false),
            None => {
                let Some(def) = shared_nominals
                    .get(&(InterfaceNominalKind::Enum, enum_name_text.to_owned()))
                    .copied()
                    .and_then(|ty| match entry.types.get(ty) {
                        Type::Enum(def) => Some(*def),
                        _ => None,
                    })
                else {
                    if identity_known {
                        return Err(format!(
                            "identity-bearing enum `{enum_name_text}` (module `{}`) is not known to the entry analysis; variant `{variant_name_text}` must not retain a source-local identity",
                            enum_home
                                .as_ref()
                                .map(InterfaceLibraryIdentity::display_key)
                                .unwrap_or_default(),
                        ));
                    }
                    continue;
                };
                (def, true)
            }
        };
        let variant_name = target_interner.intern(variant_name_text);
        let entry_variant_def = entry
            .resolver
            .variant_child(entry_enum_def, variant_name)
            .or_else(|| {
                shared_parent
                    .then(|| {
                        shared_variants
                            .get(&(
                                (InterfaceNominalKind::Enum, enum_name_text.to_owned()),
                                variant_name_text.to_owned(),
                            ))
                            .copied()
                    })
                    .flatten()
            });
        if let Some(entry_variant_def) = entry_variant_def {
            remaps.variants.insert(variant_def, entry_variant_def);
            remaps.enums.insert(enum_def, entry_enum_def);
        } else if identity_known {
            return Err(format!(
                "identity-bearing enum `{enum_name_text}` variant `{variant_name_text}` is not resolvable in the consumer analysis; it must not retain a source-local identity",
            ));
        }
    }
    Ok(remaps)
}

/// The variant remap tables one source unit contributes to a package link.
#[derive(Default)]
pub(super) struct VariantRemaps {
    /// Source variant definition to destination; unmapped variants are absent.
    pub variants: HashMap<DefId, DefId>,
    /// Source enum definition to destination, for every parent that resolved.
    pub enums: HashMap<DefId, DefId>,
    /// Source variant definition to its parent and `(enum spelling, variant spelling)`.
    pub names: HashMap<DefId, (DefId, String, String)>,
}

/// Remember destination variant identities by `(enum, variant)` spelling for later source units.
///
/// `source_names` and `names` describe the same source, and `variant_remap` is that unit's
/// completed remap: every destination is already final. Only variants whose parent enum is a
/// recordable shared nominal are kept, so a private enum never shares its variants by name.
/// Existing entries win, mirroring [`record_shared_nominals`].
pub(super) fn record_shared_variants(
    source_names: &HashMap<DefId, (InterfaceNominalKind, String)>,
    names: &HashMap<DefId, (DefId, String, String)>,
    variant_remap: &HashMap<DefId, DefId>,
    shared: &mut HashMap<((InterfaceNominalKind, String), String), DefId>,
) {
    for (variant_def, (enum_def, enum_name, variant_name)) in names {
        if !source_names.contains_key(enum_def) {
            continue;
        }
        let Some(dest) = variant_remap.get(variant_def) else {
            continue;
        };
        shared
            .entry((
                (InterfaceNominalKind::Enum, enum_name.clone()),
                variant_name.clone(),
            ))
            .or_insert(*dest);
    }
}

/// The struct, enum and interface definitions a module declares itself, read from its HIR.
///
/// Imported nominals are absent: they have no item in the importing module's HIR.
pub(super) fn declared_nominal_defs(hir: &HirModule) -> HashSet<DefId> {
    hir.items
        .iter()
        .filter(|item| {
            matches!(
                item.kind,
                HirItemKind::Struct(_) | HirItemKind::Enum(_) | HirItemKind::Interface(_)
            )
        })
        .map(|item| item.def_id)
        .collect()
}

/// Find a target nominal when nested field/error types lack a directly imported module identity.
///
/// `name` is a lookup symbol from the entry interner or its extended lookup clone; `name_text` is
/// used for the type-table scan. Prefer an unambiguous name-keyed imported nominal, otherwise
/// accept exactly one same-kind type-table entry whose resolver symbol has that text. `None` means
/// absent or ambiguous, not a canonical match.
fn fallback_entry_nominal_type(
    entry: &AnalyzedModule,
    kind: InterfaceNominalKind,
    name: Symbol,
    name_text: &str,
) -> Option<TypeId> {
    if !entry
        .resolver
        .imported_nominal_type_is_ambiguous(kind, name)
        && let Some(ty) = entry.resolver.imported_nominal_type(kind, name)
    {
        return Some(ty);
    }
    let expected = match kind {
        InterfaceNominalKind::Struct => SymbolKind::Struct,
        InterfaceNominalKind::Enum => SymbolKind::Enum,
        InterfaceNominalKind::Interface => SymbolKind::Interface,
    };
    let mut found = None;
    for index in 0..entry.types.type_count() {
        let ty = TypeId(u32::try_from(index).unwrap_or(u32::MAX));
        let def_id = match (kind, entry.types.get(ty)) {
            (InterfaceNominalKind::Struct, Type::Struct(def_id))
            | (InterfaceNominalKind::Enum, Type::Enum(def_id))
            | (InterfaceNominalKind::Interface, Type::Interface(def_id)) => *def_id,
            _ => continue,
        };
        let Some(symbol) = entry.resolver.get_symbol(def_id) else {
            continue;
        };
        if symbol.kind != expected {
            continue;
        }
        if entry.interner.resolve(symbol.name) != name_text {
            continue;
        }
        if found.is_some_and(|existing| existing != ty) {
            return None;
        }
        found = Some(ty);
    }
    found
}

/// Remember imported nominal types by kind and name for later source analyses.
///
/// `source_names` and `source_types` describe the same source; rewrite destinations belong to the
/// shared target table. Only nominals with both a name and a rewrite are recorded. Existing entries
/// win, so this is a first-import fallback rather than a module-qualified identity check.
pub(super) fn record_shared_nominals(
    source_names: &HashMap<DefId, (InterfaceNominalKind, String)>,
    source_types: &TypeTable,
    type_rewrites: &[(TypeId, TypeId)],
    shared: &mut HashMap<(InterfaceNominalKind, String), TypeId>,
) {
    for index in 0..source_types.type_count() {
        let source_ty = TypeId(u32::try_from(index).unwrap_or(u32::MAX));
        let def_id = match source_types.get(source_ty) {
            Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => *def_id,
            _ => continue,
        };
        let Some((kind, name)) = source_names.get(&def_id) else {
            continue;
        };
        let Some((_, entry_ty)) = type_rewrites.iter().find(|(from, _)| *from == source_ty) else {
            continue;
        };
        shared.entry((*kind, name.clone())).or_insert(*entry_ty);
    }
}

/// Collect source nominal definitions with their type kind and resolver-owned name for lookup.
///
/// All three inputs must belong to one analysis. Only struct, enum, and interface rows participate;
/// rows without resolver symbols are skipped. The first row for each definition wins, and an
/// empty map means no named nominal rows were found. Neither arena is mutated.
///
/// A nominal the module declares (`source_declared`) and does not export (`source_exports`) is
/// left out: it is private to the module, so it must never unify by name with a shared nominal
/// from another module, nor be recorded as one.
pub(super) fn source_nominal_names(
    source_types: &TypeTable,
    source_interner: &Interner,
    source_resolver: &Resolver,
    source_declared: &HashSet<DefId>,
    source_exports: &BTreeSet<String>,
) -> HashMap<DefId, (InterfaceNominalKind, String)> {
    let mut names = HashMap::new();
    for index in 0..source_types.type_count() {
        let ty = TypeId(u32::try_from(index).unwrap_or(u32::MAX));
        let (kind, def_id) = match source_types.get(ty) {
            Type::Struct(def_id) => (InterfaceNominalKind::Struct, *def_id),
            Type::Enum(def_id) => (InterfaceNominalKind::Enum, *def_id),
            Type::Interface(def_id) => (InterfaceNominalKind::Interface, *def_id),
            _ => continue,
        };
        let Some(symbol) = source_resolver.get_symbol(def_id) else {
            continue;
        };
        let name = source_interner.resolve(symbol.name);
        if source_declared.contains(&def_id) && !source_exports.contains(name) {
            continue;
        }
        names
            .entry(def_id)
            .or_insert_with(|| (kind, name.to_owned()));
    }
    names
}

/// Rebuild a source type in the target arena, memoizing each completed source type import.
///
/// `ty` and nested handles must belong to `source`; `imported` must contain only mappings for this
/// source/target pair under the same nominal context. Cached destinations are trusted without
/// inspection. The context maps nominal definitions and parameter/record-field symbols into the
/// target; missing entries retain source identities. Without a context those remaps are absent.
///
/// Containers, function parameter/result types, applied arguments, and compound members recurse.
/// Nominals prefer the canonical/shared map, then `def_remap`. Alias definition IDs, other function
/// signature metadata, and inference/error carriers are retained, not reanalyzed. Interval bounds
/// recurse but the step is rebuilt as the target's default step of one. Index arguments use the
/// limited recursion of `import_index_expr_with_nominal`.
///
/// This extends `target` and the cache, not either interner, and returns a target-local type ID;
/// it does not prove semantic validity or complete identity remapping. The source graph must be
/// acyclic along recursively visited type edges: caching happens after the children are imported.
///
/// # Panics
/// Panics for invalid visited source type/index IDs. A cyclic type graph can exhaust the stack.
pub(super) fn import_semantic_type_with_nominal(
    source: &TypeTable,
    target: &mut TypeTable,
    ty: TypeId,
    imported: &mut HashMap<TypeId, TypeId>,
    nominal: Option<&NominalImportContext<'_>>,
) -> TypeId {
    if let Some(existing) = imported.get(&ty).copied() {
        return existing;
    }
    let imported_ty = match source.get(ty).clone() {
        Type::Rational => target.intern(Type::Rational),
        Type::Primitive(primitive) => target.primitive(primitive),
        Type::TensorEdgePolicy(policy) => target.tensor_edge_policy(policy),
        Type::Array(inner) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            target.ensure_array(inner)
        }
        Type::Complex(inner) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            target.complex(inner)
        }
        Type::BoundedArray { element, capacity } => {
            let element =
                import_semantic_type_with_nominal(source, target, element, imported, nominal);
            let capacity = import_index_expr_with_nominal(source, target, capacity, nominal);
            target.bounded_array(element, capacity)
        }
        Type::RangedArray { element, min, max } => {
            let element =
                import_semantic_type_with_nominal(source, target, element, imported, nominal);
            target.ranged_array(element, min, max)
        }
        Type::BoundedQueue { element, capacity } => {
            let element =
                import_semantic_type_with_nominal(source, target, element, imported, nominal);
            let capacity = import_index_expr_with_nominal(source, target, capacity, nominal);
            target.bounded_queue(element, capacity)
        }
        Type::BoundedStack { element, capacity } => {
            let element =
                import_semantic_type_with_nominal(source, target, element, imported, nominal);
            let capacity = import_index_expr_with_nominal(source, target, capacity, nominal);
            target.bounded_stack(element, capacity)
        }
        Type::BoundedString { capacity } => {
            let capacity = import_index_expr_with_nominal(source, target, capacity, nominal);
            target.bounded_textus(capacity)
        }
        Type::BoundedAscii { capacity } => {
            let capacity = import_index_expr_with_nominal(source, target, capacity, nominal);
            target.bounded_ascii(capacity)
        }
        Type::BoundedBytes { capacity } => {
            let capacity = import_index_expr_with_nominal(source, target, capacity, nominal);
            target.bounded_octeti(capacity)
        }
        Type::SymbolicFloat { sign, exp, mant } => {
            let sign = import_index_expr_with_nominal(source, target, sign, nominal);
            let exp = import_index_expr_with_nominal(source, target, exp, nominal);
            let mant = import_index_expr_with_nominal(source, target, mant, nominal);
            target.symbolic_float(sign, exp, mant)
        }
        Type::SymbolicSigned { width } => {
            let width = import_index_expr_with_nominal(source, target, width, nominal);
            target.symbolic_signed(width)
        }
        Type::SymbolicUnsigned { width } => {
            let width = import_index_expr_with_nominal(source, target, width, nominal);
            target.symbolic_unsigned(width)
        }
        Type::SymbolicBits { width } => {
            let width = import_index_expr_with_nominal(source, target, width, nominal);
            target.symbolic_bits(width)
        }
        Type::SymbolicDecimal { width, scale } => {
            let width = import_index_expr_with_nominal(source, target, width, nominal);
            let scale = import_index_expr_with_nominal(source, target, scale, nominal);
            target.symbolic_decimal(width, scale)
        }
        Type::Map(key, value) => {
            let key = import_semantic_type_with_nominal(source, target, key, imported, nominal);
            let value = import_semantic_type_with_nominal(source, target, value, imported, nominal);
            target.map(key, value)
        }
        Type::Ledger(key, value) => {
            let key = import_semantic_type_with_nominal(source, target, key, imported, nominal);
            let value = import_semantic_type_with_nominal(source, target, value, imported, nominal);
            target.ledger(key, value)
        }
        Type::Record(fields) => {
            let fields = fields
                .into_iter()
                .map(|(name, field_ty)| {
                    // Record field names are interner-local: re-intern through
                    // the prebuilt symbol map so the imported record's field
                    // identities match the text-remapped merged program (the
                    // `param_symbols` law, applied to record fields).
                    let name = nominal
                        .and_then(|context| context.record_field_symbols.get(&name).copied())
                        .unwrap_or(name);
                    (
                        name,
                        import_semantic_type_with_nominal(
                            source, target, field_ty, imported, nominal,
                        ),
                    )
                })
                .collect();
            target.intern(Type::Record(fields))
        }
        Type::Set(inner) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            target.set(inner)
        }
        Type::Promise(inner) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            target.promissum(inner)
        }
        Type::PromiseFailable(success, alternate) => {
            let success =
                import_semantic_type_with_nominal(source, target, success, imported, nominal);
            let alternate =
                import_semantic_type_with_nominal(source, target, alternate, imported, nominal);
            target.promissum_failable(success, alternate)
        }
        Type::Cursor(inner) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            target.cursor(inner)
        }
        Type::Queue(inner) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            target.queue(inner)
        }
        Type::Stack(inner) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            target.stack(inner)
        }
        Type::Heap {
            element,
            capacity,
            direction,
        } => {
            let element =
                import_semantic_type_with_nominal(source, target, element, imported, nominal);
            let capacity = capacity
                .map(|capacity| import_index_expr_with_nominal(source, target, capacity, nominal));
            target.heap(element, capacity, direction)
        }
        Type::AsyncCursor(item, alternate) => {
            let item = import_semantic_type_with_nominal(source, target, item, imported, nominal);
            let alternate =
                import_semantic_type_with_nominal(source, target, alternate, imported, nominal);
            target.async_cursor(item, alternate)
        }
        Type::Tensor(inner, shape) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            let shape = import_index_expr_with_nominal(source, target, shape, nominal);
            target.tensor_with_shape(inner, shape)
        }
        Type::Vector(inner, width) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            let width = import_index_expr_with_nominal(source, target, width, nominal);
            target.vector_with_width(inner, width)
        }
        Type::Matrix(inner, shape) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            let shape = import_index_expr_with_nominal(source, target, shape, nominal);
            target.matrix_with_shape(inner, shape)
        }
        Type::Sparse(inner, shape) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            let shape = import_index_expr_with_nominal(source, target, shape, nominal);
            target.sparsa_with_shape(inner, shape)
        }
        Type::Atomic(inner) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            target.atomic(inner)
        }
        Type::Range(inner, _) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            target.intervallum(inner)
        }
        Type::SizedNumeric(primitive, width) => target.sized_numeric(primitive, width),
        Type::ModularWord(width) => target.intern(Type::ModularWord(width)),
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => target.ranged_int(policy, width, lo, hi),
        Type::WitnessRangedInt {
            policy,
            width,
            lo,
            hi,
        } => {
            let lo = import_index_expr_with_nominal(source, target, lo, nominal);
            let hi = import_index_expr_with_nominal(source, target, hi, nominal);
            target.witness_ranged_int(policy, width, lo, hi)
        }
        Type::Bits(width) => target.bits(width),
        Type::Pages { count } => {
            let count = import_index_expr_with_nominal(source, target, count, nominal);
            target.pages(count)
        }
        Type::SaturatingWord(width) => target.intern(Type::SaturatingWord(width)),
        Type::PolicyFloat(policy, width) => target.intern(Type::PolicyFloat(policy, width)),
        Type::RangedFloat {
            policy,
            width,
            lo,
            hi,
            hi_inclusive,
        } => target.intern(Type::RangedFloat {
            policy,
            width,
            lo,
            hi,
            hi_inclusive,
        }),
        Type::SizedInstant(precision) => target.sized_instans(precision),
        Type::Option(inner) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            target.option(inner)
        }
        Type::Ref(mutability, inner) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            target.reference(mutability, inner)
        }
        Type::Alias(def_id, inner) => {
            let inner = import_semantic_type_with_nominal(source, target, inner, imported, nominal);
            target.intern(Type::Alias(def_id, inner))
        }
        Type::Func(mut sig) => {
            for param in &mut sig.params {
                param.ty =
                    import_semantic_type_with_nominal(source, target, param.ty, imported, nominal);
            }
            sig.ret = import_semantic_type_with_nominal(source, target, sig.ret, imported, nominal);
            if let Some(error_ty) = sig.err {
                sig.err = Some(import_semantic_type_with_nominal(
                    source, target, error_ty, imported, nominal,
                ));
            }
            target.function(sig)
        }
        Type::Applied(base, args) => {
            let base = import_semantic_type_with_nominal(source, target, base, imported, nominal);
            let args = args
                .into_iter()
                .map(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => radix_types::AppliedArg::Type(
                        import_semantic_type_with_nominal(source, target, id, imported, nominal),
                    ),
                    radix_types::AppliedArg::Size(id) => radix_types::AppliedArg::Size(
                        import_index_expr_with_nominal(source, target, id, nominal),
                    ),
                    radix_types::AppliedArg::Policy(policy) => {
                        let remapped = match policy {
                            radix_types::GenericPolicyArg::Policy(sym) => {
                                radix_types::GenericPolicyArg::Policy(
                                    nominal
                                        .and_then(|ctx| ctx.param_symbols.get(&sym).copied())
                                        .unwrap_or(sym),
                                )
                            }
                            radix_types::GenericPolicyArg::Param(sym) => {
                                radix_types::GenericPolicyArg::Param(
                                    nominal
                                        .and_then(|ctx| ctx.param_symbols.get(&sym).copied())
                                        .unwrap_or(sym),
                                )
                            }
                            radix_types::GenericPolicyArg::Infer(var) => {
                                radix_types::GenericPolicyArg::Infer(var)
                            }
                        };
                        radix_types::AppliedArg::Policy(remapped)
                    }
                })
                .collect();
            target.intern(Type::Applied(base, args))
        }
        Type::Union(members) => {
            let members = members
                .into_iter()
                .map(|member| {
                    import_semantic_type_with_nominal(source, target, member, imported, nominal)
                })
                .collect();
            target.intern(Type::Union(members))
        }
        Type::Intersection(members) => {
            let members = members
                .into_iter()
                .map(|member| {
                    import_semantic_type_with_nominal(source, target, member, imported, nominal)
                })
                .collect();
            target.intern(Type::Intersection(members))
        }
        Type::Tuple(members) => {
            let members = members
                .into_iter()
                .map(|member| {
                    import_semantic_type_with_nominal(source, target, member, imported, nominal)
                })
                .collect();
            target.tuple(members)
        }
        other @ (Type::Struct(_) | Type::Enum(_) | Type::Interface(_)) => {
            import_nominal_by_canonical_key(&other, nominal).unwrap_or_else(|| {
                let remap = |def: DefId| {
                    nominal
                        .and_then(|ctx| ctx.def_remap.get(&def).copied())
                        .unwrap_or(def)
                };
                match other {
                    Type::Struct(def) => target.intern(Type::Struct(remap(def))),
                    Type::Enum(def) => target.intern(Type::Enum(remap(def))),
                    Type::Interface(def) => target.intern(Type::Interface(remap(def))),
                    // The outer pattern admits only Struct/Enum/Interface.
                    other => target.intern(other),
                }
            })
        }
        // Param symbols are interner-local: a generic size literal interned
        // as `Param("2")` in the source unit would land as the merged
        // interner's unrelated symbol 2 without a by-name re-intern, garbling
        // forwarded type args on merged generic calls.
        Type::Param(symbol) => {
            let remapped = nominal
                .and_then(|ctx| ctx.param_symbols.get(&symbol).copied())
                .unwrap_or(symbol);
            target.intern(Type::Param(remapped))
        }
        other @ (Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } | Type::Error) => {
            target.intern(other)
        }
    };
    imported.insert(ty, imported_ty);
    imported_ty
}

/// Look up a source nominal first in the canonical remap, then in the shared kind/name fallback.
///
/// `None` means no context, a non-nominal input, or no mapping. The caller then interns through
/// `def_remap`, retaining the original definition if that map also lacks an entry.
fn import_nominal_by_canonical_key(
    ty: &Type,
    nominal: Option<&NominalImportContext<'_>>,
) -> Option<TypeId> {
    let ctx = nominal?;
    let def_id = match ty {
        Type::Struct(def_id) | Type::Enum(def_id) | Type::Interface(def_id) => *def_id,
        _ => return None,
    };
    if let Some(mapped) = ctx.nominal_map.get(&def_id).copied() {
        return Some(mapped);
    }
    let (kind, name) = ctx.source_names.get(&def_id)?;
    ctx.shared_nominals.get(&(*kind, name.clone())).copied()
}

/// Import a shape/index term without a parameter-symbol remapping context.
///
/// Source index IDs must belong to `source`. Tuples recurse; parameter symbols and all other
/// variants are retained as described by `import_index_expr_with_nominal`. Mutates only the target
/// index arena and does not validate the expression or remap runtime-extent identities.
///
/// # Panics
/// Panics for an out-of-bounds source index encountered during tuple traversal.
pub(crate) fn import_index_expr(
    source: &TypeTable,
    target: &mut TypeTable,
    index: radix_module::semantic::IndexId,
) -> radix_module::semantic::IndexId {
    import_index_expr_with_nominal(source, target, index, None)
}

/// Import an index expression, recursively rebuilding tuples and optionally remapping parameters.
///
/// `index` and every tuple child must belong to `source`; destinations in `param_symbols` must use
/// the target interner. Missing context or symbols leave parameter symbols unchanged. Other
/// variants are copied as-is, including the child IDs of affine and divide expressions; this is not
/// a general recursive remapper for index arithmetic. Each visit allocates a target index; there is
/// no cache.
///
/// # Panics
/// Panics if a visited source index is out of bounds.
pub(super) fn import_index_expr_with_nominal(
    source: &TypeTable,
    target: &mut TypeTable,
    index: radix_module::semantic::IndexId,
    nominal: Option<&NominalImportContext<'_>>,
) -> radix_module::semantic::IndexId {
    match source.get_index(index).clone() {
        IndexExpr::Tuple(items) => {
            let items = items
                .into_iter()
                .map(|item| import_index_expr_with_nominal(source, target, item, nominal))
                .collect();
            target.intern_index(IndexExpr::Tuple(items))
        }
        IndexExpr::Param(symbol) => {
            let remapped = nominal
                .and_then(|ctx| ctx.param_symbols.get(&symbol).copied())
                .unwrap_or(symbol);
            target.intern_index(IndexExpr::Param(remapped))
        }
        IndexExpr::Affine { base, offset } => {
            let base = import_index_expr_with_nominal(source, target, base, nominal);
            target.intern_index(IndexExpr::Affine { base, offset })
        }
        IndexExpr::Add { lhs, rhs } => {
            let lhs = import_index_expr_with_nominal(source, target, lhs, nominal);
            let rhs = import_index_expr_with_nominal(source, target, rhs, nominal);
            target.intern_index(IndexExpr::Add { lhs, rhs })
        }
        IndexExpr::Subtract { lhs, rhs } => {
            let lhs = import_index_expr_with_nominal(source, target, lhs, nominal);
            let rhs = import_index_expr_with_nominal(source, target, rhs, nominal);
            target.intern_index(IndexExpr::Subtract { lhs, rhs })
        }
        IndexExpr::Scale { base, factor } => {
            let base = import_index_expr_with_nominal(source, target, base, nominal);
            target.intern_index(IndexExpr::Scale { base, factor })
        }
        IndexExpr::Divide { numerator, divisor } => {
            let numerator = import_index_expr_with_nominal(source, target, numerator, nominal);
            target.intern_index(IndexExpr::Divide { numerator, divisor })
        }
        other => target.intern_index(other),
    }
}

/// Record type of the root `incipit argumenta` local, read from the HIR entry
/// block's runtime-provided args local — the same identity the entry record
/// aggregate lowers with.
///
/// Returns an analysis-local type, or `None` when the binding name, entry block, matching local, or
/// local type is absent. Only top-level entry statements are searched; no type is synthesized.
pub(super) fn entry_cli_args_type(unit: &AnalyzedProgramNode) -> Option<TypeId> {
    let name = unit.analysis.hir.entry_args_name?;
    let entry = unit.analysis.hir.entry.as_ref()?;
    entry.statements.iter().find_map(|statement| {
        let HirStatementKind::Local(local) = &statement.kind else {
            return None;
        };
        (local.name == name && local.runtime_provided)
            .then_some(local.ty)
            .flatten()
    })
}

/// Find the args-record type of the HIR function named by a command's function symbol.
///
/// The command symbol must belong to the unit's interner. Searches top-level function items only
/// and returns their analysis-local `cli_args` type, or `None` if no matching args parameter is
/// found. This is a lookup, not an allocation or validation of the record shape.
pub(super) fn command_cli_args_type(
    unit: &AnalyzedProgramNode,
    command: &CliCommand,
) -> Option<TypeId> {
    unit.analysis.hir.items.iter().find_map(|item| {
        let HirItemKind::Function(function) = &item.kind else {
            return None;
        };
        if function.name != command.function_symbol {
            return None;
        }
        function.cli_args.as_ref().map(|param| param.ty)
    })
}
