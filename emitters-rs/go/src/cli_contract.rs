//! Go-specific admission rules for normalized CLI metadata.
//!
//! Parsing and semantic analysis own syntax, binding resolution, and CLI model
//! normalization. This module only inspects `CliProgram` shapes: named boolean,
//! scalar, and list options; text/integer/float operands (including rest) without
//! defaults; and absent or fixed root exit status. Subcommands use the same
//! option/operand checks. Root-local bindings are still inspected in subcommand
//! mode, even though the subcommand assembler does not include them in its records.
//!
//! Results are data, not emitted diagnostics. Rejections retain stable issue slugs
//! and surface descriptions in traversal order so the driver and `cli.rs` can
//! report them consistently before source assembly. Qualification neither reads
//! HIR/types nor proves the resulting Go source is valid. In particular, it does
//! not check generated-name uniqueness, combined global/local rest ordering, or
//! numeric representability in the host Go `int`. No I/O or mutation of the input
//! model is performed.

use crate::cli::{CliDefault, CliExit, CliMode, CliOperand, CliOption, CliProgram, CliType};

/// Stable label for the supported Go CLI route.
///
/// The label retains its single-command spelling even though qualification now
/// also admits subcommands and supported options. It is not a capability list.
pub const GO_CLI_NARROW_SLICE: &str = "go_cli_narrow_single_command";

/// Unsupported or unnamed option shape; `surface` groups bindings by scope.
pub const ISSUE_GO_CLI_OPTIONS: &str = "go_cli_options_unsupported";
/// Root exit status refers to a binding rather than a fixed integer.
pub const ISSUE_GO_CLI_EXIT_BINDING: &str = "go_cli_exit_binding_unsupported";
/// Root exit status selects an object field, which CLI glue does not implement.
pub const ISSUE_GO_CLI_EXIT_FIELD: &str = "go_cli_exit_field_unsupported";
/// Root exit expression was not normalized to an admitted fixed-status form.
pub const ISSUE_GO_CLI_EXIT_UNSUPPORTED: &str = "go_cli_exit_expression_unsupported";
/// Positional operand's element/scalar tag is not text, integer, or float.
/// A rest operand uses the same tags; list tags are not accepted as element types.
pub const ISSUE_GO_CLI_OPERAND_TYPE: &str = "go_cli_operand_type_unsupported";
/// Positional operand declares a default, which this parser route does not implement.
pub const ISSUE_GO_CLI_OPERAND_DEFAULT: &str = "go_cli_operand_default_unsupported";

/// One unsupported CLI surface, preserved for structured diagnostic construction.
/// The qualifier accumulates these rather than stopping at the first field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GoCliRejection {
    /// Stable issue slug; consumers should match this instead of rendered prose.
    pub issue: &'static str,
    /// Human-readable context: scoped option bindings, an exit reference, or an
    /// operand binding/type. This string is not an identifier to resolve again.
    pub surface: String,
}

/// Shape-only admission result for Go CLI emission; not an HIR validation token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GoCliQualification {
    /// No model was supplied, or its mode is `NotCli`; ordinary Go emission needs no argv glue.
    NotCli,
    /// All inspected fields pass the supported-shape checks, including subcommands.
    /// `name` is an owned copy of the root program name, retained even if empty.
    /// `fixed_exit` is its literal status; `None` means no explicit root exit.
    /// Integer range and command bodies are not checked. The CLI assembler uses
    /// the status only for single-command mode, not after command dispatch.
    SupportedNarrow {
        name: String,
        fixed_exit: Option<i64>,
    },
    /// Unsupported surfaces in deterministic model-traversal order, not deduplicated.
    /// The qualifier constructs this only with a nonempty vector; consumers must
    /// still tolerate empty vectors constructed directly through this public enum.
    Rejected(Vec<GoCliRejection>),
}

/// Check whether normalized CLI metadata fits the implemented Go parser shapes.
///
/// `None` or mode `NotCli` returns `GoCliQualification::NotCli`. Other modes inspect
/// global options, root options, each command's options and operands, root exit,
/// then global/root operands, in that order. Unsupported options in one scope
/// share a single rejection; each operand can contribute a type and a default
/// rejection independently. Accepted models return the root name and fixed exit,
/// whether or not the selected assembly path uses that exit.
///
/// Assumes the upstream analyzer has checked names, per-surface operand ordering,
/// command identities, and model consistency. Public model fields allow callers
/// to construct invalid metadata, and this qualifier is not a replacement for
/// those upstream checks. It does not inspect HIR, validate exit ranges, or run
/// the generated parser. An empty command list or name is not rejected here.
#[must_use]
pub fn qualify_go_cli(program: Option<&CliProgram>) -> GoCliQualification {
    let Some(program) = program else {
        return GoCliQualification::NotCli;
    };
    if program.mode == CliMode::NotCli {
        return GoCliQualification::NotCli;
    }

    let mut rejections = Vec::new();

    // Preserve scope and declaration order: the driver and the direct emitter
    // both use the first issue as the diagnostic identity and retain all surfaces.
    collect_option_rejections(&program.global_options, "global", &mut rejections);
    collect_option_rejections(&program.options, "local", &mut rejections);
    for command in &program.commands {
        let scope = command.path.join(" ");
        collect_option_rejections(&command.options, &scope, &mut rejections);
        for operand in &command.operands {
            collect_operand_rejections(operand, &mut rejections);
        }
    }

    match &program.exit {
        None | Some(CliExit::Fixed(_)) => {}
        Some(CliExit::Binding(name)) => {
            rejections.push(GoCliRejection {
                issue: ISSUE_GO_CLI_EXIT_BINDING,
                surface: name.clone(),
            });
        }
        Some(CliExit::Field { object, field }) => {
            rejections.push(GoCliRejection {
                issue: ISSUE_GO_CLI_EXIT_FIELD,
                surface: format!("{object}.{field}"),
            });
        }
        Some(CliExit::Unsupported) => {
            rejections.push(GoCliRejection {
                issue: ISSUE_GO_CLI_EXIT_UNSUPPORTED,
                surface: "exitus".to_owned(),
            });
        }
    }

    for operand in program
        .global_operands
        .iter()
        .chain(program.operands.iter())
    {
        collect_operand_rejections(operand, &mut rejections);
    }

    if !rejections.is_empty() {
        return GoCliQualification::Rejected(rejections);
    }

    let fixed_exit = match &program.exit {
        Some(CliExit::Fixed(code)) => Some(*code),
        _ => None,
    };

    GoCliQualification::SupportedNarrow {
        name: program.name.clone(),
        fixed_exit,
    }
}

/// Whether an option has a matchable name and a supported field/default shape.
///
/// Boolean flags need `Bivalens`; their defaults are not inspected. Non-flags admit
/// text/integer/float defaults of matching kinds (integers also default floats),
/// or no-default scalar/text-list/integer-list fields. No-default value fields use
/// pointers so absence is distinct from a zero value; lists accumulate repeats.
/// The qualifier relies on upstream normalization of names and `flag`. A present
/// but empty short/long name passes this presence check; semantic analysis, not
/// this predicate, must have rejected invalid spellings before code generation.
#[must_use]
pub(super) fn go_option_supported(option: &CliOption) -> bool {
    if option.short.is_none() && option.long.is_none() {
        return false;
    }
    if option.flag {
        return option.ty == CliType::Bool;
    }
    matches!(
        (&option.ty, &option.default),
        (CliType::Text, Some(CliDefault::Text(_)))
            | (CliType::Int, Some(CliDefault::Integer(_)))
            | (
                CliType::Float,
                Some(CliDefault::Float(_) | CliDefault::Integer(_))
            )
            | (
                CliType::Text
                    | CliType::Int
                    | CliType::Float
                    | CliType::TextList
                    | CliType::IntList,
                None,
            )
    )
}

/// Group unsupported bindings from one option scope into one rejection.
/// An empty group adds nothing; binding order follows the input slice.
fn collect_option_rejections(
    options: &[CliOption],
    scope: &str,
    rejections: &mut Vec<GoCliRejection>,
) {
    let names = options
        .iter()
        .filter(|opt| !go_option_supported(opt))
        .map(|opt| opt.binding.as_str())
        .collect::<Vec<_>>()
        .join(",");
    if names.is_empty() {
        return;
    }
    rejections.push(GoCliRejection {
        issue: ISSUE_GO_CLI_OPTIONS,
        surface: format!("{scope}:{names}"),
    });
}

/// Independently reject unsupported operand types and all operand defaults.
/// One operand can contribute both issues; `rest` does not change admission.
fn collect_operand_rejections(operand: &CliOperand, rejections: &mut Vec<GoCliRejection>) {
    // Keep type and default refusals independent so one pass reports both faults
    // instead of requiring the caller to repair and requalify the same operand.
    if !matches!(operand.ty, CliType::Text | CliType::Int | CliType::Float) {
        rejections.push(GoCliRejection {
            issue: ISSUE_GO_CLI_OPERAND_TYPE,
            surface: format!(
                "{}:{}",
                operand.binding,
                operand_type_diagnostic_name(&operand.ty)
            ),
        });
    }
    if operand.default.is_some() {
        rejections.push(GoCliRejection {
            issue: ISSUE_GO_CLI_OPERAND_DEFAULT,
            surface: operand.binding.clone(),
        });
    }
}

// Preserve the historical Debug spellings carried in diagnostic arguments.
fn operand_type_diagnostic_name(ty: &CliType) -> &'static str {
    match ty {
        CliType::Text => "Textus",
        CliType::Int => "Numerus",
        CliType::Float => "Fractus",
        CliType::Bool => "Bivalens",
        CliType::Bytes => "Octeti",
        CliType::Unknown => "Ignotum",
        CliType::TextList => "ListaTextus",
        CliType::IntList => "ListaNumerus",
    }
}
