//! Normalized command-line surface carried from the driver to source emitters.
//!
//! `radix-module`'s `codegen::cli_ir::to_cli_ir` copies the semantic CLI model
//! into these target-neutral records so leaves need not depend on analysis.
//! This is metadata for parser and dispatch glue, not HIR or a runtime argv
//! parser. Constructing it performs no validation, diagnostics, I/O, or execution.
//!
//! Producers must validate flag/path collisions, operand ordering, defaults,
//! and backend eligibility before emission. Vector order is preserved by the
//! adapter and matters for positional operands and displayed help. Symbols must
//! retain the originating interner and spans refer to source byte ranges.
//! `None` metadata means absent, not analysis pending; unsupported expressions
//! remain explicit sentinels for consumers to handle rather than invent code.

use radix_lexer::{Span, Symbol};

/// Command-line entry shape, independent of target support.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliMode {
    /// No root CLI entry or mounted command surface.
    NotCli,
    /// One root entry owns the local options and operands.
    SingleCommand,
    /// Dispatch by command route, possibly including mounted commands.
    Subcommand,
}

/// Complete normalized CLI metadata for one root or mounted command surface.
///
/// Public fields permit partial records; this type itself is not validation proof.
#[derive(Debug, Clone)]
pub struct CliProgram {
    /// User-facing command name; empty in a mounted-only surface without a root.
    pub name: String,
    /// Root argument-record binding name; empty when no root binding exists.
    pub entry_args: String,
    /// Routing shape chosen by CLI analysis, not inferred from vector contents here.
    pub mode: CliMode,
    /// Authored version text, or `None` if no version metadata was supplied.
    pub version: Option<String>,
    /// User-facing help text, or `None` if omitted.
    pub description: Option<String>,
    /// Options shared by all commands, in producer order; empty means none.
    pub global_options: Vec<CliOption>,
    /// Shared positional operands, in parse order; empty means none.
    pub global_operands: Vec<CliOperand>,
    /// Single-command root options in producer order; empty means none.
    pub options: Vec<CliOption>,
    /// Single-command root positional operands in parse order; empty means none.
    pub operands: Vec<CliOperand>,
    /// Subcommand declarations in producer order; empty for a single-command root.
    pub commands: Vec<CliCommand>,
    /// Reduced root exit expression; `None` means no explicit exit expression.
    /// `Some(CliExit::Unsupported)` instead preserves an expression that was not reduced.
    pub exit: Option<CliExit>,
}

/// Reduced process-status expression, not an evaluated or OS-normalized status.
#[derive(Debug, Clone)]
pub enum CliExit {
    /// Literal numeric status; host-specific status truncation is left to the consumer.
    Fixed(i64),
    /// Status read from a source-local binding, named without target escaping.
    Binding(String),
    /// Status read from a field on a local binding, both in source spelling.
    /// The inline `object` field names the binding; `field` names its selected member.
    Field { object: String, field: String },
    /// An exit expression was present but did not fit any reduced form.
    /// Consumers must apply their unsupported-form policy rather than assume zero.
    Unsupported,
}

/// One command route and its implementation function.
///
/// User-facing routes and aliases can be prefixed during package mounting without
/// changing the source-local function symbol.
#[derive(Debug, Clone)]
pub struct CliCommand {
    /// Normalized slash-separated route segments in dispatch order, not a file path.
    pub path: Vec<String>,
    /// Imported command module's path segments; `None` for a local command.
    pub module_path: Option<Vec<String>>,
    /// Source spelling of the function implementing this command.
    pub function: String,
    /// The same function's symbol in the originating analysis interner.
    pub function_symbol: Symbol,
    /// Command argument-record binding name, or `None` when it takes no such binding.
    pub args_binding: Option<String>,
    /// Alternate route names in producer order; empty means no aliases.
    pub aliases: Vec<String>,
    /// User-facing help text, or `None` if omitted.
    pub description: Option<String>,
    /// Local options in producer order; empty means none.
    pub options: Vec<CliOption>,
    /// Local positional operands in parse order; empty means none.
    pub operands: Vec<CliOperand>,
    /// Source byte range for diagnostics, not an offset into emitted code.
    pub span: Span,
}

/// One named command-line option and the binding receiving its parsed value.
///
/// The producer validates spellings and sets boolean posture; this record does not
/// check that `flag`, `ty`, and `default` agree.
#[derive(Debug, Clone)]
pub struct CliOption {
    /// Source argument-record field/binding name receiving the parsed value.
    pub binding: String,
    /// Binding symbol in the same interner as the consuming HIR.
    pub binding_symbol: Symbol,
    /// Normalized CLI value type, not a type-arena ID or target type spelling.
    pub ty: CliType,
    /// Short option spelling without `-`; `None` means no short spelling.
    /// Validated inputs use one character; this struct does not enforce that length.
    pub short: Option<String>,
    /// Long option spelling without `--`, or `None` when absent.
    pub long: Option<String>,
    /// User-facing help text, or `None` if omitted.
    pub description: Option<String>,
    /// Whether this declaration is shared through the global CLI surface.
    pub global: bool,
    /// Authored or synthesized default; `None` means no default was provided.
    /// Boolean options normally carry a synthesized false default.
    pub default: Option<CliDefault>,
    /// True for a boolean presence flag rather than a value-taking option.
    pub flag: bool,
    /// Source byte range for diagnostics, not an offset into emitted code.
    pub span: Span,
}

/// One positional argument, ordered by its containing operand vector.
#[derive(Debug, Clone)]
pub struct CliOperand {
    /// Source argument-record field/binding name receiving the parsed value.
    pub binding: String,
    /// Binding symbol in the same interner as the consuming HIR.
    pub binding_symbol: Symbol,
    /// Normalized CLI value type, not a type-arena ID or target type spelling.
    pub ty: CliType,
    /// Whether this operand captures remaining positional arguments.
    /// The producer must validate its placement relative to other operands.
    pub rest: bool,
    /// User-facing help text, or `None` if omitted.
    pub description: Option<String>,
    /// Whether this declaration is shared through the global CLI surface.
    pub global: bool,
    /// Authored default, or `None` if the operand has no declared default.
    pub default: Option<CliDefault>,
    /// Source byte range for diagnostics, not an offset into emitted code.
    pub span: Span,
}

/// Small argv-conversion vocabulary, distinct from the full Faber type system.
///
/// A variant's existence does not imply every emitter supports parsing it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliType {
    /// Text value (`textus`).
    Textus,
    /// Default integer value (`numerus`).
    Numerus,
    /// Default floating-point value (`fractus`).
    Fractus,
    /// Boolean value (`bivalens`), used for presence flags when `flag` is set.
    Bivalens,
    /// Byte-list value (`lista<b8>`); the variant retains its historical name.
    Octeti,
    /// Dynamic value category (`ignotum`); concrete parsing is consumer policy.
    Ignotum,
    /// List of text values (`lista<textus>`).
    ListaTextus,
    /// List of integer values (`lista<numerus>`).
    ListaNumerus,
}

/// Default captured by CLI analysis, including explicit non-literal fallbacks.
///
/// Literal variants contain values, not target syntax. `Expr` is descriptive debug
/// text and is not a portable expression that an emitter can safely execute.
#[derive(Debug, Clone)]
pub enum CliDefault {
    /// Text literal payload, without target-language quoting.
    Text(String),
    /// Parsed signed integer literal.
    Integer(i64),
    /// Parsed floating-point literal.
    Float(f64),
    /// Boolean literal or the producer's synthesized false default for a flag.
    Bool(bool),
    /// Explicit nil default, distinct from an absent default.
    Nil,
    /// Debug rendering of a non-literal or otherwise unrepresented expression.
    /// Consumers must decide support explicitly; this is not emitted source text.
    Expr(String),
}
