//! Normalize CLI annotations from parsed syntax into a target-independent command surface.
//!
//! Inputs are one `Program` and its matching `Interner`, before ordinary HIR/type analysis.
//! Outputs are owned route/flag/default data, source-interner symbols for bindings, and structured
//! `CliValidation` errors. This module does not resolve imports, typecheck or evaluate defaults,
//! parse argv, or generate parser glue. `lower/mod.rs` uses these facts to synthesize argument
//! record types; `radix-module/src/driver/mod.rs` admits the surface before semantic analysis.
//!
//! Root analysis selects the first top-level `@ cli` incipit and diagnoses further entries.
//! Without one it returns early with no program, so it does not discover standalone commands.
//! Mounted analysis instead collects top-level `@ imperium` functions, rejects root CLI entries
//! and nested mounts, and prefixes routes after validating their authored form. Package assembly in
//! `radix-program/src/import_graph.rs` supplies imported module paths, inherits root globals, and
//! checks the combined routes; loading imported source is not part of this file's work.
//!
//! Errors accumulate alongside best-effort data: invalid names and fallback types can remain in
//! the result, while malformed braced declarations may be omitted. A present program or a
//! non-`NotCli` mode is not an admission token; consumers must check errors before lowering or
//! emission. Flag uniqueness and rest ordering are checked within each surface; route/alias
//! uniqueness and global/local binding checks span surfaces. None of these checks establishes
//! default compatibility or target conversion support.
//!
//! Global surfaces belong to the root; operand order within each surface is retained for rest
//! checks. Spans remain byte ranges in the parsed source body. No files are read, no tools run, and
//! no diagnostics are printed. Symbols require their originating interner or explicit re-interning
//! from the owned names; even an in-range handle from another interner can denote unrelated text.

use crate::{SemanticError, SemanticErrorKind};
use handroll::{FxHashMap, FxHashSet};
use radix_lexer::{Interner, Span};
use radix_syntax::{
    Annotation, AnnotationFamily, AnnotationKind, BracedAnnotationError, BracedView, EntryStmt,
    Expr, ExprKind, FuncDecl, GenericArgExpr, Ident, Literal, MemberExpr, OperandAnnotation,
    OptionAnnotation, Program, Stmt, StmtKind, TypeExpr, TypeExprKind, braced_cli_nomen,
    braced_cli_nomen_strict, braced_imperium_nomen_strict, braced_operandus_view_strict,
    braced_optio_view_strict,
};
use radix_types::{BuiltinTypeHead, Primitive};

use radix_diagnostics::DiagnosticId;

// Central-registry diagnostic IDs for SEM009 (CliValidation).
const ISSUE_ALIAS_COLLIDES_WITH_PATH: DiagnosticId = DiagnosticId::AliasCollidesWithPath;
const ISSUE_CLI_ON_NON_INCIPIT: DiagnosticId = DiagnosticId::CliOnNotMain;
const ISSUE_COMMAND_GLOBAL_SURFACE: DiagnosticId = DiagnosticId::CommandGlobalSurface;
const ISSUE_COMMAND_PARAMS_UNSUPPORTED: DiagnosticId = DiagnosticId::CommandParamsUnsupported;
const ISSUE_DUPLICATE_BINDING: DiagnosticId = DiagnosticId::DuplicateBinding;
const ISSUE_DUPLICATE_CLI_ENTRY: DiagnosticId = DiagnosticId::DuplicateCliEntry;
const ISSUE_DUPLICATE_COMMAND_ALIAS: DiagnosticId = DiagnosticId::DuplicateCommandAlias;
const ISSUE_DUPLICATE_COMMAND_PATH: DiagnosticId = DiagnosticId::DuplicateCommandPath;
const ISSUE_DUPLICATE_LONG_FLAG: DiagnosticId = DiagnosticId::DuplicateLongFlag;
const ISSUE_DUPLICATE_REST_OPERAND: DiagnosticId = DiagnosticId::DuplicateRestOperand;
const ISSUE_DUPLICATE_SHORT_FLAG: DiagnosticId = DiagnosticId::DuplicateShortFlag;
const ISSUE_GLOBAL_OPERAND_PLACEMENT: DiagnosticId = DiagnosticId::GlobalOperandPlacement;
const ISSUE_GLOBAL_OPTION_PLACEMENT: DiagnosticId = DiagnosticId::GlobalOptionPlacement;
const ISSUE_IMPERIUM_ON_NON_FUNC: DiagnosticId = DiagnosticId::ImperiumOnNotFunc;
const ISSUE_INVALID_COMMAND_ALIAS: DiagnosticId = DiagnosticId::InvalidCommandAlias;
const ISSUE_INVALID_COMMAND_PATH: DiagnosticId = DiagnosticId::InvalidCommandPath;
const ISSUE_INVALID_LONG_FLAG: DiagnosticId = DiagnosticId::InvalidLongFlag;
const ISSUE_INVALID_SHORT_FLAG: DiagnosticId = DiagnosticId::InvalidShortFlag;
const ISSUE_LIST_ELEMENT_NOT_NAMED: DiagnosticId = DiagnosticId::ListElementNotNamed;
const ISSUE_LOCAL_OPERAND_GLOBAL_COLLISION: DiagnosticId =
    DiagnosticId::LocalOperandGlobalCollision;
const ISSUE_LOCAL_OPTION_GLOBAL_COLLISION: DiagnosticId = DiagnosticId::LocalOptionGlobalCollision;
const ISSUE_MISSING_ENTRY_ARGUMENT: DiagnosticId = DiagnosticId::MissingEntryArgument;
const ISSUE_MISSING_OPTION_FLAG: DiagnosticId = DiagnosticId::MissingOptionFlag;
const ISSUE_MOUNTED_MODULE_ROOT_CLI: DiagnosticId = DiagnosticId::MountedModuleRootCli;
const ISSUE_NESTED_MODULE_MOUNT: DiagnosticId = DiagnosticId::NestedModuleMount;
const ISSUE_OPERAND_AFTER_REST: DiagnosticId = DiagnosticId::OperandAfterRest;
const ISSUE_ORPHAN_CLI_SURFACE: DiagnosticId = DiagnosticId::OrphanCliSurface;
const ISSUE_REST_NOT_FINAL: DiagnosticId = DiagnosticId::RestNotFinal;
const ISSUE_SUBCOMMAND_LOCAL_SURFACE: DiagnosticId = DiagnosticId::SubcommandLocalSurface;
const ISSUE_SUBCOMMAND_ROOT_BODY: DiagnosticId = DiagnosticId::SubcommandRootBody;
const ISSUE_UNSUPPORTED_LIST_ELEMENT_TYPE: DiagnosticId = DiagnosticId::UnsupportedListElementType;
const ISSUE_UNSUPPORTED_TYPE: DiagnosticId = DiagnosticId::UnsupportedType;
const ISSUE_UNSUPPORTED_TYPE_SHAPE: DiagnosticId = DiagnosticId::UnsupportedTypeShape;

/// Structural CLI role found by an analysis entry point, independent of validation success.
///
/// Root analysis needs a root CLI annotation to discover commands; mounted analysis can report
/// `Subcommand` without a root. Inspect `CliAnalysis::errors` before treating any mode as valid.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliMode {
    /// No root was found by root analysis, or no commands were collected by mounted analysis.
    /// This does not prove that the source contains no CLI-related annotations.
    NotCli,

    /// A selected root has no collected commands and owns its local/global option and operand data.
    SingleCommand,

    /// One or more commands were collected, either under a root or from a mounted module.
    Subcommand,
}

/// Result of extracting a CLI surface from one parsed program.
///
/// Mode and program presence describe discovery, not success. A partial program can accompany
/// errors, and an absent program can also have errors. The analyzers borrow syntax and return
/// owned metadata, but the retained symbols still require the originating interner.
#[derive(Debug, Clone)]
pub struct CliAnalysis {
    /// Classification of the parsed source as a CLI surface.
    pub mode: CliMode,

    /// Best-effort surface: `Some` for a selected root or at least one mounted command.
    /// `None` means neither was found by the chosen analysis entry point, not necessarily success.
    pub program: Option<CliProgram>,

    /// Accumulated `CliValidation` diagnostics; empty means these structural checks found no error.
    /// This does not include ordinary name resolution, typechecking, or target-specific checks.
    /// Order follows discovery and validation passes, not source-span sorting. One declaration
    /// can produce several diagnostics; the vector is not deduplicated.
    pub errors: Vec<SemanticError>,
}

/// Normalized command-line program contract consumed by codegen and tooling.
///
/// Models the CLI surface rather than implementation bodies. It carries binding spellings and
/// symbols for later argument-record lowering and parser-glue generation without rereading syntax.
/// Analyzers preserve annotation/declaration order within each vector; empty vectors mean no
/// declarations in that category. Relative interleaving of options and operands is not retained.
/// Invalid analysis can retain duplicates or fallback values, so this public data model is not
/// itself proof of a validated CLI.
///
/// After combining independently parsed modules, symbol fields can refer to different source
/// interners. Before lowering with one interner, re-intern the owned binding/function names;
/// the module driver's `retarget_cli_program_symbols` performs that step for supplied contracts.
#[derive(Debug, Clone)]
pub struct CliProgram {
    /// User-facing root annotation name; empty for a mounted-only surface.
    pub name: String,

    /// Root `argumenta` binding spelling; empty for mounts or when missing after a diagnostic.
    pub entry_args: String,

    /// Discovered role, matching the enclosing analysis; mounts with commands use `Subcommand`.
    pub mode: CliMode,

    /// First single-string `@ versio` metadata value, or `None` if absent/unrecognized or mounted.
    pub version: Option<String>,

    /// First single-string root `@ descriptio` value, or `None` if absent/unrecognized or mounted.
    pub description: Option<String>,

    /// Root options marked `ubique`; mounted-only surfaces leave this empty.
    pub global_options: Vec<CliOption>,

    /// Root operands marked `ubique`, in annotation order; mounted-only surfaces leave this empty.
    pub global_operands: Vec<CliOperand>,

    /// Local root options; nonempty data is retained with an error in subcommand mode.
    pub options: Vec<CliOption>,

    /// Local root operands in annotation order; retained with an error in subcommand mode.
    pub operands: Vec<CliOperand>,

    /// Collected top-level `@ imperium` functions in statement order; empty in single-command mode.
    pub commands: Vec<CliCommand>,

    /// Root exit shape, or `None` when no exit expression was authored (also always `None` on
    /// mounts). `Some(Unsupported)` preserves an expression this analyzer cannot represent,
    /// without emitting an error for it.
    pub exit: Option<CliExit>,
}

/// Exit-code expression captured from a CLI `incipit`.
///
/// Captures only the syntactic forms recognized here, not a resolved or typechecked expression.
/// Parentheses are stripped. Consumers decide whether a captured form is supported on a target.
/// No unary operators are evaluated: a negative integer expression is `Unsupported`, not `Fixed`.
#[derive(Debug, Clone)]
pub enum CliExit {
    /// Nonnegative integer literal that fits `i64`; this analyzer does not check OS exit-code
    /// range.
    Fixed(i64),

    /// Identifier spelling; existence, scope, and value type are not checked here.
    Binding(String),

    /// One member access whose `object` is an identifier spelling and `field` is the member
    /// spelling.
    /// Nested member chains and non-identifier receivers become `Unsupported`.
    Field { object: String, field: String },

    /// An expression exists but has no captured shape, including integer literals above `i64::MAX`.
    /// This sentinel is not diagnosed here; target admission must decide whether to refuse it.
    Unsupported,
}

/// Normalized subcommand declaration.
///
/// A command path is already split into routing segments. Mounted modules may
/// prefix the path and aliases after local validation, which is why this type
/// carries both source-local function identity and user-facing route metadata. Alias uniqueness
/// is checked across all collected commands and against full joined paths, not only among
/// commands sharing a parent route. Neither a route nor a function spelling is a resolved `DefId`.
#[derive(Debug, Clone)]
pub struct CliCommand {
    /// Route segments split on `/` with empty segments removed; mounts prepend their prefix.
    /// Valid authored paths are nonempty and have no leading, trailing, or doubled slash;
    /// invalid paths can still leave partial segments here alongside a diagnostic.
    pub path: Vec<String>,

    /// Imported module identity supplied by package assembly, or `None` for a local command.
    /// Both analyzers here initially leave this `None`, including mounted-module analysis.
    pub module_path: Option<Vec<String>>,

    /// Faber function name that implements the command.
    pub function: String,

    /// Function symbol in the parsed program's interner, not a resolved `DefId`.
    pub function_symbol: radix_lexer::Symbol,

    /// First `argumenta` modifier's binding spelling, or `None` if no such modifier was found.
    /// This analyzer does not require the modifier on every command.
    pub args_binding: Option<String>,

    /// All single-string `@ alias` values in annotation order. Valid authored aliases have no `/`;
    /// mounted analysis later prefixes them into slash-separated routes.
    pub aliases: Vec<String>,

    /// First single-string `@ descriptio` value, or `None` if none was recognized.
    pub description: Option<String>,

    /// Options local to this command.
    pub options: Vec<CliOption>,

    /// Local positional operands in annotation order; at most one final rest operand on valid
    /// input.
    pub operands: Vec<CliOperand>,

    /// Source statement's half-open byte range in the parsed source body, used for command-level
    /// diagnostics. Prefixing or package composition does not relocate it to the importing file.
    pub span: Span,
}

/// Option metadata from `@ optio`, with no evaluation of default expressions.
///
/// Valid surfaces provide at least one flag spelling and unique bindings/flag names within that
/// surface. Short and long spellings have separate uniqueness maps. Global/local collision
/// checks compare binding names only, not short or long flag spellings across those surfaces.
/// The analyzer retains invalid values with diagnostics; these fields are not guarded by
/// constructors. An omitted type defaults to `Text`, not to a boolean flag.
#[derive(Debug, Clone)]
pub struct CliOption {
    /// Faber binding name that receives the parsed value.
    pub binding: String,

    /// Binding symbol in the parsed program's interner; keep that interner with this metadata.
    pub binding_symbol: radix_lexer::Symbol,

    /// CLI-supported value type after syntax normalization, without source nullability.
    /// Lowering makes a value-taking option optional when `default` is absent; this syntax-level
    /// tag alone therefore does not determine the argument record's final field type.
    pub ty: CliType,

    /// Short spelling without `-`, or `None` if omitted. Validation requires one Unicode scalar
    /// other than `-`; it does not impose an ASCII or alphabetic restriction.
    pub short: Option<String>,

    /// Long spelling without `--`, or `None` if omitted. Valid spellings are nonempty, do not
    /// start with `-`, and contain no whitespace. Invalid spellings remain here after errors.
    pub long: Option<String>,

    /// Optional user-facing help text; `None` means omitted, while `Some("")` is retained as empty.
    pub description: Option<String>,

    /// Whether the option is global through `ubique`.
    pub global: bool,

    /// Explicit default, otherwise `Bool(false)` for `Bool`, otherwise `None`.
    /// Defaults are captured but not checked for compatibility with `ty`.
    pub default: Option<CliDefault>,

    /// True exactly when the normalized `ty` is `Bool` in analyzer-produced data, rather than
    /// a value-taking option. An explicit default of another payload kind does not change this.
    pub flag: bool,

    /// Annotation's half-open byte range in the parsed source body, used for option diagnostics.
    pub span: Span,
}

/// Positional metadata from `@ operandus`, preserving annotation order in its owning surface.
///
/// A valid surface has at most one rest operand and it must be final. This analyzer does not
/// enforce a relationship between `rest` and `ty`, or typecheck captured defaults. Rest ordering
/// is checked separately in each surface, not across a concatenation of global and local operands.
#[derive(Debug, Clone)]
pub struct CliOperand {
    /// Faber binding name that receives the parsed value.
    pub binding: String,

    /// Binding symbol in the parsed program's interner; keep that interner with this metadata.
    pub binding_symbol: radix_lexer::Symbol,

    /// CLI-supported value type after syntax normalization.
    pub ty: CliType,

    /// Whether this operand captures the remaining positional arguments. During argument-record
    /// lowering, this requests an array unless the tag is already `TextList` or `IntList`.
    pub rest: bool,

    /// Optional user-facing help text; an explicitly empty string is preserved.
    pub description: Option<String>,

    /// Whether the operand is global through `ubique`.
    pub global: bool,

    /// Captured explicit default, or `None` if absent; no implicit operand default is synthesized.
    pub default: Option<CliDefault>,

    /// Annotation's half-open byte range in the parsed source body, used for operand diagnostics.
    pub span: Span,
}

/// Syntax-level value families recognized for CLI argument records.
///
/// These are not semantic `TypeId`s: recognition matches supported named spellings without
/// alias resolution. Unsupported names/shapes emit diagnostics and recover with `Text` or
/// `TextList`. Outer mode markers are rejected; list element recognition inspects its named
/// kind, but not the element's own mode or nullability. Nullability is not represented in this
/// enum. Backend conversion support still requires target admission; recognizing a type here is
/// not a parser implementation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CliType {
    /// Text value (`textus`), also the recovery/default option type.
    Text,

    /// Integer value (`numerus`).
    Int,

    /// Floating-point value (`fractus`).
    Float,

    /// Boolean value (`bivalens`); options of this type are marked as flags.
    Bool,

    /// Raw byte list, recognized from `lista<b8>` rather than a scalar type name.
    Bytes,

    /// Unknown/dynamic spelling (`ignotum`), retained as a distinct conversion tag. The semantic
    /// lowerer's argument-record construction currently maps this tag to text, not dynamic data.
    Unknown,

    /// Text list (`lista<textus>`), also the recovery type for unsupported list elements.
    TextList,

    /// Integer list (`lista<numerus>`).
    IntList,
}

/// Default value captured from CLI annotation syntax.
///
/// Recognized literals keep their payload type without compatibility checking against the CLI
/// field type. Other syntax becomes debug text, not executable source or a resolved expression;
/// consumers must not treat that fallback as an evaluated default. Unlike exit-shape capture,
/// this conversion does not unwrap parentheses or evaluate unary operators, so even a
/// parenthesized literal or a negative numeric expression takes the `Expr` path.
#[derive(Debug, Clone)]
pub enum CliDefault {
    /// String literal payload as stored in the source interner, without decoding it here.
    Text(String),

    /// Nonnegative integer literal magnitude that fits `i64`; negative expressions use `Expr`.
    Integer(i64),

    /// Floating-point literal value; any preserved `FloatText` spelling is discarded here.
    Float(f64),

    /// Boolean literal default.
    Bool(bool),

    /// Null literal default, without checking whether the destination type permits null.
    Nil,

    /// Debug representation of unrecognized syntax or an integer literal outside the `i64` range.
    /// It is not a stable serialization of a source expression and cannot be evaluated from here.
    Expr(String),
}

/// Extract and validate the CLI annotations owned by the first top-level root entry.
///
/// `interner` must own every symbol in `program`. No HIR, resolver, or type table is required.
/// Duplicate roots are diagnosed while the first is retained. Without a root, returns `NotCli`
/// and no program after scanning root annotations; commands and orphan surfaces are not collected.
/// With a root, validates its surfaces and top-level commands, retaining best-effort data.
/// It does not traverse nested declarations or bodies looking for further CLI annotations.
///
/// # Diagnostics
///
/// Validation failures are returned in `CliAnalysis::errors`, not as `Result::Err`; inspect them
/// even when `program` is present. Malformed braced metadata contributes structured decoder
/// facts rather than a partially decoded declaration. This function performs no I/O or mutation
/// of the syntax/interner.
///
/// # Panics
///
/// Panics if a symbol inspected in `program` is out of bounds in `interner`. An in-range symbol
/// from a different interner is not detected and can silently produce incorrect metadata.
#[must_use]
pub fn analyze(program: &Program, interner: &Interner) -> CliAnalysis {
    let mut builder = CliBuilder {
        interner,
        errors: Vec::new(),
    };
    builder.analyze(program)
}

/// Analyze an imported command module and prefix its exposed routes.
///
/// `program` must use `interner`'s symbols. `mount_prefix` is a caller-supplied sequence of route
/// segments: it is copied verbatim, not validated here; an empty prefix leaves routes unmounted.
/// Validating prefix spelling and collisions with other modules belongs to package assembly.
///
/// Mounted files may contribute commands but not a root entry or nested `imperia` mounts. Local
/// paths, aliases, and surfaces are checked once before prefixing. The returned program has empty
/// root name/argument metadata and no module paths; the package layer adds import identities.
/// No commands yields `NotCli` and no program, possibly still with errors. Root-global collision
/// checks cannot run here because the importing root's surface is not an input; package assembly
/// performs them after attaching its globals.
///
/// # Diagnostics
///
/// Errors accumulate in `CliAnalysis::errors` alongside partial data; prefixing still occurs on
/// commands retained after a diagnostic. Neither input is mutated, no imports are loaded, and no
/// I/O occurs.
///
/// # Panics
///
/// Panics if a symbol inspected in `program` is out of bounds in `interner`. An in-range foreign
/// symbol is not detected; it is still a violation of the program/interner pairing requirement.
#[must_use]
pub fn analyze_mounted_module(
    program: &Program,
    interner: &Interner,
    mount_prefix: &[String],
) -> CliAnalysis {
    let mut builder = CliBuilder {
        interner,
        errors: Vec::new(),
    };
    builder.analyze_mounted_module(program, mount_prefix)
}

/// Per-call syntax reader and diagnostic accumulator; never a resolver or a shared cache.
struct CliBuilder<'a> {
    interner: &'a Interner,
    errors: Vec<SemanticError>,
}

/// Assembly state kept together so recovered root data is moved into one coherent program.
struct RootCliProgramInput<'a> {
    entry_stmt: &'a Stmt,
    entry: &'a EntryStmt,
    cli_name: radix_lexer::Symbol,
    entry_args: String,
    mode: CliMode,
    globals: CliSurface,
    single: CliSurface,
    commands: Vec<CliCommand>,
}

impl CliBuilder<'_> {
    /// Select a root first; files without one must use the separate mounted-module entry point.
    fn analyze(&mut self, program: &Program) -> CliAnalysis {
        let cli_stmt = self.find_cli_stmt(program);
        let Some((entry_stmt, entry, cli_name)) = cli_stmt else {
            return CliAnalysis {
                mode: CliMode::NotCli,
                program: None,
                errors: std::mem::take(&mut self.errors),
            };
        };

        let entry_args = self.entry_args(entry, entry_stmt.span);
        let (globals, single) = self.collect_entry_surfaces(&entry_stmt.annotations);

        let commands = self.collect_commands(program);
        let mode = self.root_mode(&commands, &single, entry_stmt.span, entry);

        self.validate_root_analysis(mode, &globals, &single, &commands);
        let cli_program = self.root_cli_program(RootCliProgramInput {
            entry_stmt,
            entry,
            cli_name,
            entry_args,
            mode,
            globals,
            single,
            commands,
        });

        CliAnalysis {
            mode,
            program: Some(cli_program),
            errors: std::mem::take(&mut self.errors),
        }
    }

    /// Validate authored commands before adding caller-owned routing context.
    fn analyze_mounted_module(
        &mut self,
        program: &Program,
        mount_prefix: &[String],
    ) -> CliAnalysis {
        if let Some((stmt, _, _)) = self.find_cli_stmt(program) {
            self.error(stmt.span, ISSUE_MOUNTED_MODULE_ROOT_CLI);
        }
        self.reject_nested_module_mounts(program);

        let mut commands = self.collect_commands(program);
        // Validate once, as authored. For valid routes, a common prefix preserves local path
        // and alias collisions. The authored-alias slash check only holds before mounting;
        // revalidating the prefixed data would reject valid mounts and repeat earlier errors.
        self.validate_commands(&commands, &CliSurface::default());
        prefix_mounted_commands(&mut commands, mount_prefix);

        self.mounted_analysis(commands)
    }

    /// Preserve a missing root binding as an empty sentinel so other CLI checks can continue.
    fn entry_args(&mut self, entry: &EntryStmt, span: Span) -> String {
        if let Some(args) = &entry.args {
            self.ident(args)
        } else {
            self.error(span, ISSUE_MISSING_ENTRY_ARGUMENT);
            String::new()
        }
    }

    /// Separate `ubique` data from root-local data before mode-specific placement checks.
    fn collect_entry_surfaces(&mut self, annotations: &[Annotation]) -> (CliSurface, CliSurface) {
        let mut globals = CliSurface::default();
        let mut single = CliSurface::default();
        self.collect_surface(
            annotations,
            SurfacePlacement::TopLevel,
            &mut globals,
            &mut single,
        );
        (globals, single)
    }

    /// Infer dispatch mode from commands and reject executable root bodies in dispatch mode.
    fn root_mode(
        &mut self,
        commands: &[CliCommand],
        single: &CliSurface,
        entry_span: Span,
        entry: &EntryStmt,
    ) -> CliMode {
        if commands.is_empty() {
            return CliMode::SingleCommand;
        }

        if !single.options.is_empty() || !single.operands.is_empty() {
            self.error(entry_span, ISSUE_SUBCOMMAND_LOCAL_SURFACE);
        }
        if !incipit_body_is_empty(&entry.body) {
            self.error(entry_span, ISSUE_SUBCOMMAND_ROOT_BODY);
        }
        CliMode::Subcommand
    }

    /// Check global and local surfaces separately, then enforce cross-surface binding ownership.
    fn validate_root_analysis(
        &mut self,
        mode: CliMode,
        globals: &CliSurface,
        single: &CliSurface,
        commands: &[CliCommand],
    ) {
        self.validate_surface("top-level", &globals.options, &globals.operands);
        self.validate_surface("single-command", &single.options, &single.operands);
        if mode == CliMode::SingleCommand {
            self.validate_global_surface_collisions(
                "single-command",
                &single.options,
                &single.operands,
                globals,
            );
        }
        self.validate_commands(commands, globals);
    }

    /// Move recovered root state into metadata without discarding declarations that had errors.
    fn root_cli_program(&self, input: RootCliProgramInput<'_>) -> CliProgram {
        let RootCliProgramInput {
            entry_stmt,
            entry,
            cli_name,
            entry_args,
            mode,
            globals,
            single,
            commands,
        } = input;
        CliProgram {
            name: self.resolve(cli_name),
            entry_args,
            mode,
            version: string_metadata(
                &entry_stmt.annotations,
                self.interner,
                AnnotationFamily::Version,
            ),
            description: string_metadata(
                &entry_stmt.annotations,
                self.interner,
                AnnotationFamily::Description,
            ),
            global_options: globals.options,
            global_operands: globals.operands,
            options: single.options,
            operands: single.operands,
            commands,
            exit: entry.exitus.as_deref().map(|expr| self.exit(expr)),
        }
    }

    /// Represent a command contribution without inventing a root name, entry binding, or exit.
    fn mounted_analysis(&mut self, commands: Vec<CliCommand>) -> CliAnalysis {
        let mode = if commands.is_empty() {
            CliMode::NotCli
        } else {
            CliMode::Subcommand
        };
        let program = if commands.is_empty() {
            None
        } else {
            Some(CliProgram {
                name: String::new(),
                entry_args: String::new(),
                mode: CliMode::Subcommand,
                version: None,
                description: None,
                global_options: Vec::new(),
                global_operands: Vec::new(),
                options: Vec::new(),
                operands: Vec::new(),
                commands,
                exit: None,
            })
        };

        CliAnalysis {
            mode,
            program,
            errors: std::mem::take(&mut self.errors),
        }
    }

    /// Scan top-level root annotations, diagnosing malformed/misplaced/duplicate roots and keeping
    /// the first.
    fn find_cli_stmt<'a>(
        &mut self,
        program: &'a Program,
    ) -> Option<(&'a Stmt, &'a EntryStmt, radix_lexer::Symbol)> {
        let mut found = None;
        for stmt in &program.statements {
            for annotation in &stmt.annotations {
                let cli_name = match &annotation.kind {
                    AnnotationKind::Cli(cli) => Some(cli.name),
                    AnnotationKind::Braced(braced) => {
                        match braced_cli_nomen_strict(braced, self.interner) {
                            BracedView::Valid(nomen) => Some(nomen),
                            BracedView::Malformed(error) => {
                                self.malformed_annotation(error);
                                None
                            }
                            BracedView::Absent => None,
                        }
                    }
                    _ => None,
                };
                let Some(cli_name) = cli_name else {
                    continue;
                };
                let StmtKind::Entry(entry) = &stmt.kind else {
                    self.error(annotation.span, ISSUE_CLI_ON_NON_INCIPIT);
                    continue;
                };
                if found.is_some() {
                    // Keep one deterministic owner for root surfaces even after a duplicate;
                    // continuing the scan still reports additional misplaced or malformed roots.
                    self.error(annotation.span, ISSUE_DUPLICATE_CLI_ENTRY);
                } else {
                    found = Some((stmt, entry, cli_name));
                }
            }
        }
        found
    }

    /// Collect top-level command functions in source order, retaining invalid command metadata for
    /// inspection.
    fn collect_commands(&mut self, program: &Program) -> Vec<CliCommand> {
        let mut commands = Vec::new();
        for stmt in &program.statements {
            let Some(command_name) = self.imperium_annotation(&stmt.annotations) else {
                if !has_cli_annotation(&stmt.annotations, self.interner) {
                    self.reject_cli_surface_without_owner(stmt);
                }
                continue;
            };

            let StmtKind::Func(func) = &stmt.kind else {
                self.error(stmt.span, ISSUE_IMPERIUM_ON_NON_FUNC);
                continue;
            };

            let mut surface = CliSurface::default();
            let mut globals = CliSurface::default();
            self.collect_surface(
                &stmt.annotations,
                SurfacePlacement::Command,
                &mut globals,
                &mut surface,
            );
            let path = self.command_path(command_name, stmt.span);
            let command = CliCommand {
                path,
                module_path: None,
                function: self.ident(&func.name),
                function_symbol: func.name.name,
                args_binding: command_argument_binding(&func.modifiers)
                    .map(|ident| self.ident(ident)),
                aliases: string_metadata_all(
                    &stmt.annotations,
                    self.interner,
                    AnnotationFamily::Alias,
                ),
                description: string_metadata(
                    &stmt.annotations,
                    self.interner,
                    AnnotationFamily::Description,
                ),
                options: surface.options,
                operands: surface.operands,
                span: stmt.span,
            };
            self.validate_command_signature(func, stmt.span);
            if !globals.options.is_empty() || !globals.operands.is_empty() {
                self.error(stmt.span, ISSUE_COMMAND_GLOBAL_SURFACE);
            }
            commands.push(command);
        }
        commands
    }

    /// Diagnose option/operand annotations on statements that own neither a root nor a command.
    fn reject_cli_surface_without_owner(&mut self, stmt: &Stmt) {
        for annotation in &stmt.annotations {
            match &annotation.kind {
                AnnotationKind::Option(_) | AnnotationKind::Operand(_) => {
                    self.error(annotation.span, ISSUE_ORPHAN_CLI_SURFACE);
                }
                AnnotationKind::Braced(braced) => {
                    match braced_optio_view_strict(braced, self.interner) {
                        BracedView::Valid(_) => {
                            self.error(annotation.span, ISSUE_ORPHAN_CLI_SURFACE);
                        }
                        BracedView::Malformed(error) => self.malformed_annotation(error),
                        BracedView::Absent => {
                            match braced_operandus_view_strict(braced, self.interner) {
                                BracedView::Valid(_) => {
                                    self.error(annotation.span, ISSUE_ORPHAN_CLI_SURFACE);
                                }
                                BracedView::Malformed(error) => self.malformed_annotation(error),
                                BracedView::Absent => {}
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    /// Refuse top-level `imperia` mounts here because the importing root owns the dispatch
    /// topology.
    fn reject_nested_module_mounts(&mut self, program: &Program) {
        for stmt in &program.statements {
            for annotation in &stmt.annotations {
                if let AnnotationKind::Statement(annotation_stmt) = &annotation.kind
                    && annotation_stmt.family == Some(AnnotationFamily::Commands)
                {
                    self.error(annotation.span, ISSUE_NESTED_MODULE_MOUNT);
                }
            }
        }
    }

    /// Preserve annotation order within option and operand buckets across both syntax forms.
    fn collect_surface(
        &mut self,
        annotations: &[Annotation],
        placement: SurfacePlacement,
        globals: &mut CliSurface,
        local: &mut CliSurface,
    ) {
        for annotation in annotations {
            self.collect_surface_annotation(annotation, placement, globals, local);
        }
    }

    /// Normalize sugared or braced annotations through the same placement and recovery policy.
    fn collect_surface_annotation(
        &mut self,
        annotation: &Annotation,
        placement: SurfacePlacement,
        globals: &mut CliSurface,
        local: &mut CliSurface,
    ) {
        match &annotation.kind {
            AnnotationKind::Option(optio) => {
                let option = self.option(optio, annotation.span);
                self.push_option(option, placement, annotation.span, globals, local);
            }
            AnnotationKind::Operand(operandus) => {
                let operand = self.operand(operandus, annotation.span);
                self.push_operand(operand, placement, annotation.span, globals, local);
            }
            AnnotationKind::Braced(braced) => {
                self.collect_braced_surface(braced, annotation.span, placement, globals, local);
            }
            _ => {}
        }
    }

    /// Try strict option decoding first; malformed options must not silently become absent
    /// operands.
    fn collect_braced_surface(
        &mut self,
        braced: &radix_syntax::BracedAnnotation,
        span: Span,
        placement: SurfacePlacement,
        globals: &mut CliSurface,
        local: &mut CliSurface,
    ) {
        match braced_optio_view_strict(braced, self.interner) {
            BracedView::Valid(view) => {
                let option = self.option_from_braced(&view, span);
                self.push_option(option, placement, span, globals, local);
            }
            BracedView::Malformed(error) => self.malformed_annotation(error),
            BracedView::Absent => {
                self.collect_braced_operandus_surface(braced, span, placement, globals, local);
            }
        }
    }

    /// Decode a braced operand only after the annotation was not recognized as an option.
    fn collect_braced_operandus_surface(
        &mut self,
        braced: &radix_syntax::BracedAnnotation,
        span: Span,
        placement: SurfacePlacement,
        globals: &mut CliSurface,
        local: &mut CliSurface,
    ) {
        match braced_operandus_view_strict(braced, self.interner) {
            BracedView::Valid(view) => {
                let operand = self.operand_from_braced(&view, span);
                self.push_operand(operand, placement, span, globals, local);
            }
            BracedView::Malformed(error) => self.malformed_annotation(error),
            BracedView::Absent => {}
        }
    }

    /// Keep misplaced globals in a separate bucket so they cannot masquerade as command-local
    /// options.
    fn push_option(
        &mut self,
        option: CliOption,
        placement: SurfacePlacement,
        span: Span,
        globals: &mut CliSurface,
        local: &mut CliSurface,
    ) {
        match (option.global, placement) {
            (true, SurfacePlacement::TopLevel) => globals.options.push(option),
            (true, SurfacePlacement::Command) => {
                self.error(span, ISSUE_GLOBAL_OPTION_PLACEMENT);
                globals.options.push(option);
            }
            (false, SurfacePlacement::TopLevel | SurfacePlacement::Command) => {
                local.options.push(option);
            }
        }
    }

    /// Keep misplaced global operands available for placement diagnostics without adding them to
    /// local order.
    fn push_operand(
        &mut self,
        operand: CliOperand,
        placement: SurfacePlacement,
        span: Span,
        globals: &mut CliSurface,
        local: &mut CliSurface,
    ) {
        match (operand.global, placement) {
            (true, SurfacePlacement::TopLevel) => globals.operands.push(operand),
            (true, SurfacePlacement::Command) => {
                self.error(span, ISSUE_GLOBAL_OPERAND_PLACEMENT);
                globals.operands.push(operand);
            }
            (false, SurfacePlacement::TopLevel | SurfacePlacement::Command) => {
                local.operands.push(operand);
            }
        }
    }

    /// Build the same flag/default contract as sugar after strict braced-field decoding.
    fn option_from_braced(
        &mut self,
        view: &radix_syntax::BracedOptionView<'_>,
        span: Span,
    ) -> CliOption {
        let ty = self.optional_cli_type(view.ty, span);
        let default = self.option_default(view.default, &ty);
        CliOption {
            binding: self.ident(view.binding),
            binding_symbol: view.binding.name,
            flag: ty == CliType::Bool,
            ty,
            short: view.short.map(|sym| self.resolve(sym)),
            long: view.long.map(|sym| self.resolve(sym)),
            description: view.description.map(|sym| self.resolve(sym)),
            global: view.global,
            default,
            span,
        }
    }

    /// Preserve explicit braced operand types/defaults without synthesizing a boolean default.
    fn operand_from_braced(
        &mut self,
        view: &radix_syntax::BracedOperandView<'_>,
        span: Span,
    ) -> CliOperand {
        CliOperand {
            binding: self.ident(view.binding),
            binding_symbol: view.binding.name,
            ty: self.cli_type(view.ty, span),
            rest: view.is_rest,
            description: view.description.map(|sym| self.resolve(sym)),
            global: view.global,
            default: view.default.map(|expr| self.default(expr)),
            span,
        }
    }

    /// Normalize sugared options using the same omitted-type and boolean-default policy as braced
    /// options.
    fn option(&mut self, optio: &OptionAnnotation, span: Span) -> CliOption {
        let ty = self.optional_cli_type(optio.ty.as_ref(), span);
        let default = self.option_default(optio.default.as_deref(), &ty);
        CliOption {
            binding: self.ident(&optio.binding),
            binding_symbol: optio.binding.name,
            flag: ty == CliType::Bool,
            ty,
            short: optio.short.map(|sym| self.resolve(sym)),
            long: optio.long.map(|sym| self.resolve(sym)),
            description: optio.description.map(|sym| self.resolve(sym)),
            global: optio.global,
            default,
            span,
        }
    }

    /// Capture sugared operand metadata without evaluating defaults or inferring a rest operand
    /// type.
    fn operand(&mut self, operandus: &OperandAnnotation, span: Span) -> CliOperand {
        CliOperand {
            binding: self.ident(&operandus.binding),
            binding_symbol: operandus.binding.name,
            ty: self.cli_type(&operandus.ty, span),
            rest: operandus.is_rest,
            description: operandus.description.map(|sym| self.resolve(sym)),
            global: operandus.global,
            default: operandus.default.as_deref().map(|expr| self.default(expr)),
            span,
        }
    }

    /// Use text for omitted option types; explicit unsupported syntax still produces diagnostics.
    fn optional_cli_type(&mut self, ty: Option<&TypeExpr>, span: Span) -> CliType {
        ty.map_or(CliType::Text, |ty| self.cli_type(ty, span))
    }

    /// Prefer authored defaults over the implicit false value for boolean options.
    fn option_default(&self, explicit: Option<&Expr>, ty: &CliType) -> Option<CliDefault> {
        explicit
            .map(|expr| self.default(expr))
            .or_else(|| Self::implicit_option_default(ty))
    }

    /// Give an absent boolean flag a value without inventing defaults for value-taking options.
    fn implicit_option_default(ty: &CliType) -> Option<CliDefault> {
        if *ty == CliType::Bool {
            Some(CliDefault::Bool(false))
        } else {
            None
        }
    }

    /// Recognize named scalar/list syntax, rejecting outer mode markers and recovering
    /// unsupported shapes as text. List-element qualifiers are not checked by this guard.
    fn cli_type(&mut self, ty: &TypeExpr, span: Span) -> CliType {
        if ty.mode.is_some() {
            self.error(span, ISSUE_UNSUPPORTED_TYPE_SHAPE);
            return CliType::Text;
        }
        match &ty.kind {
            TypeExprKind::Named(name, params) if params.is_empty() => {
                self.named_cli_type(ty.builtin_head, name.name, span)
            }
            TypeExprKind::Named(_, params)
                if ty.builtin_head == Some(radix_syntax::SyntaxBuiltinTypeHead::List)
                    && params.len() == 1 =>
            {
                // A bare named element (`lista<numerus>`) parses as
                // `GenericArgExpr::Name`; both element shapes lower the same.
                let element = match &params[0] {
                    GenericArgExpr::Type(element) => element.clone(),
                    GenericArgExpr::Name(element) => TypeExpr {
                        nullable: false,
                        mode: None,
                        kind: TypeExprKind::Named(element.clone(), Vec::new()),
                        builtin_head: None,
                        span: element.span,
                        form: radix_syntax::TypeFormLevel::LONG,
                        iuncta_label: None,
                    },
                    GenericArgExpr::Size(_)
                    | GenericArgExpr::Range(_)
                    | GenericArgExpr::Policy { .. }
                    | GenericArgExpr::PolicyInfer { .. } => {
                        self.error(span, ISSUE_UNSUPPORTED_TYPE_SHAPE);
                        return CliType::Text;
                    }
                };
                self.list_cli_type(&element, span)
            }
            _ => {
                self.error(span, ISSUE_UNSUPPORTED_TYPE_SHAPE);
                CliType::Text
            }
        }
    }

    /// Match scalar spellings directly; aliases and arbitrary named types are not resolved at this
    /// boundary.
    fn named_cli_type(
        &mut self,
        builtin_head: Option<radix_syntax::SyntaxBuiltinTypeHead>,
        name: radix_lexer::Symbol,
        span: Span,
    ) -> CliType {
        match builtin_head.map(BuiltinTypeHead::from_syntax) {
            Some(BuiltinTypeHead::Primitive(Primitive::String)) => CliType::Text,
            Some(
                BuiltinTypeHead::Primitive(Primitive::Int)
                | BuiltinTypeHead::Signed
                | BuiltinTypeHead::Unsigned,
            ) => CliType::Int,
            Some(BuiltinTypeHead::Primitive(Primitive::Float)) => CliType::Float,
            Some(BuiltinTypeHead::Primitive(Primitive::Bool)) => CliType::Bool,
            Some(BuiltinTypeHead::Primitive(Primitive::Unknown)) => CliType::Unknown,
            _ => {
                let spelling = self.interner.resolve(name);
                self.error_with(
                    span,
                    ISSUE_UNSUPPORTED_TYPE,
                    [("type", spelling.to_owned())],
                );
                CliType::Text
            }
        }
    }

    /// Keep only supported named element families, with a text-list fallback after a diagnostic.
    /// This examines the element's kind and generic arguments, not its mode or nullable flag;
    /// it is not a recursive call to the full CLI type-shape validator.
    fn list_cli_type(&mut self, element: &TypeExpr, span: Span) -> CliType {
        match &element.kind {
            TypeExprKind::Named(inner, inner_params) if inner_params.is_empty() => {
                let spelling = self.interner.resolve(inner.name);
                match element.builtin_head.map(BuiltinTypeHead::from_syntax) {
                    Some(BuiltinTypeHead::Primitive(Primitive::String)) => CliType::TextList,
                    Some(
                        BuiltinTypeHead::Primitive(Primitive::Int)
                        | BuiltinTypeHead::Signed
                        | BuiltinTypeHead::Unsigned,
                    ) => CliType::IntList,
                    // Keep raw-byte recognition on the element spelling so it shares list
                    // syntax while remaining a distinct CLI conversion family.
                    _ if radix_types::BitsWidth::from_marker(spelling)
                        == Some(radix_types::BitsWidth::B8) =>
                    {
                        CliType::Bytes
                    }
                    _ => {
                        self.error_with(
                            span,
                            ISSUE_UNSUPPORTED_LIST_ELEMENT_TYPE,
                            [("type", spelling.to_owned())],
                        );
                        CliType::TextList
                    }
                }
            }
            _ => {
                self.error(span, ISSUE_LIST_ELEMENT_NOT_NAMED);
                CliType::TextList
            }
        }
    }

    /// Preserve literal payloads; keep other syntax as unevaluated debug text, not source code.
    fn default(&self, expr: &Expr) -> CliDefault {
        match &expr.kind {
            ExprKind::Literal(Literal::String(sym)) => CliDefault::Text(self.resolve(*sym)),
            ExprKind::Literal(Literal::Int(value) | Literal::IntText { value, .. }) => {
                match i64::try_from(*value) {
                    Ok(value) => CliDefault::Integer(value),
                    // CLI payloads stay signed; an out-of-range u64 magnitude falls
                    // back to the unsupported-expression channel instead of wrapping.
                    Err(_) => CliDefault::Expr(format!("{:?}", expr.kind)),
                }
            }
            ExprKind::Literal(Literal::FloatText { value, .. }) => CliDefault::Float(*value),
            ExprKind::Literal(Literal::Bool(value)) => CliDefault::Bool(*value),
            ExprKind::Literal(Literal::Nil) => CliDefault::Nil,
            ExprKind::KeywordLiteral(keyword) => match &keyword.literal {
                Literal::Bool(value) => CliDefault::Bool(*value),
                Literal::Nil => CliDefault::Nil,
                other => CliDefault::Expr(format!("{other:?}")),
            },
            other => CliDefault::Expr(format!("{other:?}")),
        }
    }

    /// Capture a small syntactic exit contract without evaluating expressions or resolving
    /// identifiers.
    fn exit(&self, expr: &Expr) -> CliExit {
        match &expr.kind {
            ExprKind::Literal(Literal::Int(value) | Literal::IntText { value, .. }) => {
                match i64::try_from(*value) {
                    Ok(value) => CliExit::Fixed(value),
                    Err(_) => CliExit::Unsupported,
                }
            }
            ExprKind::Ident(ident) => CliExit::Binding(self.ident(ident)),
            ExprKind::Member(member) => self.member_exit(member),
            ExprKind::Paren(inner) => self.exit(inner),
            _ => CliExit::Unsupported,
        }
    }

    /// Limit captured member exits to a single identifier receiver rather than guessing nested
    /// access semantics.
    fn member_exit(&self, member: &MemberExpr) -> CliExit {
        let ExprKind::Ident(object) = &member.object.kind else {
            return CliExit::Unsupported;
        };
        CliExit::Field {
            object: self.ident(object),
            field: self.ident(&member.member),
        }
    }

    /// Share one binding namespace across options and operands, while flag namespaces remain
    /// independent.
    fn validate_surface(&mut self, label: &str, options: &[CliOption], operands: &[CliOperand]) {
        let mut bindings = FxHashMap::default();
        let mut shorts = FxHashMap::default();
        let mut longs = FxHashMap::default();

        for option in options {
            self.validate_option_surface(label, option, &mut bindings, &mut shorts, &mut longs);
        }

        let mut seen_rest = false;
        for (index, operand) in operands.iter().enumerate() {
            self.validate_operand_surface(
                label,
                operand,
                index,
                operands.len(),
                &mut bindings,
                &mut seen_rest,
            );
        }
    }

    /// Require at least one flag and delegate spelling/uniqueness checks without discarding
    /// invalid data.
    fn validate_option_surface(
        &mut self,
        label: &str,
        option: &CliOption,
        bindings: &mut FxHashMap<String, Span>,
        shorts: &mut FxHashMap<String, Span>,
        longs: &mut FxHashMap<String, Span>,
    ) {
        self.validate_binding(label, &option.binding, option.span, bindings);
        if option.short.is_none() && option.long.is_none() {
            self.error_with(
                option.span,
                ISSUE_MISSING_OPTION_FLAG,
                [
                    ("label", label.to_owned()),
                    ("binding", option.binding.clone()),
                ],
            );
        }
        self.validate_option_short(label, option, shorts);
        self.validate_option_long(label, option, longs);
    }

    /// Check Unicode-scalar width and spelling independently of duplicate detection, so both
    /// errors survive.
    fn validate_option_short(
        &mut self,
        label: &str,
        option: &CliOption,
        shorts: &mut FxHashMap<String, Span>,
    ) {
        let Some(short) = &option.short else {
            return;
        };
        if short.chars().count() != 1 || short.starts_with('-') {
            self.error_with(
                option.span,
                ISSUE_INVALID_SHORT_FLAG,
                [
                    ("short", short.clone()),
                    ("binding", option.binding.clone()),
                ],
            );
        }
        if shorts.insert(short.clone(), option.span).is_some() {
            self.error_with(
                option.span,
                ISSUE_DUPLICATE_SHORT_FLAG,
                [("short", short.clone()), ("label", label.to_owned())],
            );
        }
    }

    /// Reject empty, prefixed, or whitespace-bearing names while still detecting exact-name
    /// duplicates.
    fn validate_option_long(
        &mut self,
        label: &str,
        option: &CliOption,
        longs: &mut FxHashMap<String, Span>,
    ) {
        let Some(long) = &option.long else {
            return;
        };
        if long.is_empty() || long.starts_with('-') || long.chars().any(char::is_whitespace) {
            self.error_with(
                option.span,
                ISSUE_INVALID_LONG_FLAG,
                [("long", long.clone()), ("binding", option.binding.clone())],
            );
        }
        if longs.insert(long.clone(), option.span).is_some() {
            self.error_with(
                option.span,
                ISSUE_DUPLICATE_LONG_FLAG,
                [("long", long.clone()), ("label", label.to_owned())],
            );
        }
    }

    /// Use authored operand order to diagnose multiple rests, nonfinal rests, and operands after a
    /// rest.
    fn validate_operand_surface(
        &mut self,
        label: &str,
        operand: &CliOperand,
        index: usize,
        operand_count: usize,
        bindings: &mut FxHashMap<String, Span>,
        seen_rest: &mut bool,
    ) {
        self.validate_binding(label, &operand.binding, operand.span, bindings);
        if *seen_rest {
            self.error_with(
                operand.span,
                ISSUE_OPERAND_AFTER_REST,
                [("binding", operand.binding.clone())],
            );
        }
        if operand.rest {
            if index + 1 != operand_count {
                self.error(operand.span, ISSUE_REST_NOT_FINAL);
            }
            if *seen_rest {
                self.error(operand.span, ISSUE_DUPLICATE_REST_OPERAND);
            }
            *seen_rest = true;
        }
    }

    /// Detect exact binding-name reuse across the current surface, regardless of declaration kind.
    fn validate_binding(
        &mut self,
        label: &str,
        binding: &str,
        span: Span,
        bindings: &mut FxHashMap<String, Span>,
    ) {
        if bindings.insert(binding.to_owned(), span).is_some() {
            self.error_with(
                span,
                ISSUE_DUPLICATE_BINDING,
                [("binding", binding.to_owned()), ("label", label.to_owned())],
            );
        }
    }

    /// Build the complete path set before checking aliases so forward path collisions are visible.
    fn validate_commands(&mut self, commands: &[CliCommand], globals: &CliSurface) {
        let paths = self.command_paths(commands);
        let mut aliases = FxHashSet::default();
        // Global bindings are invariant across commands; sharing the set avoids repeated scans
        // while keeping command-local binding checks separate from global-name collisions.
        let global_bindings = Self::global_bindings(globals);
        for command in commands {
            self.validate_command(command, &global_bindings, &paths, &mut aliases);
        }
    }

    /// Collect canonical joined paths and report duplicate routes without depending on command
    /// order.
    fn command_paths(&mut self, commands: &[CliCommand]) -> FxHashSet<String> {
        let mut paths = FxHashSet::default();
        for command in commands {
            let path = command.path.join("/");
            if !paths.insert(path.clone()) {
                self.error_with(command.span, ISSUE_DUPLICATE_COMMAND_PATH, [("path", path)]);
            }
        }
        paths
    }

    /// Keep per-command flag/binding validation separate from root-global binding collisions.
    fn validate_command(
        &mut self,
        command: &CliCommand,
        global_bindings: &FxHashSet<&str>,
        paths: &FxHashSet<String>,
        aliases: &mut FxHashSet<String>,
    ) {
        self.validate_command_aliases(command, paths, aliases);
        let label = command_label(command);
        self.validate_surface(&label, &command.options, &command.operands);
        self.validate_global_option_collisions(&label, &command.options, global_bindings);
        self.validate_global_operand_collisions(&label, &command.operands, global_bindings);
    }

    /// Use a shared alias set so alternate names are unique across the collected commands.
    fn validate_command_aliases(
        &mut self,
        command: &CliCommand,
        paths: &FxHashSet<String>,
        aliases: &mut FxHashSet<String>,
    ) {
        for alias in &command.aliases {
            self.validate_command_alias(command, alias, paths, aliases);
        }
    }

    /// Validate authored aliases before mounting; slash-bearing aliases are invalid only in this
    /// local form.
    fn validate_command_alias(
        &mut self,
        command: &CliCommand,
        alias: &str,
        paths: &FxHashSet<String>,
        aliases: &mut FxHashSet<String>,
    ) {
        if path_segments(alias).is_empty() || alias.contains('/') {
            self.error_with(
                command.span,
                ISSUE_INVALID_COMMAND_ALIAS,
                [("alias", alias.to_owned())],
            );
        }
        if !aliases.insert(alias.to_owned()) {
            self.error_with(
                command.span,
                ISSUE_DUPLICATE_COMMAND_ALIAS,
                [("alias", alias.to_owned())],
            );
        }
        if paths.contains(alias) {
            self.error_with(
                command.span,
                ISSUE_ALIAS_COLLIDES_WITH_PATH,
                [("alias", alias.to_owned())],
            );
        }
    }

    /// Compare local bindings with the root-global namespace; this does not compare flag
    /// spellings.
    fn validate_global_surface_collisions(
        &mut self,
        label: &str,
        local_options: &[CliOption],
        local_operands: &[CliOperand],
        globals: &CliSurface,
    ) {
        let global_bindings = Self::global_bindings(globals);
        self.validate_global_option_collisions(label, local_options, &global_bindings);
        self.validate_global_operand_collisions(label, local_operands, &global_bindings);
    }

    /// Borrow a shared namespace from both global options and operands for cross-surface collision
    /// checks.
    fn global_bindings(globals: &CliSurface) -> FxHashSet<&str> {
        globals
            .options
            .iter()
            .map(|option| option.binding.as_str())
            .chain(
                globals
                    .operands
                    .iter()
                    .map(|operand| operand.binding.as_str()),
            )
            .collect()
    }

    /// Prevent a local option from overwriting any global argument-record binding.
    fn validate_global_option_collisions(
        &mut self,
        label: &str,
        options: &[CliOption],
        global_bindings: &FxHashSet<&str>,
    ) {
        for option in options {
            if global_bindings.contains(option.binding.as_str()) {
                self.error_with(
                    option.span,
                    ISSUE_LOCAL_OPTION_GLOBAL_COLLISION,
                    [
                        ("label", label.to_owned()),
                        ("binding", option.binding.clone()),
                    ],
                );
            }
        }
    }

    /// Prevent a local operand from overwriting any global argument-record binding.
    fn validate_global_operand_collisions(
        &mut self,
        label: &str,
        operands: &[CliOperand],
        global_bindings: &FxHashSet<&str>,
    ) {
        for operand in operands {
            if global_bindings.contains(operand.binding.as_str()) {
                self.error_with(
                    operand.span,
                    ISSUE_LOCAL_OPERAND_GLOBAL_COLLISION,
                    [
                        ("label", label.to_owned()),
                        ("binding", operand.binding.clone()),
                    ],
                );
            }
        }
    }

    /// Require command functions to receive CLI data through modifiers rather than ordinary
    /// parameters.
    fn validate_command_signature(&mut self, func: &FuncDecl, span: Span) {
        if !func.params.is_empty() {
            self.error(span, ISSUE_COMMAND_PARAMS_UNSUPPORTED);
        }
    }

    /// Select the first valid command annotation, preserving preceding strict braced-decoding
    /// failures as diagnostics. Once a name is found, later annotations are not inspected here;
    /// this is selection, not a duplicate-command-annotation check.
    fn imperium_annotation(&mut self, annotations: &[Annotation]) -> Option<radix_lexer::Symbol> {
        annotations
            .iter()
            .find_map(|annotation| match &annotation.kind {
                AnnotationKind::Command(imperium) => Some(imperium.name),
                AnnotationKind::Braced(braced) => {
                    match braced_imperium_nomen_strict(braced, self.interner) {
                        BracedView::Valid(nomen) => Some(nomen),
                        BracedView::Malformed(error) => {
                            self.malformed_annotation(error);
                            None
                        }
                        BracedView::Absent => None,
                    }
                }
                _ => None,
            })
    }

    /// Retain split segments for inspection even when raw slash placement makes the authored route
    /// invalid.
    fn command_path(&mut self, name: radix_lexer::Symbol, span: Span) -> Vec<String> {
        let raw = self.resolve(name);
        let parts = path_segments(&raw);
        if parts.is_empty() || raw.starts_with('/') || raw.ends_with('/') || raw.contains("//") {
            self.error_with(span, ISSUE_INVALID_COMMAND_PATH, [("path", raw)]);
        }
        parts
    }

    /// Resolve a syntax identifier through the originating interner, not through semantic name
    /// lookup.
    fn ident(&self, ident: &Ident) -> String {
        self.resolve(ident.name)
    }

    /// Own resolved spellings so normalized data does not borrow the interner, while symbols still
    /// refer to it.
    fn resolve(&self, symbol: radix_lexer::Symbol) -> String {
        self.interner.resolve(symbol).to_owned()
    }

    /// Attach a named diagnostic ID even when no additional diagnostic facts are needed.
    fn error(&mut self, span: Span, id: DiagnosticId) {
        self.error_with(span, id, []);
    }

    /// Centralize CLI diagnostic category and identity; prose selection belongs to later
    /// rendering.
    fn error_with<const N: usize>(
        &mut self,
        span: Span,
        id: DiagnosticId,
        args: [(&'static str, String); N],
    ) {
        let mut err = SemanticError::from_id(id, SemanticErrorKind::CliValidation, span);
        for (name, value) in args {
            err = err.with_arg(name, value);
        }
        self.errors.push(err);
    }

    /// Preserve strict annotation-decoder field/expectation facts in the CLI diagnostic channel.
    fn malformed_annotation(&mut self, error: BracedAnnotationError) {
        self.error_with(
            error.span,
            DiagnosticId::MalformedAnnotation,
            [
                ("annotation", error.annotation_label()),
                ("field", error.field_name().to_owned()),
                ("expected", error.expected.to_owned()),
            ],
        );
    }
}

/// Add routing context after validation; function symbols and module paths remain unchanged.
fn prefix_mounted_commands(commands: &mut [CliCommand], mount_prefix: &[String]) {
    for command in commands {
        let local_path = std::mem::take(&mut command.path);
        command.path = mount_prefix.iter().cloned().chain(local_path).collect();
        command.aliases = command
            .aliases
            .iter()
            .map(|alias| prefix_mounted_alias(mount_prefix, alias))
            .collect();
    }
}

/// Join a caller-owned prefix with alias segments using the same separator as canonical command
/// paths. Empty alias segments are removed even with an empty prefix; an invalid authored alias
/// remains accompanied by the diagnostic recorded before this normalization.
fn prefix_mounted_alias(mount_prefix: &[String], alias: &str) -> String {
    mount_prefix
        .iter()
        .cloned()
        .chain(path_segments(alias))
        .collect::<Vec<_>>()
        .join("/")
}

/// Produce a human-facing diagnostic label from the recovered route without using it as identity.
fn command_label(command: &CliCommand) -> String {
    format!("command '{}'", command.path.join("/"))
}

/// Split routing syntax while dropping empty pieces; callers must diagnose forbidden raw slash
/// placement.
fn path_segments(path: &str) -> Vec<String> {
    path.split('/')
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Distinguish root ownership from command-local placement when routing `ubique` declarations.
#[derive(Clone, Copy, PartialEq, Eq)]
enum SurfacePlacement {
    TopLevel,
    Command,
}

/// Ordered option/operand buckets awaiting independent uniqueness and rest-position validation.
#[derive(Default)]
struct CliSurface {
    options: Vec<CliOption>,
    operands: Vec<CliOperand>,
}

/// Recognize root ownership for orphan checks without repeating strict malformed-annotation
/// diagnostics.
fn has_cli_annotation(annotations: &[Annotation], interner: &Interner) -> bool {
    annotations.iter().any(|annotation| match &annotation.kind {
        AnnotationKind::Cli(_) => true,
        AnnotationKind::Braced(braced) => braced_cli_nomen(braced, interner).is_some(),
        _ => false,
    })
}

/// Borrow the first CLI argument modifier; absence is retained rather than diagnosed for commands.
fn command_argument_binding(modifiers: &[radix_syntax::FuncModifier]) -> Option<&Ident> {
    modifiers.iter().find_map(|modifier| match modifier {
        radix_syntax::FuncModifier::Arguments(ident) => Some(ident),
        _ => None,
    })
}

/// Accept only a genuinely empty block as a dispatcher body; other body forms remain executable
/// surface.
fn incipit_body_is_empty(body: &radix_syntax::IfBody) -> bool {
    matches!(body, radix_syntax::IfBody::Block(block) if block.statements.is_empty())
}

/// Choose the first recognized single-string metadata value without validating duplicates.
fn string_metadata(
    annotations: &[Annotation],
    interner: &Interner,
    family: AnnotationFamily,
) -> Option<String> {
    string_metadata_all(annotations, interner, family)
        .into_iter()
        .next()
}

/// Collect only statement annotations with one string token; malformed or other forms are silently
/// ignored. This is deliberately narrower than the strict CLI-family decoders: these optional
/// display strings do not establish a declaration's owner or argument binding.
fn string_metadata_all(
    annotations: &[Annotation],
    interner: &Interner,
    family: AnnotationFamily,
) -> Vec<String> {
    annotations
        .iter()
        .filter_map(|annotation| match &annotation.kind {
            AnnotationKind::Statement(stmt)
                if stmt.family == Some(family) && stmt.args.len() == 1 =>
            {
                match &stmt.args[0].kind {
                    radix_lexer::TokenKind::String(sym) => Some(interner.resolve(*sym).to_owned()),
                    _ => None,
                }
            }
            _ => None,
        })
        .collect()
}

#[cfg(test)]
#[path = "cli_test.rs"]
mod cli_test;
