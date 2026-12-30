//! Diagnostic records, phase-error identities, and source-context extraction.
//!
//! Producers supply error kinds and named facts; normalization in
//! `radix-module::diagnostics` combines them with codes from `radix-semantic`.
//! The resulting `Diagnostic` owns display data but not a source buffer or file
//! registry. Rendering and the policy that stops compilation live downstream.
//!
//! Builders preserve the supplied values without checking catalog membership,
//! argument uniqueness, or agreement between severity, phase, code, and kind.
//! Producers must keep those facts coherent and spans relative to the source
//! buffer used for context. Optional context may be absent for tooling and I/O
//! failures. Source helpers tolerate oversized and non-boundary byte offsets,
//! but do not validate a span's end or repair its stored coordinates.
//!
//! All operations are in-memory: even I/O-error conversion only describes an
//! existing failure. No files are read, diagnostics printed, or phases stopped.
//! `crate::Span` owns range operations; `crate::DiagnosticSpec` supplies shared
//! static metadata. Source-aware rendering lives in `radix-module::diagnostics`.

use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::{DiagnosticFix, DiagnosticId, Span};

/// Named, owned fact for catalog templates and machine-readable diagnostic matching.
///
/// Names are static keys, not positional slots; values need no interner or type
/// arena to interpret. This type performs no escaping or template validation.
/// Duplicate names are representable; argument lookup helpers use the first
/// match, so producers should supply each logical key once.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiagnosticArg {
    /// Static template key, such as `issue`, `expected`, or `name`.
    ///
    /// Empty and duplicate keys are not rejected by construction.
    pub name: &'static str,

    /// Owned source spelling, type description, or other template fact.
    ///
    /// Empty text is a present value, not a missing argument; renderers are
    /// responsible for presentation and terminal sanitization.
    pub value: String,
}

impl DiagnosticArg {
    /// Own the supplied value under a static key without validating either.
    #[must_use]
    pub fn new(name: &'static str, value: impl Into<String>) -> Self {
        Self {
            name,
            value: value.into(),
        }
    }
}

/// Reporting priority used by renderers and compilation policy.
///
/// This is data, not an instruction to terminate a phase. In particular,
/// `Diagnostic::is_error` checks only this value, independent of code or kind;
/// callers may explicitly change it when applying warning or permissive policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Severity {
    /// Fatal diagnostic that should prevent successful compilation.
    Error,

    /// Non-fatal diagnostic for suspicious code or discouraged usage.
    Warning,

    /// Advisory note that explains context without indicating a fault.
    Info,
}

/// Attribution supplied by the producer or phase-error converter.
///
/// Phase is independent of severity and typed error kind. A converter may use
/// the coarse `Analysis` attribution even for a more specific semantic finding.
/// `Display` produces lowercase labels such as `typecheck` and `codegen`, not
/// localized prose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DiagnosticPhase {
    /// Filesystem or source-loading failure.
    Io,

    /// Lexer/tokenization failure.
    Lex,

    /// Parser/grammar failure.
    Parse,

    /// Name resolution failure.
    Resolve,

    /// AST-to-HIR lowering failure.
    Lower,

    /// Type checking failure.
    Typecheck,

    /// Coarse semantic analysis failure when no narrower pass is exposed.
    Analysis,

    /// MIR lowering, validation, or inspection failure.
    Mir,

    /// Target code generation failure.
    Codegen,

    /// CLI/tooling policy failure outside a compiler phase.
    Tool,
}

impl fmt::Display for DiagnosticPhase {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            DiagnosticPhase::Io => "io",
            DiagnosticPhase::Lex => "lex",
            DiagnosticPhase::Parse => "parse",
            DiagnosticPhase::Resolve => "resolve",
            DiagnosticPhase::Lower => "lower",
            DiagnosticPhase::Typecheck => "typecheck",
            DiagnosticPhase::Analysis => "analysis",
            DiagnosticPhase::Mir => "mir",
            DiagnosticPhase::Codegen => "codegen",
            DiagnosticPhase::Tool => "tool",
        };
        f.write_str(name)
    }
}

/// Lexical failure classes produced before parsing begins.
///
/// These variants describe tokenization failures only. Syntax-level decisions
/// such as "unexpected token" or "missing expression" are intentionally not
/// modeled here. Owned by the diagnostics foundation so [`Diagnostic`] can
/// carry the typed kind without a dependency cycle on phase crates.
///
/// Variants use a fact-noun grammar, naming the failed fact or state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum LexErrorKind {
    /// String literal reached newline or EOF before its closing delimiter.
    UnterminatedString,

    /// Numeric literal text could not be parsed under its declared radix/form.
    NumberInvalid,

    /// Escape processing rejected a string escape sequence.
    EscapeInvalid,

    /// Character had no token meaning in the current lexer mode.
    CharacterUnexpected,

    /// C-style `//` or `/* */` comments are not part of the Faber lexical contract.
    CommentSyntaxInvalid,

    /// `#` appeared after other tokens on the same logical line.
    InlineComment,
}

/// Broad syntax-failure categories, independent of parser recovery state.
///
/// A category selects a phase catalog row; named arguments, notably `issue`,
/// distinguish causes within that row. The kind alone does not establish that
/// parsing stopped, recovered, or produced a usable syntax tree. Lexer failures
/// can pass through `LexError` while retaining their original typed identity in
/// `PhaseErrorKind`. Catalog mappings live in `radix-semantic`.
///
/// Variants name the failed fact or state, grouped by grammar area.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ParseErrorKind {
    // Lexer passthrough - allows treating lex/parse errors uniformly
    /// Lexer failure bridged through the parser; the original typed lexer kind
    /// may be retained separately.
    LexError,

    // General errors - fallback for uncommon cases
    /// Required token or grammar component is absent; arguments identify the expectation.
    Expected,
    /// Token or construct is not admitted at this syntax position.
    Unexpected,

    // Declaration errors - structural issues in top-level constructs
    /// A declaration repeats a modifier that may appear only once.
    ModifierDuplicate,
    /// Annotation syntax or its placement fails the parser contract.
    AnnotationInvalid,
    /// Declaration structure is invalid; the issue identifies the specific restriction.
    DeclarationInvalid,
    /// Modifier is not permitted on this declaration or in this position.
    ModifierInvalid,
    /// Function or closure parameter syntax or ordering is invalid.
    ParameterInvalid,
    /// Generic parameter syntax or its default is invalid.
    TypeParameterInvalid,
    /// Type declaration has no required body.
    ClassBodyAbsent,
    /// Type declaration has no required name.
    ClassNameAbsent,
    /// Function declaration has no required body.
    FunctionBodyAbsent,
    /// Function declaration has no required name.
    FunctionNameAbsent,

    // Statement errors - control flow and block structure issues
    /// Case arm does not satisfy the surrounding match or selection syntax.
    CasuArmInvalid,
    /// Case value is not a valid expression for this syntax form.
    CasuValueInvalid,
    /// Pattern does not satisfy the grammar at this position.
    PatternInvalid,
    /// Statement form or context is invalid; arguments distinguish its cause.
    StatementInvalid,
    /// Required block or statement body is missing.
    BlockAbsent,
    /// `∴` used in an illegal slot, not an invalid expression after a legal joint.
    ThereforeWrongContext,
    /// `ergo` used where a compact clausura requires `∴`.
    ErgoWrongContext,
    /// Control-flow construct has no required condition expression.
    ConditionAbsent,

    // Expression errors - malformed expressions and operators
    /// Expression is not a syntactically permitted assignment target.
    AssignmentTargetInvalid,
    /// Call argument syntax or argument-list structure is invalid.
    CallArgumentInvalid,
    /// Expression cannot be parsed or exceeds a parser expression limit.
    ExpressionInvalid,
    /// Literal form fails parser-level requirements after tokenization.
    LiteralInvalid,
    /// Member access lacks a valid member name or structure.
    MemberAccessInvalid,
    /// Operator placement or use does not satisfy expression grammar.
    OperatorInvalid,
    /// Grouping expression has no required closing delimiter.
    UnterminatedGroup,

    // Type annotation errors
    /// Type syntax is invalid or exceeds a parser type limit.
    TypeInvalid,
    /// Type annotation does not satisfy its surrounding syntax contract.
    TypeAnnotationInvalid,
    /// Generic parameter or argument list lacks its closing delimiter.
    UnterminatedTypeParams,

    // Import errors
    /// Import declaration does not satisfy import syntax.
    ImportInvalid,

    // Comment/trivia errors
    /// A `LineComment` token was not claimed by a legal attachment boundary
    /// (forward statement/member trivia, block end, or program end).
    CommentPlacementInvalid,
}

/// Semantic advisory categories normally reported with warning severity.
///
/// `SemanticErrorKind::Warning` carries these through the same transport as hard
/// errors. The category does not enforce severity: command policy may promote
/// warnings, and `Diagnostic` stores severity independently. Named facts describe
/// the particular finding; catalog code mappings live in `radix-semantic`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WarningKind {
    /// A local binding is not used by the lint analysis.
    UnusedVariable,
    /// An import is not used by the lint analysis.
    UnusedImport,
    /// A function is not used by the lint analysis.
    UnusedFunction,
    /// Control flow cannot reach a statement or block.
    UnreachableCode,
    /// A cast is redundant for the analyzed source and destination types.
    UnnecessaryCast,
    /// A construct has no effect for the selected target.
    TargetNoop,
    /// A `mut` parameter has no body demand requiring its exclusive mutable access.
    UnusedMutRefParam,
    /// An `own` parameter has no body demand requiring ownership transfer.
    UnusedMoveParam,
    /// An explicit unknown-type annotation weakens static type precision.
    ExplicitIgnotumAnnotation,
    /// An unguarded wildcard/binding arm absorbed the null constituent of a
    /// nullable scrutinee (`Option(_)` or a union containing `nihil`),
    /// silently treating null as a value.
    WildcardAbsorbsNull,
    /// A reassignable local binding is never reassigned.
    UnnecessaryVaria,
    /// A provider/file-interface export could not be remapped and was skipped;
    /// sibling exports in the same namespace may still be usable.
    FileInterfaceExportSkipped,
    /// A monomorphic `_` hole solved to a multi-member union. The source
    /// still looks monomorphic while the inferred type is a sum of
    /// alternatives; the warning makes that cross-shape explicit.
    MonomorphicHoleSolvedToUnion,
    /// A union `∪` hole solved to a single inhabitant type. The sum-shaped
    /// slot collapsed to one member; the warning makes that cross-shape
    /// explicit.
    UnionHoleSolvedMonomorphically,
    /// A string-typed `+` chain of 3+ operands contains at least one
    /// string-literal operand; a `§` string template would read better.
    PreferStringTemplate,
    /// A local binding uses `mut`; the lint recommends expressing the exclusive
    /// borrow as a `mut` parameter instead.
    DiscouragedMutLocal,
    /// A value binding uses the active locale's empty-collection marker
    /// spelling, making bare marker expressions visually ambiguous.
    EmptyMarkerShadowing,
    /// Scalar indexing is applied to unbounded UTF-8 `text`. The catalog
    /// recommends a bounded carrier or scalar iteration rather than repeated
    /// scalar selection from the start of the string.
    UnboundedTextusIndex,
    /// An `est M` type test names a member its operand union cannot hold,
    /// making the test statically dead.
    TypeTestMemberAbsent,
    /// An all-nominal union has no common members and must be narrowed before
    /// member access.
    UnionNoCommonMembers,
    /// Incompatible same-name method signatures across union constituents
    /// exclude the method from the union's common member set.
    UnionMethodSignatureShadowed,
    /// A declared function's cognitive complexity exceeded the applicable
    /// budget. Warn-only; promotion is the caller's deny policy.
    ComplexityBudgetExceeded,
    /// A `genus` member carries redundant `@ publica` visibility because members
    /// are public by default.
    RedundantMemberVisibility,
    /// Match coverage could not be computed for the supplied pattern kinds.
    /// Acceptance of the match is not proof that exhaustiveness was checked.
    CoverageUnchecked,
    /// A declared identifier starts with `_`, other than the bare `_` hole.
    /// The style lint discourages this because unmarked top-level declarations
    /// are already private.
    LeadingUnderscore,
    /// A type on a reference cycle can hold a closable field (`sermo` or a
    /// type implementing Norma's `Closable`). A retained reference cycle can
    /// prevent the last-reference cleanup that would otherwise close it.
    ClosableInCycle,
    /// A kernel has a trailing `u32` parameter with no recognized builtin name,
    /// suggesting reliance on the positional lane-id convention. The catalog
    /// recommends binding a `thread` iteration coordinate explicitly.
    PositionalLaneParam,
    /// A tensor index inside a kernel is not proven in bounds by the checker.
    /// The warning recommends a range-carrying index or `get`; it does not
    /// authorize unchecked access or prove a particular backend's check shape.
    UnprovenKernelIndex,
    /// An explicit narrow scalar annotation stores a proven fitting value from a wider integer slot.
    NarrowingAnnotationGuard,
    /// A quoted string literal escapes a quote; a guillemet block can express
    /// that text without escaping either quote character.
    PreferGuillemetQuote,
    /// A template mixes plain and numbered holes. Plain holes count from zero
    /// in their own order, ignoring numbered holes; the warning highlights
    /// potentially surprising argument selection without changing numbering.
    MixedTemplateHoles,
    /// A `capta` boundary has an infallible body, so its result's error variant
    /// is uninhabited and the boundary only wraps the normal result.
    TrapErrorChannelEmpty,
    /// An import binds through a retired migration-window tail (an unmarked
    /// name, a `* ut` wildcard, or a `fixum` member selector). The import
    /// still lowers as before; the warning names the authored form so it can
    /// be rewritten before the tails are refused.
    ImportBindingRetired,
    /// A `do batch` / `do all` block reads a tensor that an earlier launch in
    /// the same block wrote, forcing a host synchronization the author did not
    /// spell out.
    BatchHostSync,
    /// An untyped integer literal with no typed slot in a kernel defaults to `i32`.
    NucleumUntypedIntLiteral,
    /// A deprecated I/O form should be replaced by a console operation.
    IoFormDeprecated,
    /// `≅` / `≇` was used where both operands already share the same concrete type.
    RedundantValueEquality,
    /// A non-final block statement is a literal or a plain member path whose
    /// value is discarded without effect (for example `console.out "text"`).
    DiscardedPureExpression,
    /// A deprecated or retired reader-locale spelling (keyword, type, intrinsic, or library member).
    DeprecatedSpelling,
    /// Use of a declaration marked with `@ faber deprecated` (`@ faber obsoletum`).
    DeprecatedApiUse,
    /// Use of the deprecated `@ radix` annotation root instead of `@ faber`.
    DeprecatedRadixAnnotation,
    /// Two distinct identifier spellings in the same lexical scope share a UTS #39 confusable skeleton.
    ConfusableIdentifier,
    /// A generic type parameter is named a bare numeric-family keyword (`float`, `signed`, …)
    /// with no following identifier, so the name is an unconstrained parameter.
    BareNumericFamilyTypeParam,
    /// The top-of-file header comment block exceeds the configured line budget.
    LargeHeaderComment,
    /// The top-of-file header comment contains a license or SPDX notice.
    LicenseComment,
    /// A `for ∞` loop walks a counter by unit steps from a known start to a
    /// known end, which a bounded `for range` / `for exclusive` loop expresses.
    UnitStepUnboundedLoop,
    /// Repeated equality/inequality comparisons against the same stable operand
    /// can be expressed with collection membership (`∈` / `∉`).
    PreferMembership,
    /// A fallback or lossy integer conversion inside a kernel or `thread lane`
    /// body discards a known static range or symbolic axis bound.
    StaticFactLostConversion,
    /// A `mut` store, `if`-join, or `when` merge inside a kernel or
    /// `thread lane` body degrades a known static range or symbolic axis bound
    /// on an axis-linked or loop-bound/index/divisor integer local.
    StaticFactDegradedLocal,
}

/// Semantic diagnostic categories used by passes and command policy.
///
/// Kinds distinguish resolution, typing, control-flow, and access failures
/// without parsing display text. A kind selects a catalog family; `issue` and
/// other named arguments carry the precise cause. Membership does not prove
/// that a pass ran, that analysis completed, or that a target supports a form.
/// Renderers use catalog identity and templates rather than enum debug text.
///
/// Variants use a fact-noun grammar, naming the failed fact or state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SemanticErrorKind {
    // Name resolution
    /// A referenced variable cannot be resolved in the current scope.
    VariableUndefined,
    /// A referenced type cannot be resolved.
    TypeUndefined,
    /// A referenced function cannot be resolved.
    FunctionUndefined,
    /// A field or method is absent from the resolved receiver surface.
    MemberUndefined,
    /// Two definitions conflict in a namespace that requires uniqueness.
    DefinitionDuplicate,
    /// A required import cannot be found or supplied.
    ImportAbsent,
    /// Dependency resolution encountered a prohibited cycle.
    CircularDependency,
    /// AST-to-HIR lowering cannot represent or resolve the supplied construct.
    LoweringError,
    /// A CLI annotation or entry declaration violates its semantic contract.
    CliValidation,
    /// An annotation violates semantic placement or argument requirements.
    AnnotationInvalid,
    /// A declaration mixes distinct visibility tiers (`@ publica @ privata`).
    ConflictingVisibility,
    /// A binding hides another variable where shadowing is refused.
    ShadowedVariable,

    // Type errors
    /// An expression or value does not satisfy the expected type.
    TypeMismatch,
    /// Operand types do not support the requested operation.
    OperandTypesInvalid,
    /// A call targets a value that is not callable.
    NonCallable,
    /// The supplied argument count does not match the callable contract.
    ArityMismatch,
    /// Analysis requires an explicit type annotation that was not supplied.
    TypeAnnotationAbsent,
    /// A cast is not admitted for the source and destination types.
    CastInvalid,
    /// A conversion violates the source, target, or fallback contract.
    ConversionInvalid,
    /// A referenced declaration is marked unavailable for this use.
    UnavailableDeclaration,
    /// A function assigned to the air lane leaves its accepted pure subset.
    AirPurityViolation,
    /// A module constant initializer is not a compile-time constant, or its
    /// evaluation overflows or divides by zero.
    StaticInitializerInvalid,
    /// A build-time file embed cannot be resolved or does not fit its declared type.
    InsereInvalid,
    /// A read, write, or call crosses a member's visibility boundary, such as
    /// private access outside the type's methods or internal access across packages.
    MemberInaccessible,
    /// A build-time initializer is misplaced, reaches a forbidden effect,
    /// fails, or yields a value with no literal form.
    PraefixumInvalid,

    // Assignment
    /// An assignment attempts to change a non-reassignable binding.
    ImmutableAssignment,
    /// Assignment destination is not a writable place under semantic rules.
    AssignmentTargetInvalid,
    /// A binding is read before analysis can establish its initialization.
    UseBeforeInit,

    // Control flow
    /// A break has no enclosing construct that permits it.
    BreakOutsideBreakable,
    /// A continue has no enclosing loop.
    ContinueOutsideLoop,
    /// A return appears outside a function context.
    ReturnOutsideFunction,
    /// A required function result is not returned on all relevant paths.
    ReturnAbsent,

    // Pattern matching
    /// Checked match coverage leaves an input case unhandled.
    NonExhaustiveMatch,
    /// An earlier pattern already covers the inputs of this pattern.
    UnreachablePattern,
    /// A pattern repeats a case that must be unique.
    PatternDuplicate,
    /// An `omnia` match does not have the required single-enum scrutinee.
    OmniaRequiresEnum,
    /// An `omnia` match uses a catch-all instead of listing variants.
    OmniaForbidsCatchall,

    // Ownership and access checks are classified independently of rendering.
    /// A value is used after its ownership has been transferred.
    UseAfterMove,
    /// A borrow refers to a value whose ownership has already been transferred.
    BorrowOfMoved,
    /// Requested access conflicts with an existing mutable borrow.
    MutableBorrowConflict,
    /// Ownership cannot be extracted from this place or access mode.
    CannotMoveOut,
    /// A borrowed value cannot satisfy the required lifetime relationship.
    LifetimeMismatch,
    /// Mutation is attempted through a read-only borrowed value.
    AssignToImmutableBorrow,
    /// Acquisition or argument access modes do not satisfy the required contract.
    ModeMismatch,

    /// A legacy runtime-style top-level binding is used where only a
    /// compile-time constant is admitted. Runtime state belongs in a function.
    TopLevelBindingForbidden,

    /// A read-only value is shared into a writable binding without an explicit
    /// copy or ownership acquisition, which would bypass deep read-only access.
    ConstSharedIntoVar,

    /// A `copy` acquisition (value-side `copy e`, a `copy`-marked binding or
    /// parameter, or a call-site `copy` echo) whose value transitively holds a
    /// member that cannot be duplicated (a conversation handle or another
    /// closable resource with identity). The deep duplicate would silently
    /// share the resource; the refusal names the member path.
    CopyNonduplicable,

    /// A bounded-buffer value is captured from a named outer place by a closure.
    BoundedBufferCapture,

    // Warnings
    /// Advisory finding carried alongside semantic errors; normally non-fatal.
    Warning(WarningKind),
}

impl SemanticErrorKind {
    /// Return whether permissive check mode may report this hard error as a softer result.
    ///
    /// The downgrade set is restricted to missing symbols/imports because those
    /// can arise while users explore incomplete files. Type, control-flow, and
    /// lowering failures still indicate that the current program shape is known
    /// to be invalid. Returns `false` for all warnings and all other error kinds.
    /// This predicate does not change severity or grant permission to emit code.
    #[must_use]
    pub fn is_permissive_check_downgrade(self) -> bool {
        matches!(
            self,
            SemanticErrorKind::VariableUndefined
                | SemanticErrorKind::TypeUndefined
                | SemanticErrorKind::FunctionUndefined
                | SemanticErrorKind::MemberUndefined
                | SemanticErrorKind::ImportAbsent
        )
    }
}

/// Machine-readable phase error kind preserved through conversion.
///
/// Catalog `code` strings remain for human-readable docs and renderers. This
/// enum is the programmatic identity carrier so consumers do not reconstruct
/// kinds from Debug text or argument strings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PhaseErrorKind {
    /// Tokenization failure, including one carried through a parser error.
    Lex(LexErrorKind),
    /// Syntax failure produced by parsing rather than tokenization.
    Parse(ParseErrorKind),
    /// Semantic failure or advisory from analysis.
    Semantic(SemanticErrorKind),
}

/// Self-contained reporting record after phase-specific error normalization.
///
/// Severity controls `is_error`; phase, code, typed kind, and arguments describe
/// independent aspects of identity. Constructors and builders do not reconcile
/// them or enforce a catalog schema. Producers must also keep file, span, line,
/// and captured text in the same coordinate system. Changing one field later
/// does not refresh the others.
///
/// Missing context is valid for source-free failures. This record owns strings,
/// not a source registry or locale pack: consumers still need the matching
/// source buffer for rich span rendering. No constructor prints the diagnostic
/// or decides whether compilation may proceed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Diagnostic {
    /// Compilation policy and visual priority for the message.
    pub severity: Severity,

    /// Compiler phase that owns the diagnostic.
    pub phase: DiagnosticPhase,

    /// Default message: often a compact catalog identity, or prose for tooling.
    ///
    /// Localized renderers may select a template using `code` and `args` instead.
    /// The string is neither validated nor sanitized during construction.
    pub message: String,

    /// Static catalog code used by documentation, tests, and external tooling.
    ///
    /// `None` means no catalog identity was attached; arbitrary codes, including
    /// empty strings, are accepted without catalog validation.
    pub code: Option<&'static str>,

    /// Typed central-registry identity (`[EWI]nnnn`), when attached.
    ///
    /// Omitted from serialized JSON when `None` for backward compatibility
    /// during migration from legacy prefix/issue codes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostic_id: Option<DiagnosticId>,

    /// Optional typed phase identity, independent of `code` and `phase`.
    ///
    /// `None` means no kind was attached, as for tooling messages or phases
    /// without a variant in `PhaseErrorKind`; it does not mean no error occurred.
    pub error_kind: Option<PhaseErrorKind>,

    /// Ordered named facts for locale templates and documentation lookup.
    ///
    /// Empty means no facts were supplied. Duplicate keys are allowed, but
    /// `issue` and the lookup helpers select the first matching argument.
    pub args: Vec<DiagnosticArg>,

    /// Source name or path used for display and downstream source-buffer lookup.
    ///
    /// Empty means no file context. It need not identify an existing file;
    /// assigning it does not read, canonicalize, or resolve a path.
    pub file: String,

    /// Byte range in the source associated with `file`, or `None` if not supplied.
    ///
    /// A present span need not have a captured line. Producers, not builders,
    /// must establish bounds and coordinate agreement with the renderer's source.
    pub span: Option<Span>,

    /// One-based physical line in `file`, or `None` if no line was supplied.
    ///
    /// `with_source_context` computes this from the start offset; `serde` defaults
    /// it to `None` when absent in serialized data. Direct field assignment can
    /// bypass that computation. Consumers must not interpret [`Span::start`] as
    /// a physical line number; `display_location` uses bytes only as a fallback.
    #[serde(default)]
    pub line: Option<u32>,

    /// Captured source-line text for renderers, or `None` if not supplied.
    ///
    /// `with_source_context` omits the terminating LF and clips long lines;
    /// `with_source_line` accepts arbitrary text. `Some("")` is a present empty
    /// line, distinct from missing context. This is not the full source buffer.
    pub source_line: Option<String>,

    /// Optional remediation text, with `None` meaning no guidance was supplied.
    ///
    /// Locale templates may supply their own help. Empty text is accepted as a
    /// present value; this field does not encode a success or failure condition.
    pub help: Option<String>,

    /// Optional structured source edits proposed for this diagnostic.
    ///
    /// Empty means no structured fix was supplied; omitted from serialized JSON
    /// when empty for backward compatibility. Edit spans share the source buffer
    /// and coordinate origin of `span`, and producers must keep replacement text
    /// projected to the file's active reader locale.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fixes: Vec<DiagnosticFix>,
}

impl Diagnostic {
    /// Create a source-free, uncoded diagnostic with the given severity and message.
    ///
    /// Attribution defaults to `DiagnosticPhase::Tool`; arguments, fixes, and filename
    /// are empty and all optional fields are `None`. No catalog lookup occurs.
    #[must_use]
    pub fn new(severity: Severity, message: impl Into<String>) -> Self {
        Self {
            severity,
            phase: DiagnosticPhase::Tool,
            message: message.into(),
            code: None,
            diagnostic_id: None,
            error_kind: None,
            args: Vec::new(),
            file: String::new(),
            span: None,
            line: None,
            source_line: None,
            help: None,
            fixes: Vec::new(),
        }
    }

    /// Create a diagnostic initialized from a central-registry [`DiagnosticId`].
    ///
    /// Sets `severity` to `id.severity()`, `code` to `Some(id.code())`, and
    /// `diagnostic_id` to `Some(id)`. Phase defaults to `DiagnosticPhase::Tool`.
    #[must_use]
    pub fn from_id(id: DiagnosticId, message: impl Into<String>) -> Self {
        Self::new(id.severity(), message)
            .with_code(id.code())
            .with_id(id)
    }

    /// Create a diagnostic from a [`DiagnosticId`] with its flat `[EWI]nnnn` code.
    ///
    /// Sets `severity` to `id.severity()`, `diagnostic_id` to `Some(id)`, `code`
    /// to `Some(id.code())`, and `message` to `id.code().to_owned()` with no
    /// `"issue"` argument.
    #[must_use]
    pub fn from_id_bridged(id: DiagnosticId) -> Self {
        Self::from_id_bridged_with_message(id, id.code())
    }

    /// Create a diagnostic from a [`DiagnosticId`] with its flat `[EWI]nnnn` code
    /// while keeping caller-supplied prose in `message` (used by backend, package,
    /// and I/O diagnostics whose message carries non-template detail).
    #[must_use]
    pub fn from_id_bridged_with_message(id: DiagnosticId, message: impl Into<String>) -> Self {
        Self::new(id.severity(), message)
            .with_id(id)
            .with_code(id.code())
    }

    /// Create an error-severity diagnostic with the other defaults of `Self::new`.
    ///
    /// Construction records a fault; it does not stop compilation.
    #[must_use]
    pub fn error(message: impl Into<String>) -> Self {
        Self::new(Severity::Error, message)
    }

    /// Create a warning-severity diagnostic with the other defaults of `Self::new`.
    ///
    /// A caller may later promote it through explicit command policy.
    #[must_use]
    pub fn warning(message: impl Into<String>) -> Self {
        Self::new(Severity::Warning, message)
    }

    /// Replace phase attribution without changing severity, code, or typed kind.
    ///
    /// The caller is responsible for agreement with the diagnostic's producer.
    #[must_use]
    pub fn with_phase(mut self, phase: DiagnosticPhase) -> Self {
        self.phase = phase;
        self
    }

    /// Attach or replace a catalog code without checking membership or changing the message.
    #[must_use]
    pub fn with_code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }

    /// Attach a typed central-registry identity without altering `severity` or `code`.
    ///
    /// Keeping `severity` and `code` intact allows callers to preserve explicit
    /// severity promotions (such as `--deny-warnings`) and legacy bridge codes
    /// during migration.
    #[must_use]
    pub fn with_id(mut self, id: DiagnosticId) -> Self {
        self.diagnostic_id = Some(id);
        self
    }

    /// Attach a [`DiagnosticId`] and populate its flat `[EWI]nnnn` code on an
    /// existing diagnostic (such as one built by [`Diagnostic::io_error`]),
    /// stripping any legacy `"issue"` argument.
    #[must_use]
    pub fn with_bridged_id(mut self, id: DiagnosticId) -> Self {
        self.diagnostic_id = Some(id);
        self.code = Some(id.code());
        self.args.retain(|arg| arg.name != "issue");
        self
    }

    /// Return the attached central-registry [`DiagnosticId`], if any.
    #[must_use]
    pub fn diagnostic_id(&self) -> Option<DiagnosticId> {
        self.diagnostic_id
    }

    /// Replace the typed error identity without inferring phase, severity, or catalog code.
    #[must_use]
    pub fn with_error_kind(mut self, kind: PhaseErrorKind) -> Self {
        self.error_kind = Some(kind);
        self
    }

    /// Store a lexer kind, replacing any previous typed identity.
    ///
    /// Does not set phase to `Lex` or select the corresponding catalog code.
    #[must_use]
    pub fn with_lex_kind(mut self, kind: LexErrorKind) -> Self {
        self.error_kind = Some(PhaseErrorKind::Lex(kind));
        self
    }

    /// Return the stored lexer kind, regardless of phase attribution.
    ///
    /// `None` means no typed kind is present or it belongs to another phase.
    #[must_use]
    pub fn lex_kind(&self) -> Option<LexErrorKind> {
        match self.error_kind {
            Some(PhaseErrorKind::Lex(kind)) => Some(kind),
            _ => None,
        }
    }

    /// Store a parser kind, replacing any previous typed identity.
    ///
    /// Does not set phase to `Parse` or select the corresponding catalog code.
    #[must_use]
    pub fn with_parse_kind(mut self, kind: ParseErrorKind) -> Self {
        self.error_kind = Some(PhaseErrorKind::Parse(kind));
        self
    }

    /// Return the stored parser kind, regardless of phase attribution.
    ///
    /// `None` means no typed kind is present or it belongs to another phase.
    #[must_use]
    pub fn parse_kind(&self) -> Option<ParseErrorKind> {
        match self.error_kind {
            Some(PhaseErrorKind::Parse(kind)) => Some(kind),
            _ => None,
        }
    }

    /// Store a semantic kind, replacing any previous typed identity.
    ///
    /// Does not change phase, code, or severity, even for a warning kind.
    #[must_use]
    pub fn with_semantic_kind(mut self, kind: SemanticErrorKind) -> Self {
        self.error_kind = Some(PhaseErrorKind::Semantic(kind));
        self
    }

    /// Return the stored semantic kind, regardless of phase attribution.
    ///
    /// `None` means no typed kind is present or it belongs to another phase.
    #[must_use]
    pub fn semantic_kind(&self) -> Option<SemanticErrorKind> {
        match self.error_kind {
            Some(PhaseErrorKind::Semantic(kind)) => Some(kind),
            _ => None,
        }
    }

    /// Replace all named facts with the supplied vector, preserving its order.
    ///
    /// An empty vector clears the facts. Keys and values are not validated or
    /// deduplicated, and the message is not rebuilt from the new arguments.
    #[must_use]
    pub fn with_args(mut self, args: Vec<DiagnosticArg>) -> Self {
        self.args = args;
        self.refine_envelope_id();
        self
    }

    /// Append one owned named fact without replacing earlier occurrences of its key.
    ///
    /// Lookup helpers return the first match; appending a repeated `issue` does
    /// not override the issue used for labels or documentation lookup.
    #[must_use]
    pub fn with_arg(mut self, name: &'static str, value: impl Into<String>) -> Self {
        self.args.push(DiagnosticArg::new(name, value));
        if name == "issue" {
            self.refine_envelope_id();
        }
        self
    }

    /// Refine recognized semantic, backend, and package envelope issues to their registered IDs.
    /// Recognized issues are removed after refinement; unknown issues remain unchanged (except
    /// for the existing backend and package `_not_yet` fallback).
    fn refine_envelope_id(&mut self) {
        let Some(issue) = self.issue() else {
            return;
        };
        if self.diagnostic_id.is_none()
            && self.semantic_kind() == Some(SemanticErrorKind::OperandTypesInvalid)
        {
            let specific = match issue {
                "tensor_slice_view_requires_static_shape" => {
                    Some(DiagnosticId::TensorSliceViewRequiresStaticShape)
                }
                "tensor_slice_view_target_unsupported" => {
                    Some(DiagnosticId::TensorSliceViewTargetUnsupported)
                }
                _ => None,
            };
            if let Some(id) = specific {
                self.diagnostic_id = Some(id);
                self.code = Some(id.code());
                self.args.retain(|arg| arg.name != "issue");
                return;
            }
        }
        match self.diagnostic_id {
            Some(DiagnosticId::CodegenSourceReemissionFailed) => {
                if let Some(specific) = refine_codegen_envelope_reason(issue) {
                    self.diagnostic_id = Some(specific);
                    self.code = Some(specific.code());
                    self.args.retain(|arg| arg.name != "issue");
                } else if issue.ends_with("_not_yet") {
                    self.diagnostic_id = Some(DiagnosticId::CodegenUnsupportedNotYet);
                    self.code = Some(DiagnosticId::CodegenUnsupportedNotYet.code());
                }
            }
            Some(DiagnosticId::PackageBuildFailed) => {
                if let Some(specific) = refine_package_envelope_reason(issue)
                    .or_else(|| refine_codegen_envelope_reason(issue))
                {
                    self.diagnostic_id = Some(specific);
                    self.code = Some(specific.code());
                    self.args.retain(|arg| arg.name != "issue");
                } else if issue.ends_with("_not_yet") {
                    self.diagnostic_id = Some(DiagnosticId::PackageFeatureNotYet);
                    self.code = Some(DiagnosticId::PackageFeatureNotYet.code());
                }
            }
            _ => {}
        }
    }

    /// Replace severity for explicit command policy, including promotion or downgrade.
    ///
    /// Identity, phase, and message are unchanged; subsequent `is_error` calls
    /// observe the replacement severity only.
    #[must_use]
    pub fn with_severity(mut self, severity: Severity) -> Self {
        self.severity = severity;
        self
    }

    /// Replace the display/source-lookup name without touching any source context.
    ///
    /// Empty removes the name. Existing span, line, and snippet remain unchanged;
    /// no file is opened or path resolved.
    #[must_use]
    pub fn with_file(mut self, file: impl Into<String>) -> Self {
        self.file = file.into();
        self
    }

    /// Attach or replace a byte span without validating bounds or deriving line context.
    ///
    /// The caller must keep the filename, source buffer, and any existing line
    /// information consistent with the new coordinates.
    #[must_use]
    pub fn with_span(mut self, span: Span) -> Self {
        self.span = Some(span);
        self
    }

    /// Attach an owned snippet without deriving a line number or changing the span.
    ///
    /// Text is accepted verbatim, including empty text, newlines, and long lines;
    /// this setter does not apply the source-extraction clipping limit.
    #[must_use]
    pub fn with_source_line(mut self, line: impl Into<String>) -> Self {
        self.source_line = Some(line.into());
        self
    }

    /// Attach coherent source context from an already available UTF-8 buffer.
    ///
    /// `file` is a display/lookup name, not a path to read. The caller must pass
    /// the buffer and coordinate origin that produced `span`. The span is stored
    /// unchanged; only extraction clamps its start to the buffer length and
    /// snaps it down to a UTF-8 boundary. Its end is not consulted or validated.
    ///
    /// Replaces file, span, physical line, and captured snippet. The snippet is
    /// clipped by `get_line_at_offset`; `offset_to_line` supplies the line number.
    /// Their EOF policies differ: after a final LF the snippet is empty while
    /// the line number remains on the final physical line. No source is retained
    /// beyond the owned snippet, and no I/O is performed.
    #[must_use]
    pub fn with_source_context(mut self, file: &str, source: &str, span: Span) -> Self {
        file.clone_into(&mut self.file);
        self.span = Some(span);
        self.line = Some(offset_to_line(source, span.start as usize));
        self.source_line = Some(get_line_at_offset(source, span.start as usize));
        self
    }

    /// Return the best available location, preferring a physical line over bytes.
    ///
    /// A stored line produces `file:line`; otherwise a span produces
    /// `file:start_byte`. The numeric value is returned alone if the filename is
    /// empty. With neither line nor span, returns the filename, possibly empty.
    /// No source is read to improve or validate the location, and the byte
    /// fallback has no suffix distinguishing it from a physical line number.
    #[must_use]
    pub fn display_location(&self) -> String {
        match (self.line, self.span) {
            (Some(line), _) if self.file.is_empty() => line.to_string(),
            (Some(line), _) => format!("{}:{line}", self.file),
            (_, Some(span)) if self.file.is_empty() => span.start.to_string(),
            (_, Some(span)) => format!("{}:{}", self.file, span.start),
            _ => self.file.clone(),
        }
    }

    /// Attach or replace remediation text without applying locale or display escaping.
    ///
    /// Empty text remains `Some("")`, rather than clearing the field.
    #[must_use]
    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into());
        self
    }

    /// Append one structured source fix without validating spans against a source buffer.
    #[must_use]
    pub fn with_fix(mut self, fix: DiagnosticFix) -> Self {
        self.fixes.push(fix);
        self
    }

    /// Replace all structured source fixes with the supplied vector, preserving order.
    #[must_use]
    pub fn with_fixes(mut self, fixes: Vec<DiagnosticFix>) -> Self {
        self.fixes = fixes;
        self
    }

    /// Borrow the first `issue` argument, including an explicitly empty value.
    ///
    /// `None` means the key is absent, not that the diagnostic lacks a code.
    #[must_use]
    pub fn issue(&self) -> Option<&str> {
        self.args
            .iter()
            .find(|arg| arg.name == "issue")
            .map(|arg| arg.value.as_str())
    }

    /// Return the effective diagnostic code, preferring explicit `code` and falling back
    /// to the attached central-registry [`DiagnosticId`].
    #[must_use]
    pub fn effective_code(&self) -> Option<&'static str> {
        self.code
            .or_else(|| self.diagnostic_id.map(DiagnosticId::code))
    }

    /// Allocate the flat documentation/explain key for this diagnostic.
    ///
    /// Returns `None` without a code or [`DiagnosticId`].
    #[must_use]
    pub fn lookup_key(&self) -> Option<String> {
        self.effective_code().map(str::to_owned)
    }

    /// Return the same optional identity as `lookup_key` for renderer labels.
    ///
    /// No code means no label; the message is not used as a fallback here.
    #[must_use]
    pub fn display_label(&self) -> Option<String> {
        self.lookup_key()
    }

    /// Return whether the current severity is exactly `Severity::Error`.
    ///
    /// Code, phase, and typed kind have no effect on this predicate.
    #[must_use]
    pub fn is_error(&self) -> bool {
        self.severity == Severity::Error
    }

    /// Describe an existing filesystem read failure without attempting another read.
    ///
    /// Produces an uncoded error attributed to `Io`, with no span or line.
    /// [`Self::file`] and the `path` argument use the display form of the supplied
    /// path. The `base` fact is its nonempty parent or `.`, not a canonicalized
    /// working directory; `artifact` is inferred from its filename or extension.
    /// The prose names the artifact, base, and I/O error instead of repeating
    /// the full attempted path as a separate message component.
    #[must_use]
    pub fn io_error(path: &Path, err: &std::io::Error) -> Self {
        let base = path
            .parent()
            .filter(|base| !base.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let artifact = io_artifact(path);
        Self::error(format!(
            "cannot read {artifact} resolved against '{}': {err}",
            base.display()
        ))
        .with_phase(DiagnosticPhase::Io)
        .with_file(path.display().to_string())
        .with_arg("path", path.display().to_string())
        .with_arg("base", base.display().to_string())
        .with_arg("artifact", artifact)
    }

    /// Wrap backend failure text in an error with code `CODEGEN001` and phase `Codegen`.
    ///
    /// The message is prefixed with `code generation failed: `. File, source
    /// context, typed kind, arguments, and help retain the empty defaults; callers
    /// may attach a span or issue afterward. No backend or renderer is invoked.
    #[must_use]
    pub fn codegen_error(message: &str) -> Self {
        Self::from_id_bridged_with_message(
            DiagnosticId::CodegenSourceReemissionFailed,
            format!("code generation failed: {message}"),
        )
        .with_phase(DiagnosticPhase::Codegen)
    }
}

/// Classify the attempted artifact by case-sensitive UTF-8 basename or extension.
///
/// This is a reporting hint, not a filesystem probe: missing or unrecognized
/// names fall back to `file`. Special basenames take precedence over extensions.
fn io_artifact(path: &Path) -> &'static str {
    match (
        path.file_name().and_then(|name| name.to_str()),
        path.extension().and_then(|extension| extension.to_str()),
    ) {
        (Some("faber.toml"), _) => "manifest",
        (Some("pack.toml"), _) => "locale pack",
        (_, Some("fab" | "proba")) => "source file",
        _ => "file",
    }
}

/// Build the compact default message from a code and named facts.
///
/// Build the flat diagnostic identity string for `code`.
#[must_use]
pub fn diagnostic_identity(code: &str, _args: &[DiagnosticArg]) -> String {
    code.to_owned()
}

/// Map a backend codegen envelope reason string to its specific [`DiagnosticId`].
fn refine_codegen_envelope_reason(reason: &str) -> Option<DiagnosticId> {
    match reason {
        "unsupported_mir_lowering_tensor_slice_window_used_as_a_value_not_yet" => {
            Some(DiagnosticId::UnsupportedMirLoweringTensorSliceWindowUsedAsAValueNotYet)
        }
        "unsupported_mir_lowering_tensor_slice_window_as_a_copy_into_target_not_yet" => {
            Some(DiagnosticId::UnsupportedMirLoweringTensorSliceWindowAsACopyIntoTargetNotYet)
        }
        "unsupported_mir_lowering_space_traversal_capacity_exceeds_host_index_range_not_yet" => {
            Some(DiagnosticId::SpaceTraversalCapacityExceedsHostIndex)
        }
        "unsupported_mir_lowering_space_axis_range_exceeds_host_index_arithmetic_not_yet" => {
            Some(DiagnosticId::SpaceAxisRangeExceedsHostIndex)
        }
        "c_constant_initialization_cycle" => Some(DiagnosticId::CConstantInitializationCycle),
        "c_reduction_prelude_unsupported_not_yet" => {
            Some(DiagnosticId::CReductionPreludeUnsupportedNotYet)
        }
        "complex_type_target_unsupported_not_yet" => {
            Some(DiagnosticId::ComplexTypeTargetUnsupportedNotYet)
        }
        "go_vacua_shape_unsupported_not_yet" => Some(DiagnosticId::GoVacuaShapeUnsupportedNotYet),
        "go_vector_zero_width_unsupported_not_yet" => {
            Some(DiagnosticId::GoVectorZeroWidthUnsupportedNotYet)
        }
        "mir_wasm_binary_encode_failed" => Some(DiagnosticId::MirWasmBinaryEncodeFailed),
        "mir_wasm_kernel_body_unsupported" => Some(DiagnosticId::MirWasmKernelBodyUnsupported),
        "mir_wasm_read_all_unsupported_not_yet" => {
            Some(DiagnosticId::MirWasmReadAllUnsupportedNotYet)
        }
        "mir_wasm_read_line_unsupported_not_yet" => {
            Some(DiagnosticId::MirWasmReadLineUnsupportedNotYet)
        }
        "mir_wasm_tensor_lift_arity_unsupported" => {
            Some(DiagnosticId::MirWasmTensorLiftArityUnsupported)
        }
        "mir_wasm_tensor_lift_destination_unsupported" => {
            Some(DiagnosticId::MirWasmTensorLiftDestinationUnsupported)
        }
        "mir_wasm_tensor_lift_op_unsupported_not_yet" => {
            Some(DiagnosticId::MirWasmTensorLiftOpUnsupportedNotYet)
        }
        "mir_wasm_tensor_lift_operand_width_unsupported_not_yet" => {
            Some(DiagnosticId::MirWasmTensorLiftOperandWidthUnsupportedNotYet)
        }
        "mir_wasm_tensor_lift_result_unsupported" => {
            Some(DiagnosticId::MirWasmTensorLiftResultUnsupported)
        }
        "mir_wasm_tensor_lift_source_unsupported" => {
            Some(DiagnosticId::MirWasmTensorLiftSourceUnsupported)
        }
        "mir_wasm_tensor_lift_unsupported" => Some(DiagnosticId::MirWasmTensorLiftUnsupported),
        "reducta_carry_target_unsupported_not_yet" => {
            Some(DiagnosticId::ReductionCarryTargetUnsupportedNotYet)
        }
        "reduction_binder_conversion_target_unsupported_not_yet" => {
            Some(DiagnosticId::ReductionBinderConversionTargetUnsupportedNotYet)
        }
        "rust_contract_alias_conflict_unsupported_not_yet" => {
            Some(DiagnosticId::RustContractAliasConflictUnsupportedNotYet)
        }
        "rust_projected_alias_conflict_unsupported_not_yet" => {
            Some(DiagnosticId::RustProjectedAliasConflictUnsupportedNotYet)
        }
        "rust_rebound_alias_capture_unsupported_not_yet" => {
            Some(DiagnosticId::RustReboundAliasCaptureUnsupportedNotYet)
        }
        "rust_rebound_alias_param_source_unsupported_not_yet" => {
            Some(DiagnosticId::RustReboundAliasParamSourceUnsupportedNotYet)
        }
        "rust_rebound_alias_shared_borrow_unsupported_not_yet" => {
            Some(DiagnosticId::RustReboundAliasSharedBorrowUnsupportedNotYet)
        }
        "rust_reduction_prelude_unsupported_not_yet" => {
            Some(DiagnosticId::RustReductionPreludeUnsupportedNotYet)
        }
        "unbounded_range_loop_target_unsupported_not_yet" => {
            Some(DiagnosticId::UnboundedRangeLoopTargetUnsupportedNotYet)
        }
        "unsupported_mir_lowering_reduction_binder_conversion_prelude_not_yet" => {
            Some(DiagnosticId::UnsupportedMirLoweringReductionBinderConversionPreludeNotYet)
        }
        "go_bare_conversio_in_failable_context" => {
            Some(DiagnosticId::GoBareConversionInFailableContext)
        }
        "go_size_value_unbound" => Some(DiagnosticId::GoSizeValueUnbound),
        "rust_typed_handled_parse_conversion_not_yet" => {
            Some(DiagnosticId::RustTypedHandledParseConversionNotYet)
        }
        "emitted_kernel_parallel_lowering_unavailable" => {
            Some(DiagnosticId::EmittedKernelParallelLoweringUnavailable)
        }
        "target_unavailable" => Some(DiagnosticId::CodegenTargetUnavailable),
        "library_binding_wrapper_failed" => Some(DiagnosticId::LibraryBindingWrapperFailed),
        "codegen_unsupported_not_yet" => Some(DiagnosticId::CodegenUnsupportedNotYet),
        "swift_return_only_size_axis_unsupported_not_yet" => {
            Some(DiagnosticId::SwiftReturnOnlySizeAxisUnsupportedNotYet)
        }
        "swift_return_only_size_callee_unsupported_not_yet" => {
            Some(DiagnosticId::SwiftReturnOnlySizeCalleeUnsupportedNotYet)
        }
        "swift_return_only_size_cli_args_unsupported_not_yet" => {
            Some(DiagnosticId::SwiftReturnOnlySizeCliArgsUnsupportedNotYet)
        }
        "swift_return_only_size_method_unsupported_not_yet" => {
            Some(DiagnosticId::SwiftReturnOnlySizeMethodUnsupportedNotYet)
        }
        "non_byte_bits_target_unsupported_not_yet" => {
            Some(DiagnosticId::NonByteBitsTargetUnsupportedNotYet)
        }
        _ => None,
    }
}

/// Package/device envelope reason strings paired with their specific [`DiagnosticId`].
const PACKAGE_ENVELOPE_REASONS: &[(&str, DiagnosticId)] = &[
    (
        "E_DEVICE_BUDGET_EXCEEDED",
        DiagnosticId::DeviceBudgetExceeded,
    ),
    ("E_DEVICE_INTERNAL", DiagnosticId::DeviceInternal),
    ("E_DEVICE_INVALID_HANDLE", DiagnosticId::DeviceInvalidHandle),
    ("E_DEVICE_KERNEL_FAULT", DiagnosticId::DeviceKernelFault),
    ("E_DEVICE_NONE_ADMITTED", DiagnosticId::DeviceNoneAdmitted),
    ("E_DEVICE_OUT_OF_MEMORY", DiagnosticId::DeviceOutOfMemory),
    ("E_DEVICE_UNAVAILABLE", DiagnosticId::DeviceUnavailable),
    ("E_DEVICE_UNSUPPORTED", DiagnosticId::DeviceUnsupported),
    (
        "E_DEVICE_UNSUPPORTED_not_yet",
        DiagnosticId::DeviceUnsupportedNotYet,
    ),
    ("E_FORBIDDEN", DiagnosticId::Forbidden),
    ("E_INTERNAL", DiagnosticId::Internal),
    ("E_INVALID_ARGS", DiagnosticId::InvalidArgs),
    ("E_TIMEOUT", DiagnosticId::Timeout),
    ("c_compile_failed", DiagnosticId::CCompileFailed),
    ("c_compiler_unavailable", DiagnosticId::CCompilerUnavailable),
    ("c_link_failed", DiagnosticId::CLinkFailed),
    ("c_runtime_unavailable", DiagnosticId::CRuntimeUnavailable),
    (
        "cluster_configuration_invalid",
        DiagnosticId::ClusterConfigurationInvalid,
    ),
    (
        "contract_target_mismatch",
        DiagnosticId::ContractTargetMismatch,
    ),
    (
        "device_buffer_uninitialized",
        DiagnosticId::DeviceBufferUninitialized,
    ),
    (
        "device_dependency_cycle",
        DiagnosticId::DeviceDependencyCycle,
    ),
    (
        "device_kernel_abi_unsupported",
        DiagnosticId::DeviceKernelAbiUnsupported,
    ),
    (
        "device_kernel_decomposition_unsupported",
        DiagnosticId::DeviceKernelDecompositionUnsupported,
    ),
    ("device_run_failed", DiagnosticId::DeviceRunFailed),
    ("device_runtime_failure", DiagnosticId::DeviceRuntimeFailure),
    ("device_target_limit", DiagnosticId::DeviceTargetLimit),
    ("evm_unsupported", DiagnosticId::EvmUnsupported),
    (
        "invalid_mir_applied_class_field_materialization_limit_exceeded",
        DiagnosticId::InvalidMirAppliedClassFieldMaterializationLimitExceeded,
    ),
    (
        "invalid_mir_runtime_generic_shape_has_no_stable_formal_carrier_witness",
        DiagnosticId::InvalidMirRuntimeGenericShapeHasNoStableFormalCarrierWitness,
    ),
    (
        "kernel_target_requirements_not_met",
        DiagnosticId::KernelTargetRequirementsNotMet,
    ),
    (
        "package_target_unsupported",
        DiagnosticId::PackageTargetUnsupported,
    ),
    (
        "wasm_browser_glue_unresolved_import",
        DiagnosticId::WasmBrowserGlueUnresolvedImport,
    ),
    (
        "package_edition_unsupported",
        DiagnosticId::PackageEditionUnsupported,
    ),
    ("unknown_library_module", DiagnosticId::UnknownLibraryModule),
    ("test_only_source", DiagnosticId::TestOnlySource),
    (
        "package_feature_not_yet",
        DiagnosticId::PackageFeatureNotYet,
    ),
    (
        "package_mir_cli_surface_unsupported",
        DiagnosticId::PackageMirCliSurfaceUnsupported,
    ),
    (
        "unsupported_mir_lowering_tensor_slice_window_used_as_a_value_not_yet",
        DiagnosticId::UnsupportedMirLoweringTensorSliceWindowUsedAsAValueNotYet,
    ),
    (
        "unsupported_mir_lowering_tensor_slice_window_as_a_copy_into_target_not_yet",
        DiagnosticId::UnsupportedMirLoweringTensorSliceWindowAsACopyIntoTargetNotYet,
    ),
    (
        "unsupported_mir_lowering_kernel_tensor_slice_used_as_a_value",
        DiagnosticId::UnsupportedMirLoweringKernelTensorSliceValue,
    ),
    (
        "unsupported_mir_lowering_async_value_carrier_not_yet",
        DiagnosticId::AsyncValueCarrierNotYet,
    ),
    (
        "unsupported_mir_lowering_method_call_before_runtime_provider_mir_lowering_not_yet",
        DiagnosticId::UnsupportedMirLoweringMethodCallBeforeRuntimeProviderNotYet,
    ),
    (
        "rust_mutable_payload_binding_not_built",
        DiagnosticId::RustMutablePayloadBindingNotBuilt,
    ),
    (
        "target_not_in_this_build",
        DiagnosticId::TargetNotInThisBuild,
    ),
    ("E_DEVICE_DESCRIPTOR", DiagnosticId::DeviceDescriptorInvalid),
    (
        "E_DEVICE_BOUNDARY_ABI",
        DiagnosticId::DeviceBoundaryAbiViolation,
    ),
    ("E_DEVICE_HOSTILE_EFFECT", DiagnosticId::DeviceHostileEffect),
    (
        "training_record_gradient_slot_not_yet",
        DiagnosticId::TrainingRecordGradientSlotNotYet,
    ),
    ("E_NO_DEVICE_PROGRAM", DiagnosticId::NoDeviceProgram),
    ("E_AMD_PARTITIONS", DiagnosticId::AmdPartitionsUnsupported),
    (
        "interface_export_unrepresentable",
        DiagnosticId::InterfaceExportUnrepresentable,
    ),
    ("missing_library_home", DiagnosticId::MissingLibraryHome),
    (
        "package_device_providers_invalid",
        DiagnosticId::PackageDeviceProvidersInvalid,
    ),
    (
        "package_device_steps_retired",
        DiagnosticId::PackageDeviceStepsRetired,
    ),
    (
        "package_swift_merge_collision",
        DiagnosticId::PackageSwiftMergeCollision,
    ),
];

/// Map a package/device envelope reason string to its specific [`DiagnosticId`].
fn refine_package_envelope_reason(reason: &str) -> Option<DiagnosticId> {
    PACKAGE_ENVELOPE_REASONS
        .iter()
        .find_map(|&(key, id)| (key == reason).then_some(id))
}

impl DiagnosticId {
    /// Whether this diagnostic belongs to the package/product failure family
    /// (`PackageBuildFailed` or any refined package envelope reason).
    #[must_use]
    pub fn is_package_diagnostic(self) -> bool {
        self == Self::PackageBuildFailed
            || PACKAGE_ENVELOPE_REASONS.iter().any(|&(_, id)| id == self)
    }
}

/// Clone the first argument with the exact, case-sensitive name.
///
/// `None` means no matching key, including when the slice is empty. An empty
/// matching value returns `Some("")`; later duplicates never override it.
/// Values are already strings: despite the name, no value parsing occurs.
#[must_use]
pub fn parse_arg_value(args: &[DiagnosticArg], name: &str) -> Option<String> {
    args.iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.clone())
}

/// Maximum source-line prefix retained by `get_line_at_offset`, in Unicode scalars.
///
/// Longer lines add an ellipsis after this prefix, bounding captured snippet
/// size even for newline-free input. The marker is not included in this count;
/// this limits output length, not the work required to locate a line.
pub const MAX_SOURCE_LINE_CHARS: usize = 400;

// Keep truncation visible without spending the retained source-character budget.
const SOURCE_LINE_ELLIPSIS: &str = "…";

/// Copy the source line selected by a byte offset, safely handling any `usize` offset.
///
/// Clamps past EOF and snaps an interior UTF-8 offset down to a scalar boundary.
/// An offset on LF selects the preceding line; just after LF selects the next.
/// The returned text omits LF but retains CR in CRLF input. Empty input, or EOF
/// immediately after a final LF, yields an empty string.
///
/// Lines longer than 400 Unicode scalars retain the first 400 plus `…`, even
/// when the requested offset lies beyond that prefix. This is a copy, not a
/// borrow, and is neither column-aligned nor sanitized for terminal display.
/// Invalid offsets do not panic; locating the line can still scan the buffer.
#[must_use]
pub fn get_line_at_offset(source: &str, offset: usize) -> String {
    // Clamp and snap before slicing: diagnostic offsets may be beyond EOF or
    // inside a multibyte scalar, even though the supplied buffer is valid UTF-8.
    let offset = nearest_char_boundary(source, offset);
    let start = source[..offset].rfind('\n').map_or(0, |i| i + 1);
    let end = source[offset..]
        .find('\n')
        .map_or(source.len(), |i| offset + i);
    let line = &source[start..end];
    // Count scalars, not bytes, so clipping never splits a UTF-8 encoding.
    match line.char_indices().nth(MAX_SOURCE_LINE_CHARS) {
        Some((cut, _)) => format!("{}{SOURCE_LINE_ELLIPSIS}", &line[..cut]),
        None => line.to_owned(),
    }
}

/// Map any byte offset to a one-based LF-delimited physical line number.
///
/// Clamps to EOF and snaps down to a UTF-8 boundary before counting preceding
/// LF bytes. An offset on LF belongs to the line it terminates; CR alone does
/// not advance the count. Empty input returns 1. EOF after a final LF maps to
/// the last physical line, rather than inventing another trailing empty line;
/// that last line can itself be blank. Other EOF offsets map to the final line.
///
/// Counts above `u32::MAX` saturate. Unlike `get_line_at_offset`, a trailing LF
/// does not produce a separate empty line here. No source is modified or read
/// from disk; the scan cost is proportional to the clamped offset.
#[must_use]
pub fn offset_to_line(source: &str, offset: usize) -> u32 {
    let offset = nearest_char_boundary(source, offset);
    let newlines = source[..offset].bytes().filter(|&b| b == b'\n').count();
    // The line index only exceeds the physical line count when the offset sits
    // past the final `\n`, which is the end of the source: step back one line
    // there instead of counting every line of the file.
    let past_last_line = offset == source.len() && source.ends_with('\n');
    let line = if past_last_line {
        newlines
    } else {
        newlines.saturating_add(1)
    };
    u32::try_from(line).unwrap_or(u32::MAX)
}

/// Clamp an offset to the source length, then round down to a UTF-8 scalar boundary.
///
/// Returns a byte offset safe for slicing this buffer, including its length at
/// EOF. Empty input returns zero; an already valid in-bounds boundary is
/// unchanged. Does not find grapheme boundaries or compute display columns.
/// Any `usize` offset is accepted without panicking.
#[must_use]
pub fn nearest_char_boundary(source: &str, offset: usize) -> usize {
    let mut offset = offset.min(source.len());
    while !source.is_char_boundary(offset) {
        offset -= 1;
    }
    offset
}
