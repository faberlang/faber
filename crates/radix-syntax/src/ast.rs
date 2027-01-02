//! Source-shaped, untyped AST exchanged between parsing and semantic analysis.
//!
//! `radix-parser` constructs [`Program`] from tokens; this module owns declarations,
//! statements, expressions, written types, patterns, and annotation payloads. Tokenization
//! and recovery diagnostics belong to the lexer/parser. Name resolution, checked types,
//! legality, and AST-to-HIR normalization belong to `radix-semantic`, beginning with
//! collection and resolution and continuing in `radix-semantic/src/lower/mod.rs`.
//!
//! Keep the tree with its source and lexer `Interner`: every `Symbol` refers to that
//! interner and spans describe source byte offsets, not character counts or target code.
//! Statements and expressions have parser-local [`NodeId`]s for companion facts; other
//! nodes use spans rather than independent IDs. HIR allocates its own identities, so AST
//! IDs must not be treated as `DefId`s or `HirId`s. Declaration/member order, authored
//! forms, annotations, and boundary trivia remain available for diagnostics and later
//! presentation records; the AST is not a lossless token stream.
//!
//! Parser construction enforces grammar-specific shapes, but the public fields permit
//! callers to build unchecked trees. Traversability is not proof of resolved names,
//! inferred types, legal placement, exhaustiveness, or backend support. An omitted type
//! annotation is different from a written inference hole, and each optional field below
//! describes absence locally rather than promising a later analysis will fill it.
//!
//! These data definitions and queries perform no I/O, execution, diagnostic emission,
//! or semantic validation. Parsing may return a recovered tree alongside diagnostics;
//! consumers must retain those diagnostics and follow the driver's analysis gates before
//! emission. `visit.rs` provides bounded traversal, `annotation_promotion.rs` projects
//! selected annotation fields, and `span.rs` provides common span access.

use radix_lexer::{Span, Symbol, Token};
use serde::{Deserialize, Serialize};

use super::Trivia;

// =============================================================================
// CORE TYPES
// =============================================================================

/// Compile-time disciplines attached to an authored `do` block.
///
/// Flags compose independently; the default imposes no additional discipline.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DoDiscipline {
    /// Require pure operations.
    pub pure: bool,
    /// Disallow mutation under the readonly discipline.
    pub readonly: bool,
    /// Require allocation-free operations.
    pub r#static: bool,
}

/// Parser-assigned identifier for statement and expression nodes.
///
/// `NodeId` keys syntax-scoped companion facts, such as the resolver's
/// same-named builtin-shadowing records in `radix-semantic/src/scope.rs`. It is
/// not globally meaningful outside one parse and is distinct from HIR/type
/// identities allocated by semantic analysis. Do not serialize it as a stable
/// language artifact.
///
/// The parser starts allocation at zero, so zero is a valid node, not an absent
/// sentinel. Separate parses can reuse numbers; side tables must stay paired
/// with the tree that produced their keys. Cloning/rebuilding a tree does not
/// automatically remap IDs or any facts indexed by them.
pub type NodeId = u32;

/// Parsed contents of one Faber source unit.
///
/// File-level metadata lives in optional `+++` frontmatter peeled by the driver
/// before lexing. Package mode may assemble many `Program`s, but each value
/// remains the parse result for one file-like source body.
#[derive(Debug, Serialize)]
pub struct Program {
    /// Glyph spans of authored shaped conversions committed by the parser.
    pub shaped_operator_spans: Vec<Span>,
    /// Top-level statements in source order; empty for an empty or trivia-only source body.
    pub statements: Vec<Stmt>,

    /// Comments and newlines collected immediately before EOF.
    ///
    /// WHY: A `#` comment run after the last declaration (or in a comment-only
    /// file) has no following statement to attach to; it is retained on the
    /// program end boundary so the post-parse completeness check can claim it.
    pub end_trivia: Vec<Trivia>,
    /// Source byte span covering this construct.
    pub span: Span,

    /// The file's optional `regio` (en `module`) declaration; `None` if not written.
    ///
    /// At most one, and only as the first declaration of the body (after the
    /// peeled `+++` frontmatter, before any import). It names the file for
    /// default import binding and anchors the module doc comment.
    pub region: Option<RegionDecl>,
}

/// `regio NAME` — a file naming itself.
///
/// The declared name is the default binding for a path-inferred import of
/// this file; the comment block directly above it is the module documentation.
#[derive(Debug, Serialize)]
pub struct RegionDecl {
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Attached module-level annotations (e.g., `@ faber allow(...)`, `@ faber deprecated`).
    pub annotations: Vec<Annotation>,
    /// Source byte span covering this construct.
    pub span: Span,

    /// Comments and newlines before the declaration, in source order.
    pub leading_trivia: Vec<Trivia>,
}

// =============================================================================
// Statements
// =============================================================================

/// One statement with parser identity, annotations, and its leading presentation trivia.
#[derive(Debug, Serialize)]
pub struct Stmt {
    /// Parser-local handle for statement-scoped facts; see [`NodeId`].
    pub id: NodeId,
    /// Parsed shape; it does not certify semantic validity.
    pub kind: StmtKind,
    /// Source byte span covering this construct.
    pub span: Span,
    /// Attached source annotations in order; empty when none were written.
    pub annotations: Vec<Annotation>,
    /// Comments and newlines before this construct, in source order; empty when none attach.
    pub leading_trivia: Vec<Trivia>,
    /// Comments after this statement/declaration on its terminating source line.
    ///
    /// The parser fills this only for inline comments at a complete statement
    /// or declaration boundary; comments elsewhere remain placement errors.
    pub trailing_comment: Option<super::CommentLine>,
}

/// Top-level and block-level statement forms recognized by the parser.
///
/// Variants name grammar categories, not semantic classes. For example,
/// `Import`, `Ad`, and `Incipit` still require package or lowering policy
/// before they become module dependencies, endpoints, or entrypoints.
#[derive(Debug, Serialize)]
pub enum StmtKind {
    /// `fixum` / `varia` binding.
    Var(VarDecl),
    /// `magnitudo H ← expr` / en `size H ← expr`; syntax only.
    SizeDecl(SizeDecl),
    /// Function declaration.
    Func(FuncDecl),
    /// `genus` declaration.
    Class(ClassDecl),
    /// `implendum` declaration.
    Interface(InterfaceDecl),
    /// `typus` alias.
    TypeAlias(TypeAliasDecl),
    /// Relational schema declaration.
    Schema(SchemaDecl),
    /// `spatium` computational space declaration.
    Space(SpaceDecl),
    /// `ordo` enumeration.
    Enum(EnumDecl),
    /// `discretio` tagged union.
    Union(UnionDecl),
    /// Import request; resolution is outside syntax.
    Import(ImportDecl),
    /// `probandum` test suite.
    Describe(DescribeDecl),
    /// `proba` test case.
    Test(TestCase),
    /// `ex <expr> fixum|varia <fields>`
    Extract(ExtractStmt),
    /// Standalone braced statement sequence.
    Block(BlockStmt),
    /// Expression in statement position.
    Expr(ExprStmt),
    /// Postfix `↑` / `↓`.
    IncDec(IncDecStmt),
    /// `si` conditional.
    If(IfStmt),
    /// `itera` loop.
    For(ForStmt),
    /// Contextual `siste` transfer from a carried-reduction body.
    Stop,
    /// `elige` switch.
    Switch(SwitchStmt),
    /// `discerne` pattern match.
    Match(MatchStmt),
    /// `custodi` guard.
    Guard(GuardStmt),
    /// `fac` scoped block.
    Do(DoStmt),
    /// `redde` return.
    Return(ReturnStmt),
    /// `redde filum` / `return thread`: end the current lane iteration.
    ReturnThread(ReturnThreadStmt),
    /// `rumpe` break.
    Break(BreakStmt),
    /// `perge` continue.
    Continue(ContinueStmt),
    /// `iace` throw.
    Throw(ThrowStmt),
    /// `mori` panic.
    Panic(PanicStmt),
    /// `tacet` explicit noop.
    Pass(PassStmt),
    /// `adfirma` assert.
    Assert(AssertStmt),
    /// `requirit` recoverable guard (en surface `require`).
    Require(RequireStmt),
    /// `reice` recoverable reject guard (en surface `reject`).
    Reject(RejectStmt),
    /// `nota` / `vide` / `mone` / `scribe` diagnostics.
    Output(OutputStmt),
    /// `incipit` / `incipiet` entry point.
    Entry(EntryStmt),
    /// `reddet future` await-return (`fiet` only).
    ReturnAwait(ReturnAwaitStmt),
    /// `exspecta future` await-discard.
    AwaitDiscard(AwaitDiscardStmt),
    /// `cede exspecta future` await-yield: await a promise and yield its resolved
    /// value (in an async generator only).
    YieldAwait(YieldAwaitStmt),
}

// =============================================================================
// Declarations
// =============================================================================

/// A named or destructured binding, preserving type, initializer, and authored binding policy.
#[derive(Debug, Serialize)]
pub struct VarDecl {
    /// Binding policy from `fixum` or `varia`.
    pub mutability: AstMutability,

    /// Authored await-binding surface, absent for an immediate initializer.
    pub await_form: Option<AwaitBindingForm>,

    /// Written type annotation, if present; inference is resolved later.
    pub ty: Option<TypeExpr>,
    /// Declared name or destructuring pattern.
    pub binding: BindingPattern,
    /// Initializer expression, or `None` for a declaration without an initializer.
    pub init: Option<Box<Expr>>,

    /// Compile-time constant (`const T x = e` / la `fixum`): an immutable binding
    /// using `=` rather than `←`. At module level it declares a module constant.
    /// Parser construction never combines this with an await form.
    pub compile_time: bool,
}

/// `let size NAME ← expr` runtime lift or `const size NAME = natural` static size.
#[derive(Debug, Serialize)]
pub struct SizeDecl {
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Natural-literal initializer or runtime lift source; validity is checked after parsing.
    pub init: Box<Expr>,
    /// `=` binds a static natural; `←` lifts a runtime snapshot.
    pub is_static: bool,
}

impl VarDecl {
    /// Whether this declaration awaits its initializer before binding.
    #[must_use]
    pub fn is_await(&self) -> bool {
        self.await_form.is_some()
    }
}

/// Source spelling used to request await-binding behavior.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum AwaitBindingForm {
    /// Ordinary assignment arrow followed by `await` / `exspecta`.
    Arrow,
    /// Ordinary declaration keyword with the `↢` initializer operator.
    Assignment,
}

/// Binding target syntax used by declarations and destructuring forms.
///
/// Patterns only describe where names are introduced. They do not encode
/// resolved field types, tuple/array lengths, or whether a source expression can
/// actually be destructured; those are semantic checks.
#[derive(Debug, Serialize)]
pub enum BindingPattern {
    /// Introduce one name.
    Ident(Ident),
    /// Discard a binding slot, retaining the underscore span.
    Wildcard(Span),
    /// Discard a positional name slot written as `?`.
    NameHole(Span),
    /// Positional destructuring; `elements` preserves slot order and `is_rest` is optional.
    Array {
        /// Positional patterns in source order; empty for no explicit slots.
        elements: Vec<BindingPattern>,
        /// Optional name capturing remaining elements; `None` when omitted.
        is_rest: Option<Ident>,
        /// Source span of the full destructuring pattern.
        span: Span,
    },
    /// Named-field destructuring; aliases and optional rest name are retained.
    Object {
        /// Selected source fields and aliases in source order.
        fields: Vec<ExtractField>,
        /// Optional name capturing unselected fields; `None` when omitted.
        is_rest: Option<Ident>,
        /// Source span of the full destructuring pattern.
        span: Span,
    },
}

/// Binding reassignment policy selected by the parser; not an access/borrowing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum AstMutability {
    /// Immutable binding (`fixum`/`sit` according to declaration context).
    Immutable, // fixum
    /// Reassignable binding (`varia`).
    Mutable, // varia
}

/// Callable posture in the morphology-driven async/stream surface.
///
/// The four cells are the canonical compiler identity for whether a callable
/// completes synchronously or asynchronously and whether it produces one finite
/// result or a stream of results. The source surface spells them in an optional
/// grammar slot after the parameter list: bare (`SyncFinite`), `fiet`
/// (`AsyncFinite`), `fiunt` (`SyncStream`), `flumen` (`AsyncStream`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum CallablePosture {
    /// Synchronous finite callable (bare signature).
    #[default]
    SyncFinite,
    /// Asynchronous finite callable (`fiet`).
    AsyncFinite,
    /// Synchronous stream callable (`fiunt`).
    SyncStream,
    /// Asynchronous stream callable (`flumen`).
    AsyncStream,
}

impl CallablePosture {
    /// Whether completion is asynchronous, for finite and stream postures alike.
    #[must_use]
    pub const fn is_async(self) -> bool {
        matches!(self, Self::AsyncFinite | Self::AsyncStream)
    }

    /// Whether the callable produces a stream, independently of its async posture.
    #[must_use]
    pub const fn is_stream(self) -> bool {
        matches!(self, Self::SyncStream | Self::AsyncStream)
    }
}

/// Source function declaration before name resolution, signature checking, or body lowering.
///
/// Generic and value parameters retain declaration order. Annotation and trivia
/// fields preserve declaration metadata; no type or placement validity is implied.
#[derive(Debug, Serialize)]
pub struct FuncDecl {
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Generic parameters in declaration order; empty for a non-generic declaration.
    pub type_params: Vec<TypeParam>,
    /// Value parameters in declaration order; empty for a zero-parameter signature.
    pub params: Vec<Param>,

    /// Function-level modifiers that affect CLI/runtime/lowering policy.
    pub modifiers: Vec<FuncModifier>,

    /// Callable posture from `fiet`/`fiunt`/`flumen`; an unmarked signature uses
    /// [`CallablePosture::SyncFinite`].
    pub posture: CallablePosture,

    /// Return type annotation. Absence does not imply `vacuum` until checked.
    pub ret: Option<TypeExpr>,

    /// Declared error type for throwing functions, if present.
    pub err: Option<TypeExpr>,

    /// Parsed function body, or `None` for a permitted bodyless declaration
    /// such as an `@ nondum` function. Absence is not an analysis-failure sentinel.
    pub body: Option<BlockStmt>,
    /// Attached source annotations in order; empty when none were written.
    pub annotations: Vec<Annotation>,
    /// Comments and newlines before this construct, in source order; empty when none attach.
    pub leading_trivia: Vec<Trivia>,

    /// The authored declaration head was the kernel keyword form
    /// (`kernel name(..) [mode] ..`, operator ruling 2026-10-30) rather than
    /// an authored `@ nucleum` annotation line. Presentation data only: it
    /// records which surface the author wrote so re-emission can preserve it;
    /// kernel semantics stay on the nucleum annotation both heads carry.
    /// Always `false` for a `functio` head, and meaningless without a nucleum
    /// annotation (a declaration with neither is no kernel at all).
    pub kernel_head: bool,

    /// Authored contextual postfix `arena` function/method modifier.
    pub is_arena: bool,
}

/// Kind of a generic parameter in an angle-bracket list.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GenericParamKind {
    /// Type parameter (`T`, `U`, …).
    Type,
    /// Compile-time size/index parameter (`magnitudo N`).
    Size,
    /// Compile-time policy parameter (`via V`).
    Policy,
}

/// One generic parameter with its declared sort, optional default, and contract bounds.
#[derive(Debug, Serialize)]
pub struct TypeParam {
    /// Declared generic sort; constrains which default and application arguments are valid.
    pub kind: GenericParamKind,
    /// Domain or point-type witness marker, valid on space declarations.
    pub space_kind: Option<SpaceParamKind>,
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Numeric-family marker (`fractus`, `signatus`, `insignatus`, `bits` / locale spelling), when
    /// authored. The marker constrains this otherwise ordinary type parameter to the
    /// fixed-width witnesses of its family.
    pub numeric_marker: Option<NumericParamMarker>,
    /// Declared `=` default, or `None` when omitted. Parser construction matches
    /// its variant to the declared generic sort, so consumers need not infer
    /// whether the default is a type or an index from the payload's shape.
    pub default: Option<GenericParamDefault>,
    /// Contract bounds written `T implet C<T> ∩ D<T>`.
    /// Empty when the parameter is unbounded.
    pub bounds: Vec<ContractRefExpr>,
    /// Scoped policy domain written `via P ∈ MyEnum` or `via P ∈ [a, b]`.
    /// `None` leaves the parameter's policy words unrestricted.
    pub domain: Option<TypeParamDomain>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// The two distinct family witness kinds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpaceParamKind {
    /// A finite domain witness (`space T`).
    Space,
    /// A point-type witness (`point P`).
    Point,
}

/// Numeric family a marked generic type parameter admits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum NumericParamKind {
    /// `fractus F` (en `float F`): binary float widths.
    Float,
    /// `signatus I` (en `signed I`): fixed-width signed integers.
    Signed,
    /// `insignatus U` (en `unsigned U`): fixed-width unsigned integers.
    Unsigned,
    /// `bits B`: raw-bits widths `b8`, `b16`, `b32`, `b64`.
    Bits,
    /// `verbum W` (en `word W`): 32-bit word-aligned `w1`..`w32` / `verba<magnitudo N>` widths.
    Word,
    /// `pagina P` (en `page P`): 4 KiB page-aligned `p1`..`p32` / `paginae<magnitudo N>` buffers.
    Page,
    /// `decimalis D` (en `decimal D`): fixed-point decimal widths (`d64`, `decimal[S]`, `decimal[W, S]`).
    Decimal,
}

/// Authored numeric-family marker before a generic type parameter name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct NumericParamMarker {
    /// Family the marker admits.
    pub kind: NumericParamKind,
    /// Source span of the marker word.
    pub span: Span,
}

/// One contract named by an `implet` clause, with its written type arguments.
///
/// Shared by genus headers (`genus Persona implet Orderable<Persona>`)
/// and type-parameter bounds (`T implet Orderable<T>`). A generic
/// contract is always written in full; there is no bare-name shorthand.
#[derive(Debug, Serialize)]
pub struct ContractRefExpr {
    /// Unresolved contract name.
    pub name: Ident,
    /// Written type arguments in order; empty for a non-generic reference.
    pub args: Vec<TypeExpr>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// Written scoped policy domain of one `via` parameter.
#[derive(Debug, Serialize)]
pub enum TypeParamDomain {
    /// `via P ∈ MyEnum`: a named enum whose variants are the domain's members.
    Named(Ident),
    /// `via P ∈ [a, b]`: an anonymous member list in declaration order.
    Members(Vec<Ident>),
}

/// Source-shaped default on one generic parameter.
#[derive(Debug, Serialize)]
pub enum GenericParamDefault {
    /// Type default (`T = type_annotation`), legal on `Type` parameters.
    Type(Box<TypeExpr>),
    /// Natural-literal default (`magnitudo D = 64`), legal on `Size`
    /// parameters; `value` is the magnitude and `span` locates the default.
    /// Runtime expressions and dependent defaults are not part of
    /// the grammar.
    Size { value: u64, span: Span },
    /// Bare policy-member default (`via P = summa`), legal on `Policy`
    /// parameters; the member is unresolved and checked against the
    /// parameter's domain, if any, by semantic analysis.
    Policy(Ident, Span),
}

/// One value-parameter slot, including its declared type and call-facing alias/default.
#[derive(Debug, Serialize)]
pub struct Param {
    /// `sponte` marks a voluntary parameter slot; it is syntax, not nullability.
    pub sponte: bool,

    /// Ownership/borrowing mode from `de`, `in`, or `ex`.
    pub mode: AstParamMode,

    /// `ceteri` rest parameter marker.
    pub is_rest: bool,

    /// Written parameter type, not a resolved type ID.
    pub ty: TypeExpr,
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,

    /// Optional external alias introduced by `ut`.
    pub alias: Option<Ident>,
    /// Default actual expression, or `None` when no default was declared.
    pub default: Option<Box<Expr>>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// Parameter-passing marker, separate from the parameter type's own access mode.
///
/// An unmarked parameter uses `Owned`; this syntax choice is not proof that
/// a particular argument may be moved or borrowed. Semantic access checks
/// establish that contract after resolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub enum AstParamMode {
    /// Default value-passing mode when no ownership marker is written.
    #[default]
    Owned,

    /// `de`: shared borrow-like parameter mode.
    Ref,

    /// `in`: mutable borrow-like parameter mode.
    Mut,

    /// `ex`: explicit move mode.
    From,

    /// `axis`: the parameter is a number that names an axis. A marker word
    /// before the type (`axis int a`), echoed at the call; not a type.
    Axis,
}

/// Function modifiers parsed from declaration syntax.
///
/// These values are still syntax-level metadata. Package command generation,
/// CLI binding, runtime integration, and codegen decide which combinations are
/// meaningful for a target.
#[derive(Debug, Serialize)]
pub enum FuncModifier {
    /// `argumenta NAME` argument binding modifier.
    Arguments(Ident),
    /// `errata NAME` error binding modifier.
    Errors(Ident),
    /// `exitus` exit-status name or numeric payload.
    Exit(ExitValue),
    /// `iacit` throwing marker; carries no explicit error type.
    Throws,
    /// Authored `immutata` callable modifier, interpreted after parsing.
    Unchanged,
    /// `optiones NAME` option-binding modifier.
    Options(Ident),
    /// `purus` effect-free callable modifier (`en: pure`).
    Pure,
    /// `generis` allocation-free callable modifier (`en: static`).
    Static,
}

/// Authored exit-status modifier payload; resolving a name or checking a status is deferred.
#[derive(Debug, Serialize)]
pub enum ExitValue {
    /// Unresolved named exit status.
    Name(Ident),
    /// Written signed numeric exit status; policy/range checking is deferred.
    Number(i64),
}

/// A `genus` declaration with generic parameters, contract claims, and ordered fields/methods.
#[derive(Debug, Serialize)]
pub struct ClassDecl {
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Generic parameters in declaration order; empty for a non-generic declaration.
    pub type_params: Vec<TypeParam>,
    /// Contract claims in source order; empty when no `implet` clause was written.
    pub implements: Vec<ContractRefExpr>,
    /// Fields and methods in source order; empty for an empty body.
    pub members: Vec<ClassMember>,

    /// Comments and newlines collected immediately before the consuming `}`.
    ///
    /// WHY: A `#` comment run directly before a genus body close has no
    /// following member to attach to; it is retained on the block-end boundary
    /// (mirroring [`BlockStmt::end_trivia`]) so the post-parse completeness
    /// check can claim it. Syntax does not manufacture a member for this
    /// boundary.
    pub end_trivia: Vec<Trivia>,
    /// Inline comment immediately following the genus body's opening `{`, if any.
    pub opener_comment: Option<super::CommentLine>,
}

/// Member wrapper preserving presentation and annotations independently of its payload.
#[derive(Debug, Serialize)]
pub struct ClassMember {
    /// Comments and newlines before this construct, in source order; empty when none attach.
    pub leading_trivia: Vec<Trivia>,
    /// Attached source annotations in order; empty when none were written.
    pub annotations: Vec<Annotation>,
    /// Parsed shape; it does not certify semantic validity.
    pub kind: ClassMemberKind,
    /// Source byte span covering this construct.
    pub span: Span,
    /// Inline comment following this member's complete declaration, if any.
    pub trailing_comment: Option<super::CommentLine>,
}

// WHY: `FuncDecl` carries `leading_trivia`; boxing would ripple through every match arm.
/// Field or method syntax owned by a `genus` declaration.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Serialize)]
pub enum ClassMemberKind {
    /// Field or type-level constant declaration.
    Field(FieldDecl),
    /// Associated const size supply (`fixum magnitudo N = init`) for a
    /// declared contract size; the value is a compile-time fact of type Int.
    ConstSize {
        name: Ident,
        init: Option<Box<Expr>>,
    },
    /// Function declaration as a method of the enclosing type.
    Method(FuncDecl),
}

/// Leading modifier of a `genus` field.
///
/// A field declares exactly one: `sit` (en `let`; per instance, set only at
/// construction), `varia` (per
/// instance, reassignable) or `fixum` (en `const`; a type-level compile-time
/// constant, read-only, `=` initializer required). The retired `generis` (en
/// `static`) word is `PARSE010 static_member_retired`. `None` is an unmarked
/// field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FieldModifier {
    /// `sit` instance field assigned during construction; the variant name is historical.
    Let,
    /// Reassignable per-instance field.
    Mut,
    /// Read-only type-level compile-time constant, written with `=`.
    Const,
}

/// Visibility of a `genus` member.
///
/// Members are public by default. `@ privata` limits a member to the declaring
/// module (including its co-located `+++ faber test` section); `@ interna`
/// limits it to the declaring package. Construction literals and `from` updates
/// require every instance field of the genus to be visible at the site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum MemberVisibility {
    /// Public member; default when no visibility annotation is written.
    #[default]
    Public,
    /// Accessible within the declaring package.
    Internal,
    /// Accessible within the declaring module and its co-located test section.
    Private,
}

/// A declared field or type-level constant before initializer/type/access validation.
#[derive(Debug, Serialize)]
pub struct FieldDecl {
    /// Written field policy, or `None` for an unmarked field.
    pub modifier: Option<FieldModifier>,
    /// Whether the voluntary-field marker was written.
    pub sponte: bool, // sponte — voluntary field
    /// Written field type.
    pub ty: TypeExpr,
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Authored field default/constant initializer, or `None` when omitted.
    pub init: Option<Box<Expr>>,
}

impl FieldDecl {
    /// Whether the field belongs to the type (a `const` member) rather than instances.
    #[must_use]
    pub fn is_static(&self) -> bool {
        self.modifier == Some(FieldModifier::Const)
    }
}

/// An `implendum` contract declaration with generic parameters and ordered method signatures.
#[derive(Debug, Serialize)]
pub struct InterfaceDecl {
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Generic parameters in declaration order; empty for a non-generic declaration.
    pub type_params: Vec<TypeParam>,
    /// Contract method signatures in source order; no method bodies are stored here.
    pub methods: Vec<InterfaceMethod>,
    /// Associated size declarations in source order.
    pub sizes: Vec<InterfaceSize>,
}

/// A bodyless associated size declaration in an interface.
#[derive(Debug, Serialize)]
pub struct InterfaceSize {
    /// Comments and newlines preceding the declaration.
    pub leading_trivia: Vec<Trivia>,
    /// Annotations attached to the declaration.
    pub annotations: Vec<Annotation>,
    /// Declared size name.
    pub name: Ident,
    /// Source byte span covering the declaration.
    pub span: Span,
}

/// A bodyless contract method signature and its authored modifiers and annotations.
#[derive(Debug, Serialize)]
pub struct InterfaceMethod {
    /// Comments and newlines before this construct, in source order; empty when none attach.
    pub leading_trivia: Vec<Trivia>,
    /// Attached source annotations in order; empty when none were written.
    pub annotations: Vec<Annotation>,
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Value parameters in declaration order; empty for a zero-parameter signature.
    pub params: Vec<Param>,
    /// Authored modifiers in source order; empty when none were written.
    pub modifiers: Vec<FuncModifier>,
    /// Callable posture from `fiet`/`fiunt`/`flumen`; an unmarked signature uses
    /// [`CallablePosture::SyncFinite`].
    pub posture: CallablePosture,
    /// Written success-result type, or `None` when omitted; inference/defaulting is semantic
    /// policy.
    pub ret: Option<TypeExpr>,
    /// Written alternate-exit type, or `None` when no error type was declared.
    pub err: Option<TypeExpr>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// A named, optionally generic alias to written type syntax; no alias expansion occurs here.
#[derive(Debug, Serialize)]
pub struct TypeAliasDecl {
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Generic parameters in declaration order; empty for a non-generic declaration.
    pub type_params: Vec<TypeParam>,
    /// Alias right-hand side; resolution and expansion are not performed here.
    pub ty: TypeExpr,
    /// Attached source annotations in order; empty when none were written.
    pub annotations: Vec<Annotation>,
}

/// Relational-view schema declaration: `schema Name { columna<T> name [: source] … }`.
///
/// A schema is a partial application-owned relational heading
/// (docs/design/relational-views.md §2): it names only the columns the
/// application needs, and extra source columns stay invisible. Per-column
/// metadata — public name, source alias, Faber type, nullability via
/// `T ∪ nihil` in the type position, and canonical order — is carried
/// source-shaped here and resolved semantically in later phases. The schema
/// name is a type-namespace identity and is never a runtime value.
#[derive(Debug, Serialize)]
pub struct SchemaDecl {
    /// Schema name (type-namespace identity; never a runtime value).
    pub name: Ident,

    /// Ordered column declarations (canonical column order).
    pub columns: Vec<SchemaColumn>,

    /// Comments and newlines collected immediately before the consuming `}`.
    ///
    /// WHY: A `#` comment run directly before a schema body close has no
    /// following column to attach to; it is retained on the block-end boundary
    /// (mirroring [`ClassDecl::end_trivia`]) so the post-parse completeness
    /// check can claim it.
    pub end_trivia: Vec<Trivia>,
}

/// One `columna<T> publicName [: sourceName]` declaration inside a schema.
///
/// `T` is written type syntax; `T ∪ nihil` spells nullable columns through the
/// type position. The optional `publicName : sourceName` alias row is the
/// source-column mapping (public → source); a missing alias is the identity
/// mapping.
#[derive(Debug, Serialize)]
pub struct SchemaColumn {
    /// Comments and newlines before this construct, in source order; empty when none attach.
    pub leading_trivia: Vec<Trivia>,

    /// Written Faber type contract (`T` or `T ∪ nihil`).
    pub ty: TypeExpr,

    /// Schema-facing public name; result rows are keyed by it.
    pub name: Ident,

    /// Optional source-column identity via `name : source`; identity mapping
    /// when absent.
    pub source_alias: Option<Ident>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// A named computational space declaration (`spatium Name<magnitudo Side> { ... }`
/// or `spatium Name = space_expr`).
///
/// Defined declarations populate `axes`, `constraints`, `methods`, `end_trivia`, and
/// `opener_comment` with `derived: None`. Derived declarations populate `derived: Some(...)`
/// with empty member lists.
#[derive(Debug, Serialize)]
pub struct SpaceDecl {
    /// Declared space name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Generic parameters in declaration order; empty when omitted.
    pub type_params: Vec<TypeParam>,
    /// Immutable value binders in declaration order.
    pub value_params: Vec<Param>,
    /// Derived space domain algebra expression (`spatium Name = ...`), when present.
    pub derived: Option<SpaceExpr>,
    /// Ordered typed coordinate axes in declaration order.
    pub axes: Vec<SpaceAxis>,
    /// Stacked positive (`cum`/`with`) and negative (`sine`/`without`) constraints in order.
    pub constraints: Vec<SpaceConstraint>,
    /// Zero-argument expression methods in declaration order.
    pub methods: Vec<SpaceMethod>,
    /// Comments and newlines collected immediately before the closing `}`.
    pub end_trivia: Vec<Trivia>,
    /// Inline comment after the opening `{`, if any.
    pub opener_comment: Option<super::CommentLine>,
}

/// Binary set-algebra operator on computational spaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpaceBinOp {
    /// Cartesian product `×` (tightest binary space operator).
    Product,
    /// Set intersection `∩`.
    Intersection,
    /// Set union `∪`.
    Union,
    /// Set difference `∖` (`U+2216`), same precedence as `∪`, left-associative.
    Difference,
}

/// Dependent binder operator on computational spaces (`∑` or `∏`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpaceBinderOp {
    /// Dependent sum `∑ t ∈ Domain { Body }`.
    Sum,
    /// Dependent product / section space `∏ t ∈ Domain { Body }`.
    Product,
}

/// Shared body of an inline space refinement (`{ with ... without ... }`) so
/// [`SpaceExpr`] and [`TypeExpr`] remain `Clone` without cloning `Expr` trees.
#[derive(Debug, Serialize)]
pub struct SpaceRefinementBody {
    /// One or more stacked `cum`/`with` or `sine`/`without` constraints in order.
    pub constraints: Vec<SpaceConstraint>,
    /// Inline comment after the opening `{`, if any.
    pub opener_comment: Option<super::CommentLine>,
    /// Comments and newlines collected immediately before the closing `}`.
    pub end_trivia: Vec<Trivia>,
    /// Source byte span covering `{ ... }`.
    pub span: Span,
}

/// Inline constraint refinement block (`{ with ... without ... }`) on a [`SpaceExpr`].
#[derive(Debug, Clone)]
pub struct SpaceRefinement(pub std::sync::Arc<SpaceRefinementBody>);

/// Shared value arguments, retaining expression trees and source spans.
#[derive(Debug, Clone)]
pub struct SpaceArguments(pub std::sync::Arc<Vec<Expr>>);

impl serde::Serialize for SpaceArguments {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

impl SpaceRefinement {
    /// Construct a new shared space refinement body.
    #[must_use]
    pub fn new(
        constraints: Vec<SpaceConstraint>,
        opener_comment: Option<super::CommentLine>,
        end_trivia: Vec<Trivia>,
        span: Span,
    ) -> Self {
        Self(std::sync::Arc::new(SpaceRefinementBody {
            constraints,
            opener_comment,
            end_trivia,
            span,
        }))
    }
}

impl std::ops::Deref for SpaceRefinement {
    type Target = SpaceRefinementBody;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl serde::Serialize for SpaceRefinement {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.0.serialize(serializer)
    }
}

/// An expression in the computational space domain algebra (`space_expr`).
#[derive(Debug, Clone, Serialize)]
pub struct SpaceExpr {
    /// Syntax node kind.
    pub kind: SpaceExprKind,
    /// Source byte span covering this space expression.
    pub span: Span,
}

/// Syntax forms of a computational space expression.
#[derive(Debug, Clone, Serialize)]
pub enum SpaceExprKind {
    /// Named or module-qualified space reference (`Patch`, `pkg.Patch`).
    Named(Vec<Ident>),
    /// Parenthesized grouping (`(A ∪ B)`).
    Paren(Box<SpaceExpr>),
    /// Postfix generic specialization (`Patch<size 8>`, `Patch<16, 3>`).
    Specialize {
        /// Base space expression being specialized.
        base: Box<SpaceExpr>,
        /// Applied generic arguments in source order.
        args: Vec<GenericArgExpr>,
    },
    /// Postfix inline constraint refinement (`Patches { with edge ≼ 4 }`).
    Refine {
        /// Base space expression being refined.
        base: Box<SpaceExpr>,
        /// Non-empty inline refinement block.
        refinement: SpaceRefinement,
    },
    /// Binary set-algebra operation (`A × B`, `A ∩ B`, `A ∪ B`, `A ∖ B`).
    Binary {
        /// Left operand.
        left: Box<SpaceExpr>,
        /// Binary space operator.
        op: SpaceBinOp,
        /// Right operand.
        right: Box<SpaceExpr>,
    },
    /// Finite total functions from the domain to the codomain (`D → C`).
    Mapping {
        /// Input space.
        domain: Box<SpaceExpr>,
        /// Output space.
        codomain: Box<SpaceExpr>,
    },
    /// Directed binary relation domain with ordered endpoints.
    Relation {
        /// Left endpoint.
        left: Box<SpaceExpr>,
        /// Right endpoint.
        right: Box<SpaceExpr>,
    },
    /// Postfix value application (`Staff(team)`).
    Apply {
        /// Applied family.
        base: Box<SpaceExpr>,
        /// Authored runtime witness expressions.
        args: SpaceArguments,
    },
    /// Dependent sum or product binder (`∑ t ∈ Team { Roster(t) }`, `∏ t ∈ Team { Roster(t) }`).
    Binder {
        /// Whether this binder denotes a dependent sum (`∑`) or product (`∏`).
        op: SpaceBinderOp,
        /// Point binder identifier scoped to `body`.
        binder: Ident,
        /// Base domain space expression (evaluated outside `binder`'s scope).
        domain: Box<SpaceExpr>,
        /// Fiber domain space expression (with `binder` in scope).
        body: Box<SpaceExpr>,
    },
}

/// One ordered typed coordinate axis in a `spatium` declaration.
#[derive(Debug, Serialize)]
pub struct SpaceAxis {
    /// Comments and newlines before this axis, in source order; empty when none attach.
    pub leading_trivia: Vec<Trivia>,
    /// Inline comment after this axis on its terminating source line, if any.
    pub trailing_comment: Option<super::CommentLine>,
    /// Attached source annotations in order; empty when none were written.
    pub annotations: Vec<Annotation>,
    /// Written coordinate type (`magnitudo` / `size` or an ordinary type annotation).
    pub ty: TypeExpr,
    /// Declared axis coordinate name.
    pub name: Ident,
    /// Finite domain expression after `∈` (for example `[2, 4, 8]`).
    pub domain: Box<Expr>,
    /// Source byte span covering this axis declaration.
    pub span: Span,
}

/// Polarity of a space constraint predicate (`cum`/`with` vs `sine`/`without`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SpaceConstraintPolarity {
    /// Positive inclusion constraint (`cum` / en `with`).
    With,
    /// Negative exclusion constraint (`sine` / en `without`).
    Without,
}

/// One constraint predicate in a `spatium` declaration.
#[derive(Debug, Serialize)]
pub struct SpaceConstraint {
    /// Comments and newlines before this constraint, in source order; empty when none attach.
    pub leading_trivia: Vec<Trivia>,
    /// Inline comment after this constraint on its terminating source line, if any.
    pub trailing_comment: Option<super::CommentLine>,
    /// Attached source annotations in order; empty when none were written.
    pub annotations: Vec<Annotation>,
    /// Whether the constraint is positive (`cum`/`with`) or negative (`sine`/`without`).
    pub polarity: SpaceConstraintPolarity,
    /// Source span of the constraint introducer keyword (`cum`/`with` or `sine`/`without`).
    pub keyword_span: Span,
    /// Boolean predicate expression for this constraint.
    pub predicate: Box<Expr>,
    /// Source byte span covering this constraint (`keyword_span` through `predicate`).
    pub span: Span,
}

/// One zero-argument expression method in a `spatium` declaration.
#[derive(Debug, Serialize)]
pub struct SpaceMethod {
    /// Comments and newlines before this method, in source order; empty when none attach.
    pub leading_trivia: Vec<Trivia>,
    /// Inline comment after this method on its terminating source line, if any.
    pub trailing_comment: Option<super::CommentLine>,
    /// Attached source annotations in order; empty when none were written.
    pub annotations: Vec<Annotation>,
    /// Declared method name.
    pub name: Ident,
    /// Explicit result type (`magnitudo` / `size` or an ordinary type annotation).
    pub ret: TypeExpr,
    /// Expression body after `∴`.
    pub body: Box<Expr>,
    /// Source byte span covering this method declaration.
    pub span: Span,
}

/// An `ordo` enumeration preserving member order and optional explicit values.
#[derive(Debug, Serialize)]
pub struct EnumDecl {
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Enum members in source order; syntax stores no computed discriminants.
    pub members: Vec<EnumMember>,
}

/// One enum member with an optional authored value rather than an assigned ordinal.
#[derive(Debug, Serialize)]
pub struct EnumMember {
    /// Comments and newlines before this construct, in source order; empty when none attach.
    pub leading_trivia: Vec<Trivia>,
    /// Attached source annotations in order; empty when none were written.
    pub annotations: Vec<Annotation>,
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Explicit member value, or `None` when omitted; ordinal assignment is deferred.
    pub value: Option<EnumValue>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// Explicit scalar value permitted by enum-member syntax.
#[derive(Debug, Serialize)]
pub enum EnumValue {
    /// Explicit signed integer member value.
    Integer(i64),
    /// Explicit string member value in the associated interner.
    String(Symbol),
}

/// A `discretio` declaration with common fields and ordered tagged variants.
#[derive(Debug, Serialize)]
pub struct UnionDecl {
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Generic parameters in declaration order; empty for a non-generic declaration.
    pub type_params: Vec<TypeParam>,
    /// Declaration-region fields shared by every variant.
    pub shared_fields: Vec<UnionField>,
    /// Tagged alternatives in source order; semantic analysis checks names and payloads.
    pub variants: Vec<Variant>,
}

/// An annotated shared union field with its own presentation and diagnostic span.
#[derive(Debug, Serialize)]
pub struct UnionField {
    /// Comments and newlines before this construct, in source order; empty when none attach.
    pub leading_trivia: Vec<Trivia>,
    /// Attached source annotations in order; empty when none were written.
    pub annotations: Vec<Annotation>,
    /// Shared field declaration; annotations and outer span live on this wrapper.
    pub field: FieldDecl,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// One named tagged-union alternative and its ordered payload fields.
#[derive(Debug, Serialize)]
pub struct Variant {
    /// Comments and newlines before this construct, in source order; empty when none attach.
    pub leading_trivia: Vec<Trivia>,
    /// Attached source annotations in order; empty when none were written.
    pub annotations: Vec<Annotation>,
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Typed payload slots in source order; empty for a payload-free variant.
    pub fields: Vec<VariantField>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// One typed, named payload slot on a union alternative.
#[derive(Debug, Serialize)]
pub struct VariantField {
    /// Written payload-slot type.
    pub ty: TypeExpr,
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// The authored binding clause of an import, as written before normalization.
///
/// GRAMMAR: `importa_sugar` / `importa_record` tails. The clause records which
/// surface shape introduced the binding so later phases can warn on the
/// retired migration-window tails without re-deriving them from `ImportKind`
/// (a spelled name with and without the `sit` marker lowers identically).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ImportClause {
    /// No binding clause; the module binds under the path-derived default name.
    Omitted,
    /// Canonical `sit` marker: one module binding or a braced member pattern.
    Bind,
    /// Braced import record (`importa { ex = …, … }`), not a sugar tail.
    Record,
    /// Retired unmarked tail: `import from "x" name [as alias]`.
    Bare,
    /// Retired wildcard tail: `import from "x" * as alias`.
    Wildcard,
    /// Retired member selector: `import from "x" const A, B as C`.
    Const,
}

/// An import request and binding shape; module loading and path resolution happen elsewhere.
#[derive(Debug, Serialize)]
pub struct ImportDecl {
    /// Import specifier exactly as parsed from source.
    pub path: Symbol,

    /// Source visibility marker; package resolution interprets its reach.
    pub visibility: Visibility,
    /// Local binding form; no module/provider resolution has occurred.
    pub kind: ImportKind,

    /// Authored binding clause as written; canonical and retired tails are
    /// distinguished here, not in `kind`.
    pub clause: ImportClause,

    /// Target word of a target-native import (`import python "math" m`),
    /// exactly as spelled. `None` for an ordinary Faber import. When set,
    /// `path` is the target's own module specifier, copied verbatim.
    pub target: Option<Ident>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// Authored import re-export posture, distinct from type-member visibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Visibility {
    /// No re-export; the default when no import marker is written.
    /// The parser rejects an explicitly written `privata` import marker.
    Private,

    /// `publica` import visibility marker: re-export (`pub use`).
    Public,
}

/// Parser-level import binding form.
///
/// The path may later resolve to a local module or a built-in library interface;
/// that boundary is owned outside syntax so parsing does not special-case
/// providers such as `norma`.
#[derive(Debug, Serialize)]
pub enum ImportKind {
    /// One local binding, optionally aliased; `inferred` records path-derived spelling.
    Named {
        /// Imported/default binding name as parsed; consult `inferred` for its origin.
        name: Ident,
        /// Explicit local alias, or `None` to use the parsed name.
        alias: Option<Ident>,
        /// True when `name` was inferred from the import path instead of spelled
        /// in source. Semantic collection uses this to require explicit aliases
        /// for ambiguous default bindings.
        inferred: bool,
    },
    /// Namespace-style import under the required alias.
    Wildcard {
        /// Required local namespace binding for the wildcard import.
        alias: Ident,
    },
    /// Explicit nonempty list of imported value names and optional aliases.
    Selective {
        /// Ordered selective members. The list is never empty; an empty or
        /// wildcard-mixed list is rejected during parse.
        members: Vec<ImportValueBinding>,
    },
}

/// One member of a selective import list: an exported value name plus the
/// caller-owned local binding it is aliased to when one is spelled.
#[derive(Debug, Serialize)]
pub struct ImportValueBinding {
    /// Exported value name exactly as spelled in source.
    pub name: Ident,
    /// Caller-owned local binding; `None` for an unaliased member.
    pub alias: Option<Ident>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// A named test suite with modifiers and grouped setup, test, and nested-suite declarations.
#[derive(Debug, Serialize)]
pub struct DescribeDecl {
    /// Suite-name string symbol in the associated interner.
    pub name: Symbol,

    /// Test-suite modifiers that later test lowering interprets.
    pub modifiers: Vec<TestModifier>,
    /// Authored body; execution and body legality are handled after parsing.
    pub body: DescribeBody,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// Suite members partitioned by role, not a single interleaved statement sequence.
///
/// Each vector retains order within its role; relative order across roles is not
/// represented. Empty vectors mean that no members of that role were parsed.
#[derive(Debug, Serialize)]
pub struct DescribeBody {
    /// Setup and teardown hooks in their source order, partitioned from tests and suites.
    pub setup: Vec<TestHookBlock>,
    /// Direct test cases in source order; empty when this suite declares none.
    pub tests: Vec<TestCase>,
    /// Nested suites in source order; empty when none were written.
    pub nested: Vec<DescribeDecl>,
}

/// A suite setup/teardown hook with authored timing and all-tests markers.
#[derive(Debug, Serialize)]
pub struct TestHookBlock {
    /// Authored setup/teardown and sync/async hook category.
    pub kind: TestHookKind,
    /// Whether the all-tests marker was written; hook scheduling belongs to the test consumer.
    pub all: bool,
    /// Authored body; execution and body legality are handled after parsing.
    pub body: BlockStmt,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// Setup versus teardown and synchronous versus asynchronous hook spelling.
#[derive(Debug, Clone, Copy, Serialize)]
pub enum TestHookKind {
    /// Synchronous setup hook.
    Setup,
    /// Asynchronous setup hook.
    SetupAsync,
    /// Synchronous teardown hook.
    Teardown,
    /// Asynchronous teardown hook.
    TeardownAsync,
}

/// A test body with its literal name and authored execution-selection modifiers.
#[derive(Debug, Serialize)]
pub struct TestCase {
    /// Whether the case explicitly declares an async posture.
    pub is_async: bool,
    /// Authored modifiers in source order; empty when none were written.
    pub modifiers: Vec<TestModifier>,
    /// Test-name string symbol in the associated interner.
    pub name: Symbol,
    /// Authored body; execution and body legality are handled after parsing.
    pub body: BlockStmt,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// Parsed test modifier taxonomy.
///
/// The AST preserves these modifiers as declared; scheduling behavior, target
/// filtering, retries, and timing policy are owned by the test backend.
#[derive(Debug, Clone, Serialize)]
pub enum TestModifier {
    /// Expected-failure marker.
    ExpectedFailure,
    /// Retry/flakiness count as written; range and execution policy belong to the test consumer.
    Flaky(i64),
    /// Future-test marker with a reason string symbol.
    Future(Symbol),
    /// Measurement marker.
    Measure,
    /// Skip marker with a reason string symbol.
    Skip(Symbol),
    /// Repetition count as written; scheduling is deferred.
    Repeat(i64),
    /// Exclusive-selection marker.
    Only,
    /// Environment/target selection string; interpretation is deferred.
    OnlyIn(Symbol),
    /// Tag string symbol used for test selection.
    Tag(Symbol),
    /// Wall-clock timeout in seconds as written; `proba` rejects non-positive values
    /// when constructing its execution plan rather than enforcing the range here.
    Timeout(i64),
}

// =============================================================================
// Statements (control flow)
// =============================================================================

/// An ordered braced statement sequence with trivia owned by its closing boundary.
///
/// An empty block has no statements but may still own end trivia. There is no AST
/// tail-expression slot: lowering decides whether a trailing expression yields a value.
#[derive(Debug, Serialize)]
pub struct BlockStmt {
    /// Statements in source order; a trailing expression is still an expression statement.
    pub statements: Vec<Stmt>,

    /// Comments and newlines collected immediately before the consuming `}`.
    ///
    /// WHY: A `#` comment run directly before an executable block close has no
    /// following statement to attach to; it is retained on the block-end
    /// boundary so the post-parse completeness check can claim it. Syntax does
    /// not manufacture a `tacet` statement for this boundary.
    pub end_trivia: Vec<Trivia>,

    /// Inline comment immediately following the block's opening `{`, if any.
    pub opener_comment: Option<super::CommentLine>,

    /// Source byte span covering this construct.
    pub span: Span,
}

/// An expression in statement position; result use is decided by its enclosing lowering context.
#[derive(Debug, Serialize)]
pub struct ExprStmt {
    /// Operand expression retained for later lowering and checking.
    pub expr: Box<Expr>,
}

/// A postfix increment or decrement request; place validity is checked semantically.
#[derive(Debug, Serialize)]
pub struct IncDecStmt {
    /// Update destination; syntax alone does not establish an assignable numeric place.
    pub target: Box<Expr>,
    /// Parsed operator identity; operand compatibility is checked later.
    pub op: IncDecOp,
}

/// Direction of a postfix update.
#[derive(Debug, Clone, Copy, Serialize)]
pub enum IncDecOp {
    /// Postfix increment (`↑`).
    Inc,
    /// Postfix decrement (`↓`).
    Dec,
}

/// A conditional with a block/single-statement body, optional catch, and optional else chain.
#[derive(Debug, Serialize)]
pub struct IfStmt {
    /// Condition expression; boolean compatibility is checked semantically.
    pub cond: Box<Expr>,
    /// Body for the true branch.
    pub then: IfBody,
    /// Attached error-handler clause, or `None` when no `cape` was written.
    pub catch: Option<CatchClause>,
    /// Else/else-if continuation, or `None` when absent.
    pub else_: Option<ElseClause>,
}

/// Authored body form shared by control-flow statements; preserves braces versus `ergo`.
#[derive(Debug, Serialize)]
pub enum IfBody {
    /// Braced body preserving its closing trivia.
    Block(BlockStmt),
    /// Single statement introduced by `ergo`, without a synthetic block.
    Then(Box<Stmt>),
}

/// An else-chain link with its own leading trivia and any branch-local catch.
#[derive(Debug, Serialize)]
pub enum ElseClause {
    /// An else-if link; `stmt` owns the nested conditional.
    ElseIf {
        /// Nested conditional forming the next else-if link.
        stmt: Box<IfStmt>,
        /// Leading trivia (comments and blank lines) before the `sin` branch link.
        leading_trivia: Vec<Trivia>,
    },
    /// Braced else body with optional branch-local catch.
    Block {
        /// Braced else body.
        body: BlockStmt,
        /// Attached error-handler clause, or `None` when no `cape` was written.
        catch: Option<CatchClause>,
        /// Comments and newlines before this construct, in source order; empty when none attach.
        leading_trivia: Vec<Trivia>,
    },
    /// Single-statement else body with optional branch-local catch.
    Stmt {
        /// Single else statement.
        stmt: Box<Stmt>,
        /// Attached error-handler clause, or `None` when no `cape` was written.
        catch: Option<CatchClause>,
        /// Comments and newlines before this construct, in source order; empty when none attach.
        leading_trivia: Vec<Trivia>,
    },
}

/// One iteration clause: one mode and its same-level lockstep sources/binders.
#[derive(Debug, Serialize)]
pub struct ForClause {
    /// Source iteration category selected by `ex`, `de`, or `ab`.
    pub mode: ForMode,
    /// Source expressions joined by `with` within this clause.
    pub sources: Vec<Expr>,
}

/// Iteration syntax retaining nested clauses and optional coordinate/lane names.
///
/// Commas separate loop levels (outermost first); sources and binders within one
/// clause are paired in lockstep. Semantic lowering validates the exact mode and
/// source shape for each clause.
#[derive(Debug, Serialize)]
pub struct ForStmt {
    /// Loop clauses, ordered outermost to innermost. `de` has exactly one clause.
    pub clauses: Vec<ForClause>,
    /// Binders grouped clause-by-clause. A group count mismatch is preserved
    /// for the semantic named refusal rather than repaired by the parser.
    pub bindings: Vec<Vec<BindingPattern>>,
    /// Per-binder conversion tails, same shape as `bindings`: `conversions[c][b]
    /// is `Some` only when binder `b` of clause `c` is a [`BindingPattern::Ident`]
    /// with a written `↦` tail (`let j ↦ f32`). The parser refuses a tail after
    /// any other binder kind, and carried `reducta` heads refuse every tail.
    pub conversions: Vec<Vec<Option<ConversionTail>>>,
    /// Coordinate bindings grouped by clause, in outer-to-inner order.
    pub apud: Vec<Vec<CoordinateBinding>>,
    /// Directive word from the optional `filum` clause (always `lane`);
    /// `None` when unwritten. The directive binds no name.
    pub filum: Option<Ident>,
    /// Authored reassignment policy for introduced bindings.
    pub mutability: AstMutability,
    /// Optional termination guard (`dum <cond>` / `while <cond>` or `donec <cond>` / `until <cond>`)
    /// after binders.
    pub guard: Option<ForGuard>,
    /// Optional `si <cond>` (`if <cond>`) filter guard after binders and any termination guard.
    pub filter: Option<Expr>,
    /// Authored body; execution and body legality are handled after parsing.
    pub body: IfBody,
    /// Attached error-handler clause, or `None` when no `cape` was written.
    pub catch: Option<CatchClause>,
}

/// Polarity of a `for` (`itera`) head termination guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum ForGuardPolarity {
    /// Continuation guard (`dum <cond>`, en `while <cond>`): breaks when false.
    While,
    /// Stop guard (`donec <cond>`, en `until <cond>`): breaks when true.
    Until,
}

/// Optional `for` (`itera`) head termination guard pairing authored polarity with condition.
#[derive(Debug, Serialize)]
pub struct ForGuard {
    /// Authored guard polarity (`dum` / `while` vs `donec` / `until`).
    pub polarity: ForGuardPolarity,
    /// Guard condition expression.
    pub cond: Expr,
}

/// Iteration source mode; semantic lowering selects element, key, or range behavior.
#[derive(Debug, Clone, Copy, Serialize)]
pub enum ForMode {
    /// Element/value iteration (`ex`).
    From,
    /// Key iteration (`de`) over one source.
    Ref,
    /// Range iteration (`ab`).
    Range,
}

/// Value-switch syntax with ordered cases and optional default and catch clauses.
#[derive(Debug, Serialize)]
pub struct SwitchStmt {
    /// Subject value evaluated by the switch.
    pub expr: Box<Expr>,
    /// Case clauses in source order; values are checked later.
    pub cases: Vec<SwitchCase>,
    /// Fallback clause, or `None` when no default was written.
    pub default: Option<DefaultCase>,
    /// Attached error-handler clause, or `None` when no `cape` was written.
    pub catch: Option<CatchClause>,
}

/// One value-switch case; expressions are not resolved constants here.
#[derive(Debug, Serialize)]
pub struct SwitchCase {
    /// Nonempty authored value expressions, before constant folding or typechecking.
    pub values: Vec<Expr>,
    /// Authored body; execution and body legality are handled after parsing.
    pub body: IfBody,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// Fallback body shared by switch and pattern-match syntax.
#[derive(Debug, Serialize)]
pub struct DefaultCase {
    /// Authored body; execution and body legality are handled after parsing.
    pub body: IfBody,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// A multi-subject pattern match before pattern compatibility and coverage analysis.
#[derive(Debug, Serialize)]
pub struct MatchStmt {
    /// `omnia` marker requiring exhaustive semantic coverage.
    pub exhaustive: bool,
    /// Scrutinee expressions in source order; arms match positions against this sequence.
    pub subjects: Vec<Expr>,
    /// Match arms in source order; syntax alone does not establish coverage.
    pub arms: Vec<MatchArm>,
    /// Fallback clause, or `None` when no default was written.
    pub default: Option<DefaultCase>,
}

/// One match arm with a pattern per subject and an authored body.
#[derive(Debug, Serialize)]
pub struct MatchArm {
    /// Patterns in subject order; arity and compatibility are semantic obligations.
    pub patterns: Vec<Pattern>,
    /// Authored body; execution and body legality are handled after parsing.
    pub body: IfBody,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// Pattern syntax accepted inside `discerne`.
///
/// Patterns here identify grammar shape and bound names only. Variant
/// resolution, literal compatibility, and exhaustiveness are checked after name
/// and type information exist.
#[derive(Debug, Serialize)]
pub enum Pattern {
    /// Match without binding; payload is the underscore span.
    Wildcard(Span),
    /// Unresolved name pattern with optional binding suffix (`None` when absent).
    Ident(Ident, Option<PatternBind>),
    /// A type-pattern expression classified by the parser's type-name lookahead.
    ///
    /// The full type expression is retained so bounded collection and tensor
    /// shape arguments remain available to lowering. Keeping this distinction
    /// in syntax prevents later phases from guessing whether a name was
    /// intended as a new binding or a type predicate. The optional suffix is
    /// `None` when the type predicate introduces no alias or payload bindings.
    Type(TypeExpr, Option<PatternBind>),
    /// Literal pattern with its source span; compatibility is checked later.
    Literal(Literal, Span),
    /// A leading minus over a number literal (`casu -1`, `casu -2.5`,
    /// `casu -∞`). The lexer never produces signed numbers, so the literal
    /// keeps its unsigned magnitude and the pattern owns the sign.
    NegatedLiteral(Literal, Span),
    /// Alternatives for one scrutinee, written `casu A aut B`.
    Or(Vec<Pattern>),
    /// Qualified variant-name pattern with an optional binding suffix.
    Path(PathPattern),
}

/// A dotted variant path with an optional alias or payload-destructuring binder.
#[derive(Debug, Serialize)]
pub struct PathPattern {
    /// Written path components in order, ending in the variant name; no resolution is stored.
    pub segments: Vec<Ident>,
    /// Optional alias or payload-destructuring suffix; `None` means no binding suffix.
    pub bind: Option<PatternBind>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// Optional binding suffix on a matched name, type, or variant path.
#[derive(Debug, Serialize)]
pub enum PatternBind {
    /// `ut NAME`: bind the matched value under an alias.
    Alias(Ident),

    /// Destructure and bind payload slots with optional per-slot `ut` aliases.
    Bindings {
        /// Authored reassignment policy for introduced bindings.
        mutability: AstMutability,
        /// Payload-slot selections and optional aliases in source order.
        bindings: Vec<ExtractField>,
    },
}

/// Ordered guard clauses whose lowering determines conditional control flow.
#[derive(Debug, Serialize)]
pub struct GuardStmt {
    /// Guard clauses in source order; empty represents no parsed clauses.
    pub clauses: Vec<GuardClause>,
}

/// A guard condition and the body associated with that condition.
#[derive(Debug, Serialize)]
pub struct GuardClause {
    /// Condition expression; boolean compatibility is checked semantically.
    pub cond: Box<Expr>,
    /// Authored body; execution and body legality are handled after parsing.
    pub body: IfBody,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// The modifier slot of a `fac` block.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum DoModifier {
    /// Plain `fac { … }`.
    None,
    /// `fac omnia` (en `do all`): legacy spelling; launches inside defer their
    /// faults to the block's exit.
    All,
    /// `fac gregatim` (en `do batch`): launches inside defer their faults to the
    /// block's exit, retaining this distinct authored spelling.
    Batch,
    /// `fac machina` (en `do device`): a checked device-resident region.
    Device,
    /// `fac idonea` (en `do eligible`): active device-eligibility permission.
    Eligible,
}

/// A scoped `fac` block with optional error handling.
#[derive(Debug, Serialize)]
pub struct DoStmt {
    /// The word directly after `fac`: `omnia` (en `do all`), `gregatim`
    /// (en `do batch`), `machina` (en `do device`), or `idonea` (en `do eligible`).
    pub modifier: DoModifier,
    /// Compile-time disciplines authored on this block.
    pub discipline: DoDiscipline,
    /// Authored body; execution and body legality are handled after parsing.
    pub body: BlockStmt,
    /// Attached error-handler clause, or `None` when no `cape` was written.
    pub catch: Option<CatchClause>,
}

/// Return syntax with or without an explicitly written success value.
#[derive(Debug, Serialize)]
pub struct ReturnStmt {
    /// Success-result expression, or `None` for a valueless return.
    pub value: Option<Box<Expr>>,
}

/// `redde filum` / `return thread` — end the current thread lane.
#[derive(Debug, Serialize)]
pub struct ReturnThreadStmt {
    /// Optional written operand, retained so semantic analysis can diagnose the
    /// forbidden value explicitly; `None` for a valueless thread return.
    pub value: Option<Box<Expr>>,
}

/// Unlabeled or coordinate-targeted break syntax; enclosing targets are checked later.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BreakStmt {
    /// Source byte span covering this construct.
    pub span: Span,
    /// Optional targeted coordinate group (`break at [...]`); `None` for unlabeled breaks.
    pub target: Option<Vec<Ident>>,
}

/// Unlabeled or coordinate-targeted continue syntax; enclosing targets are checked later.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ContinueStmt {
    /// Source byte span covering this construct.
    pub span: Span,
    /// Optional targeted coordinate group (`continue at [...]`); `None` for unlabeled continues.
    pub target: Option<Vec<Ident>>,
}

/// A thrown error value for the enclosing recoverable error channel.
#[derive(Debug, Serialize)]
pub struct ThrowStmt {
    /// Authored value expression, not a constant-folded or typechecked result.
    pub value: Box<Expr>,
}

/// A fatal failure statement and its authored payload expression.
#[derive(Debug, Serialize)]
pub struct PanicStmt {
    /// Authored value expression, not a constant-folded or typechecked result.
    pub value: Box<Expr>,
}

/// An explicit no-operation statement, distinct from trivia-only boundaries.
#[derive(Debug, Serialize)]
pub struct PassStmt {
    /// Source byte span covering this construct.
    pub span: Span,
}

/// `reddet future` — await a promise and return its resolved value.
///
/// Valid only inside a `fiet` body. The operand must be a compatible
/// `promissum<T>` or `promissum<T ⇥ E>`.
#[derive(Debug, Serialize)]
pub struct ReturnAwaitStmt {
    /// Promise-valued operand; callable context and channel compatibility are checked later.
    pub future: Box<Expr>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// `exspecta future` — await a promise to completion and discard its success value.
///
/// Valid inside `fiet`, `flumen`, and `incipit fiet` bodies. Discards any success `T`
/// (not only `vacuum`) and propagates a compatible `E`.
#[derive(Debug, Serialize)]
pub struct AwaitDiscardStmt {
    /// Promise-valued operand; callable context and channel compatibility are checked later.
    pub future: Box<Expr>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// `cede exspecta future` — await a promise and yield its resolved value.
///
/// Valid only inside an stream (`flumen`) body; the operand must be a
/// compatible `promissum<T>` whose payload becomes the yielded stream value.
#[derive(Debug, Serialize)]
pub struct YieldAwaitStmt {
    /// Promise-valued operand; callable context and channel compatibility are checked later.
    pub future: Box<Expr>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// An attached catch block introducing a name for the handled error.
/// Leading trivia is kept on the continuation keyword, separately from the handler body.
#[derive(Debug, Serialize)]
pub struct CatchClause {
    /// Comments and newlines immediately before the continuation keyword.
    pub leading_trivia: Box<[Trivia]>,
    /// Name introduced for the handled error inside the catch body.
    pub binding: Ident,
    /// Authored body; execution and body legality are handled after parsing.
    pub body: BlockStmt,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// A fatal assertion with an optional diagnostic-message expression.
#[derive(Debug, Serialize)]
pub struct AssertStmt {
    /// Condition expression; boolean compatibility is checked semantically.
    pub cond: Box<Expr>,
    /// Failure-message expression, or `None` when omitted.
    pub message: Option<Box<Expr>>,
}

/// `requirit <cond> iace <err>` — recoverable guard statement (en surface
/// `require <cond> throw <err>`).
///
/// Desugars to `si non (cond) { iace err }` at lowering; the thrown value
/// enters the enclosing function's `⇥ E` channel, unlike `adfirma` (fatal).
#[derive(Debug, Serialize)]
pub struct RequireStmt {
    /// Condition expression; boolean compatibility is checked semantically.
    pub cond: Box<Expr>,
    /// Error expression raised only when the condition is false.
    pub error: Box<Expr>,
}

/// `reice <cond> iace <err>` — recoverable reject guard statement (en surface
/// `reject <cond> throw <err>`); the boolean opposite of `requirit`.
///
/// Desugars to `si (cond) { iace err }` at lowering; the thrown value enters
/// the enclosing function's `⇥ E` channel, same as `requirit`.
#[derive(Debug, Serialize)]
pub struct RejectStmt {
    /// Condition expression; boolean compatibility is checked semantically.
    pub cond: Box<Expr>,
    /// Error expression raised only when the condition is true.
    pub error: Box<Expr>,
}

/// A source output/diagnostic statement and ordered argument expressions.
#[derive(Debug, Serialize)]
pub struct OutputStmt {
    /// Authored output word and its source span.
    pub word: Ident,
    /// Output family selected by the source keyword.
    pub kind: OutputKind,
    /// Output arguments in source order; the parser requires at least one expression.
    pub args: Vec<Expr>,
}

/// Authored output family; output routing is not performed by syntax nodes.
#[derive(Debug, Clone, Copy, Serialize)]
pub enum OutputKind {
    /// Ordinary `scribe` output.
    Write,
    /// `vide` diagnostic/debug output.
    Debug,
    /// `mone` warning output.
    Warn,
    /// `nota` informational output.
    Print,
}

/// Module-entry syntax, preserving sync/async posture and optional argument/exit clauses.
#[derive(Debug, Serialize)]
pub struct EntryStmt {
    /// Distinguishes `incipiet` from synchronous `incipit`.
    pub is_async: bool,

    /// Entrypoint body in either block or single-statement form.
    pub body: IfBody,
    /// Optional entry argument binder; `None` when no argument clause was written.
    pub args: Option<Ident>,
    /// Optional authored entry exit expression; `None` when the clause was omitted.
    pub exitus: Option<Box<Expr>>,
}

/// Field destructuring from a source value, with optional aliases and rest binding.
#[derive(Debug, Serialize)]
pub struct ExtractStmt {
    /// Value from which named fields are selected.
    pub source: Box<Expr>,
    /// Authored reassignment policy for introduced bindings.
    pub mutability: AstMutability,
    /// Field entries in source order; empty for an empty field list.
    pub fields: Vec<ExtractField>,
    /// Rest binding, or `None` when no rest name was written.
    pub is_rest: Option<Ident>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// One selected field and its optional local alias, shared by destructuring forms.
#[derive(Debug, Serialize)]
pub struct ExtractField {
    /// Selected source field or payload-slot name.
    pub name: Ident,
    /// Local alias from `ut`, or `None` to retain the selected name.
    pub alias: Option<Ident>,
}

// =============================================================================
// Expressions
// =============================================================================

/// One expression with parser-local identity and source provenance; no inferred type is stored.
#[derive(Debug, Serialize)]
pub struct Expr {
    /// Parser-local handle for expression-scoped facts; see [`NodeId`].
    pub id: NodeId,
    /// Parsed shape; it does not certify semantic validity.
    pub kind: ExprKind,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// Value-producing source forms.
///
/// These variants encode parse shape, including sugared forms such as optional
/// chains and collection DSL fragments. Lowering decides which forms normalize
/// to shared HIR operations and which remain target-specific.
#[derive(Debug, Serialize)]
pub enum ExprKind {
    /// Unresolved name reference.
    Ident(Ident),
    /// Literal payload awaiting contextual typing.
    Literal(Literal),
    /// Contextual empty value: `vacua`.
    ///
    /// Carries the surface spelling so resolution can prefer a user binding
    /// of the same name (binding-wins).
    Empty(Ident),
    /// Value-literal keyword written in source: `verum`/`falsum`, `nulla`
    /// (or its `nihil` alias) and `NaN`.
    ///
    /// Carries the surface spelling so resolution can prefer a user binding
    /// of the same name (binding-wins), exactly like [`ExprKind::Empty`].
    KeywordLiteral(KeywordLiteralExpr),
    /// Infix operation with precedence already represented by nesting.
    Binary(BinaryExpr),
    /// Unary operator and operand.
    Unary(UnaryExpr),
    /// Conditional value with two branches.
    Ternary(TernaryExpr),
    /// Call syntax with unresolved callee and actuals.
    Call(CallExpr),
    /// Named member access.
    Member(MemberExpr),
    /// Computed index access.
    Index(IndexExpr),
    /// Postfix superscript integer power: `x²`, `x⁰`, `x⁻¹²`.
    SuperscriptPower(SuperscriptPowerExpr),
    /// Postfix gradient selection: `call(...) ∇ [places]?`.
    Gradient(GradientExpr),
    /// Optional chain: `x?.y`, `x?[y]`, `x?(args)`.
    OptionalChain(OptionalChainExpr),
    /// Non-null assertion: `x!.y`, `x![y]`, `x!(args)`.
    NonNull(NonNullExpr),
    /// Assignment retaining its source route and recovery metadata.
    Assign(AssignExpr),
    /// Postfix `∷` conversion.
    Ascribe(AscribeExpr),
    /// `finge` variant construction.
    Variant(VariantExpr),
    /// `clausura` closure. Boxed: the variant dominates `ExprKind`'s size
    /// (`clippy::large_enum_variant`); closures are allocated once at parse.
    Closure(Box<ClosureExpr>),
    /// `cede` yield carrier.
    Yield(YieldExpr),
    /// Ordered array/shape literal.
    Array(ArrayExpr),
    /// Construction/object fields, distinct from constant JSON payloads.
    Object(ObjectExpr),
    /// Range: `x‥y`, `x…y`, `x ante y`, `x usque y`.
    Range(RangeExpr),
    /// Runtime conversion: `↦ target`.
    Conversion(ConversionExpr),
    /// Elementwise conversion request: `↠ ElemType`.
    ShapedConversion(ShapedConversionExpr),
    /// `scriptum` interpolated script.
    FormatCall(FormatCallExpr),
    /// `lege` input.
    Read(ReadExpr),
    /// Expression-form `ad 'route' (opener)?`.
    Route(Box<RouteExpr>),
    /// `praefixum { … }` build-time initializer body.
    Comptime(ComptimeExpr),
    /// Build-time file embed `insere "path"` (en `embed`). Semantic lowering
    /// admits it inside compile-time initializer trees, including local constants
    /// and field defaults; typechecking and folding supply the embedded value.
    Embed(EmbedExpr),
    /// `ego` self reference, carrying its authored identifier so a live value
    /// binding of the active receiver spelling can shadow it.
    Self_(Ident),
    /// Explicit grouping retained around the inner expression.
    Paren(Box<Expr>),
    /// Runtime variant check: `expr est <type>`.
    /// WHY: `est` with a type RHS is semantically a tag check, not value
    /// equality. Separating it from Binary(Is, ...) lets typecheck and codegen
    /// treat it as a variant discrimination (matches!) without overloading the
    /// equality path.
    TypeCheck(TypeCheckExpr),
    /// `iuncta<A, B> [a, b]` tuple construction.
    Tuple(TupleExpr),
    /// Extent-bearing type expression used as a value constructor.
    Construct(TypeExpr),
    /// Owned reduction expression: `reducta via Op ex source ...`.
    Reduce(Box<ReduceExpr>),
    /// Carried-state reduction expression: `reducta ex source cum init ut carry ...`.
    CarriedReduce(Box<CarriedReduceExpr>),
    /// Ordered prefix expression: `scan via Op [total inclusive|exclusive] ...`.
    Scan(Box<ScanExpr>),
    /// Field-wise map over one or more record sources.
    Map(Box<MapExpr>),
    /// Owned sort expression: `ordinata via ascendens ex source [fixum x { key }]`.
    Sort(Box<SortExpr>),
    /// Keyed sort expression: `ordinata ex|de source secundum [key ▲, ...] [range|exclusive|inclusive expr]`.
    SortKeys(Box<SortKeysExpr>),
    /// Copy-into statement: `target ⇇ value` (U+21C7).
    ///
    /// Copies every value of `value` into the existing storage of `target`;
    /// the whole expression is `vacuum`-shaped.
    CopyInto(CopyIntoExpr),
    /// Capture boundary: `capta { body }`.
    ///
    /// Lowering captures the error channel in a `trapped<R, T>` result and lifts
    /// the body's trailing expression statement as its success value. The AST
    /// retains the ordinary block rather than inserting synthetic return nodes.
    Trap(Box<TrapExpr>),
    /// Call default: `call ⊥ default`.
    ///
    /// Supplies `default` when the failable `call` fails through its `⇥`
    /// error channel. The parser admits only a call operand; semantic analysis
    /// requires the call to be failable.
    CallDefault(CallDefaultExpr),
    /// Format operator: `value ¶ "spec"`, producing `textus` after typechecking.
    Format(FormatExpr),
    /// Explicitly specialized computational space reference in an `ex` loop source
    /// (`Pixels<size N>`, `pkg.Pixels<size 2, size 3>`). Does not consume a trailing
    /// `{ ... }` block as an inline space refinement.
    SpaceSpecialize(Box<SpaceExpr>),
}

/// `call ⊥ default`: the call-site default channel.
#[derive(Debug, Serialize)]
pub struct CallDefaultExpr {
    /// The failable call whose `⇥` failure is replaced.
    pub call: Box<Expr>,
    /// Value evaluated only when `call` fails.
    pub default: Box<Expr>,
}

/// A `capta` block retaining its source span and ordinary statement sequence.
#[derive(Debug, Serialize)]
pub struct TrapExpr {
    /// Authored body; execution and body legality are handled after parsing.
    pub body: BlockStmt,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// Source shape for the `¶` format operator.
///
/// The parser requires a string literal specification; semantic analysis parses
/// its contents and validates them against the value's type.
#[derive(Debug, Serialize)]
pub struct FormatExpr {
    /// Value being formatted.
    pub value: Box<Expr>,
    /// Spec literal text, without quotes.
    pub spec: Symbol,
    /// Span of the spec literal.
    pub spec_span: Span,
}

/// Source shape for the `⇇` copy-into statement: `target ⇇ value` copies
/// every value of `value` into the existing storage of `target`.
#[derive(Debug, Serialize)]
pub struct CopyIntoExpr {
    /// The existing storage that receives the values.
    pub target: Box<Expr>,
    /// The value expression copied into the target.
    pub value: Box<Expr>,
}

/// Source-owned clauses for a parsed field map, pending semantic support.
#[derive(Debug, Serialize)]
pub struct MapExpr {
    /// Source expressions in lockstep order.
    pub sources: Vec<Expr>,
    /// Coordinate clause, including an explicitly empty clause when present.
    pub apud: Option<Vec<CoordinateBinding>>,
    /// Field value binders in source order.
    pub binders: Vec<Ident>,
    /// Uniform result field type, when explicitly requested.
    pub conversion: Option<TypeExpr>,
    /// Body evaluated for each field.
    pub body: BlockStmt,
}

/// Source-owned clauses for the closed contextual reduction family.
#[derive(Debug, Serialize)]
pub struct ReduceExpr {
    /// Whether the reduction head was written as a glyph.
    pub glyph: bool,
    /// Parsed operator identity; operand compatibility is checked later.
    pub op: ReductionOperator,
    /// Reduction input expression.
    pub source: Box<Expr>,
    /// Additional lockstep sources joined by `with`; empty for a single-source reduction.
    pub lockstep: Vec<Expr>,
    /// Coordinate binders in source order; empty when no coordinate clause was written.
    pub apud: Vec<CoordinateBinding>,
    /// Grouping expression from `pro`, or `None` for an ungrouped reduction.
    pub group: Option<Box<Expr>>,
    /// Directive word from the `filum` clause, or `None` when no lane clause was written.
    /// The directive binds no name.
    pub filum: Option<Ident>,
    /// Binder reassignment policy; parser uses `Immutable` when there is no body.
    pub mutability: AstMutability,
    /// Optional single-name binder; a body uses this or `binding_pattern`.
    pub binding: Option<Ident>,
    /// Positional point binder, when written instead of a single name.
    pub binding_pattern: Option<BindingPattern>,
    /// Additional lockstep binders joined by `with`, in source order after `binding`.
    pub lockstep_bindings: Vec<Ident>,
    /// Conversion tail on the primary binder, or `None` when unwritten.
    pub binding_conversion: Option<ConversionTail>,
    /// Conversion tails for lockstep binders, parallel to `lockstep_bindings`.
    pub lockstep_binding_conversions: Vec<Option<ConversionTail>>,
    /// Repeatable `si <cond>` filter guards after binders, combined as logical `and`.
    pub filters: Vec<Expr>,
    /// Optional mapped-value/predicate body; absent together with `binding`.
    pub body: Option<BlockStmt>,
    /// Explicit `vel` identity expression, or `None` when none was supplied.
    pub identity: Option<Box<Expr>>,
}

/// Source-owned shape for a carried-state reduction, not yet executable in HIR.
#[derive(Debug, Serialize)]
pub struct CarriedReduceExpr {
    /// Loop clauses in source order; modes and source grouping are retained.
    pub clauses: Vec<ForClause>,
    /// Coordinates grouped by clause, outermost first.
    pub apud: Vec<Vec<Ident>>,
    /// Initial accumulator value, evaluated before the reduction begins.
    pub init: Box<Expr>,
    /// Name receiving the accumulator in each iteration.
    pub carry: Ident,
    /// Mutability selected for the per-source binders.
    pub mutability: AstMutability,
    /// Per-clause binders mirroring the source layout; omitted slots are NameHoles.
    pub bindings: Vec<Vec<BindingPattern>>,
    /// Repeatable `si <cond>` filter guards after binders, combined as logical `and`.
    pub filters: Vec<Expr>,
    /// Reduction body, parsed while carried-stop syntax is enabled.
    pub body: BlockStmt,
}

/// Source-owned clauses for the ordered prefix family. The final `vel` tail
/// remains an ordinary outer coalesce expression; it is never an accumulator
/// identity.
#[derive(Debug, Serialize)]
pub struct ScanExpr {
    /// Prefix-combine operation; semantic analysis checks scan support.
    pub op: ReductionOperator,
    /// Inclusive/exclusive prefix convention; defaults to `Inclusive` when unwritten.
    pub total: ScanTotal,
    /// Ordered-prefix input expression.
    pub source: Box<Expr>,
    /// Required coordinate binder list in source order.
    pub apud: Vec<Ident>,
    /// Optional `pro` grouping expression; `None` when omitted.
    pub group: Option<Box<Expr>>,
    /// Lane traversal direction; defaults to `Ascending` when unwritten.
    pub order: SortDirection,
    /// Directive word from the required `filum` clause (always `lane`); it binds no name.
    pub filum: Ident,
    /// Required immutable per-element binder.
    pub binding: Ident,
    /// Optional conversion applied to each source element before it is exposed to the body.
    pub binding_conversion: Option<ConversionTail>,
    /// Required per-element value/predicate block.
    pub body: BlockStmt,
}

/// Whether each output element includes its own source value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ScanTotal {
    /// Each prefix includes its own source element; parser default.
    Inclusive,
    /// Each prefix stops before its own source element.
    Exclusive,
}

/// A built-in reduction operator or an authored policy parameter in a `via` slot.
///
/// Built-in operator words resolve to `Word`; unclaimed identifiers parse as
/// `Param` for semantic policy-scope validation.
#[derive(Debug, Clone, Serialize)]
pub enum ReductionOperator {
    /// A locale-defined built-in operator.
    Word(ReduceOp),
    /// An authored policy parameter name.
    Param(Ident),
}

/// The ten operations; surface spellings belong to the active locale pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ReduceOp {
    /// Sum mapped values.
    Sum,
    /// Multiply mapped values.
    Product,
    /// Select the greatest mapped value.
    Max,
    /// Select the least mapped value.
    Min,
    /// Select the coordinate of the greatest mapped value.
    ArgMax,
    /// Select the coordinate of the least mapped value.
    ArgMin,
    /// Require every mapped predicate to hold.
    All,
    /// Require at least one mapped predicate to hold.
    Any,
    /// Count values satisfying the mapped predicate.
    Count,
    /// `prima` (en `first`): the first element whose body predicate holds.
    First,
}

/// Sort expression: direction word, `ex` (values) or `de` (keys), a source and
/// an optional key body in the reduce body form.
#[derive(Debug, Serialize)]
pub struct SortExpr {
    /// Required ascending/descending order.
    pub direction: SortOrder,
    /// Whether the source supplies values or keys.
    pub source_mode: SortSourceMode,
    /// Expression whose values or keys are ordered.
    pub source: Box<Expr>,
    /// Key-binder policy; parser uses `Immutable` when there is no key body.
    pub mutability: AstMutability,
    /// Optional per-element key binder; parser construction pairs it with `body`.
    pub binding: Option<Ident>,
    /// Optional key-producing block; absent together with `binding`.
    pub body: Option<BlockStmt>,
}

/// A built-in sort direction or an authored policy parameter in a `via` slot.
///
/// The scan order clause remains a literal [`SortDirection`].
#[derive(Debug, Clone, Serialize)]
pub enum SortOrder {
    /// A locale-defined built-in direction.
    Word(SortDirection),
    /// An authored policy parameter name.
    Param(Ident),
}

/// Sort direction; the surface words belong to the active locale pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum SortDirection {
    /// Order from lesser keys to greater keys.
    Ascending,
    /// Order from greater keys to lesser keys.
    Descending,
}

/// Which side of a source the sort orders: values (`ex`) or keys (`de`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum SortSourceMode {
    /// Order source values (`ex`).
    Values,
    /// Order source keys (`de`).
    Keys,
}

/// Direction and missing-value placement for a postfix triangle sort key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum SortKeyDirection {
    /// `▲` (U+25B2): ascending, absent values last.
    AscNullsLast,
    /// `▼` (U+25BC): descending, absent values last.
    DescNullsLast,
    /// `△` (U+25B3): ascending, absent values first.
    AscNullsFirst,
    /// `▽` (U+25BD): descending, absent values first.
    DescNullsFirst,
}

impl SortKeyDirection {
    /// Surface triangle glyph for this direction and missing-value placement.
    #[must_use]
    pub const fn glyph(self) -> &'static str {
        match self {
            Self::AscNullsLast => "▲",
            Self::DescNullsLast => "▼",
            Self::AscNullsFirst => "△",
            Self::DescNullsFirst => "▽",
        }
    }

    /// True when present values are ordered descending (`▼` or `▽`).
    #[must_use]
    pub const fn is_descending(self) -> bool {
        matches!(self, Self::DescNullsLast | Self::DescNullsFirst)
    }

    /// True when absent values are placed first (`△` or `▽`).
    #[must_use]
    pub const fn nulls_first(self) -> bool {
        matches!(self, Self::AscNullsFirst | Self::DescNullsFirst)
    }
}

/// One named projection key paired with its postfix triangle direction.
#[derive(Debug, Serialize)]
pub struct SortKeySpec {
    /// Authored key identifier resolved against source element projections.
    pub key: Ident,
    /// Triangle direction and missing-value placement.
    pub direction: SortKeyDirection,
    /// Source span covering `<key> <triangle>`.
    pub span: Span,
}

/// Mode of a trailing observation range after triangle sort keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum SortRangeMode {
    /// `range <range-expr>` (la `ab`), e.g. `range 20 ‥ 40`.
    Range,
    /// `exclusive <expr>` (la `ante`), e.g. `exclusive 20`.
    Exclusive,
    /// `inclusive <expr>` (la `usque`), e.g. `inclusive 19`.
    Inclusive,
}

/// Trailing positional range restricting an ordered observation.
#[derive(Debug, Serialize)]
pub struct SortRangeClause {
    /// Authored range keyword mode.
    pub mode: SortRangeMode,
    /// Range or bound expression.
    pub expr: Box<Expr>,
    /// Source span covering the range keyword and expression.
    pub span: Span,
}

/// Keyed sort expression: `sort from|ref <source> by [<key> <triangle>, ...] [range|exclusive|inclusive <expr>]`.
#[derive(Debug, Serialize)]
pub struct SortKeysExpr {
    /// Whether the sort orders values (`ex`) or map keys (`de`).
    pub source_mode: SortSourceMode,
    /// Expression supplying the source sequence or collection.
    pub source: Box<Expr>,
    /// Nonempty ordered list of triangle sort keys.
    pub keys: Vec<SortKeySpec>,
    /// Optional trailing positional observation range.
    pub range: Option<SortRangeClause>,
}

/// Tuple construction with explicit element types and ordered value expressions.
///
/// The parser requires a nonempty angle-bracket type list; semantic analysis
/// checks the value count against the declared slot count.
#[derive(Debug, Serialize)]
pub struct TupleExpr {
    /// Required, nonempty tuple-slot type list in source order on parser-produced nodes.
    pub type_args: Vec<TypeExpr>,
    /// Tuple-slot values in order; an empty list is representable but does not prove valid arity.
    pub elements: Vec<Expr>,
}

/// A value-literal keyword and the spelling it was written with.
#[derive(Debug, Serialize)]
pub struct KeywordLiteralExpr {
    /// Literal denoted by the keyword before same-named binding resolution.
    pub literal: Literal,
    /// Authored keyword name and span, retained so a binding can take precedence.
    pub ident: Ident,
}

impl ExprKind {
    /// The literal this form denotes, whether it is a plain literal or a
    /// value-literal keyword that a same-named binding may still shadow.
    ///
    /// Returns `None` for every other form, including `Vacua` and parenthesized
    /// literals; this query does not recurse or resolve same-named bindings.
    #[must_use]
    pub fn literal(&self) -> Option<&Literal> {
        match self {
            Self::Literal(literal) => Some(literal),
            Self::KeywordLiteral(keyword) => Some(&keyword.literal),
            _ => None,
        }
    }
}

/// An unresolved authored name and its byte span.
///
/// `name` is meaningful only in the lexer interner associated with this tree.
/// The lexer normalizes identifier text, and annotation parsing can canonicalize
/// keyword names; use the span and source for exact authored bytes. Cloning an
/// identifier does not allocate a new symbol or semantic definition.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Ident {
    /// Name symbol in this tree's associated lexer interner.
    pub name: Symbol,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// One slot in an `apud` (`at`) coordinate clause on a data traversal head.
///
/// For ordinary positional bindings (`at [i]`), `label` is `None` and
/// `binding` names the zero-based position local. For labeled axis bindings
/// (`at [year: i]`), `label` names the declared space axis (exposing its
/// semantic coordinate value in scope) while `binding` names the zero-based
/// physical position local along that axis.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CoordinateBinding {
    /// Declared axis label when written as `label: binding`.
    pub label: Option<Ident>,
    /// Position binding identifier (`i` in both `at [i]` and `at [year: i]`).
    pub binding: Ident,
}

impl CoordinateBinding {
    /// Source byte span covering the label (if written) through the binding.
    #[must_use]
    pub fn span(&self) -> Span {
        match &self.label {
            Some(label) => label.span.merge(self.binding.span),
            None => self.binding.span,
        }
    }
}

/// Literal payloads preserved by syntax, before contextual typing or range checking.
///
/// Symbol payloads refer to the accompanying interner. Signs on ordinary numeric
/// expressions live in unary syntax rather than changing integer magnitude storage.
#[derive(Debug, Serialize)]
pub enum Literal {
    /// WHY: Ordinary expression integers carry an unsigned u64 magnitude;
    /// negative expressions are unary negation over this magnitude. Signed
    /// consumers convert at their own checked boundaries.
    Int(u64),
    /// Integer literal carrying both its parsed `u64` magnitude and authored
    /// non-plain source spelling (`0x…`, `0b…`, `0o…`, or `_`-separated decimal).
    IntText {
        /// Parsed unsigned magnitude.
        value: u64,
        /// Exact authored source spelling in the associated interner.
        text: Symbol,
    },
    /// Integer literal beyond `u64`: cleaned digit text, decimal or
    /// `0x`/`0o`/`0b` prefixed, retained for exact parsing by semantic consumers.
    BigInt(Symbol),
    /// Widthless infinity glyph (`∞`); negated via unary syntax for `-∞`.
    Infinity,
    /// Widthless non-number literal (`NaN`).
    NaN,
    /// A math constant glyph (`π`) with its thirty-digit decimal text in the
    /// interner; it lowers as a decimal literal, so each store rounds it once.
    MathAtom {
        /// The authored constant.
        atom: radix_lexer::MathAtom,
        /// [`radix_lexer::MathAtom::digits`], interned.
        text: Symbol,
    },
    /// Decimal literal retaining both the lexer's `f64` approximation (`value`)
    /// and exact cleaned digit text in the interner (`text`).
    FloatText {
        /// Lexer-computed floating approximation.
        value: f64,
        /// Exact cleaned literal digit text in the associated interner.
        text: Symbol,
    },
    /// Ordinary string contents without delimiters; authored escapes remain in
    /// the associated interner for later decoding.
    String(Symbol),
    /// Single-quoted ASCII literal payload in the associated interner.
    Ascii(Symbol),
    /// Backtick/format literal payload in the associated interner.
    Template(Symbol),
    /// Pipe-delimited byte literal contents as raw hex text and whitespace in
    /// the interner, not decoded bytes; semantic analysis validates hex pairs.
    Bytes(Symbol),
    /// Inline regex literal body (`regex /…/` or `_ /…/`): the raw pattern
    /// text between the slashes, exactly as authored, with no suffix flags.
    Regex(Symbol),
    /// Compile-time JSON-shaped object, such as `{ "key": 1 }` or `{}`.
    /// The payload is a constant JSON tree, not the field-initializer syntax
    /// of `Object`. Contextual ascription and typechecking determine its type.
    JsonValue(JsonValue),
    /// Boolean literal value.
    Bool(bool),
    /// Null literal payload; no source spelling or type is encoded here.
    Nil,
    /// Unit (`vacuum` / `void`) value literal (`tacet` / `pass`).
    Unit,
}

/// A member of a compile-time JSON object literal. Keys are always JSON strings;
/// `key_span` is preserved for duplicate-key diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JsonMember {
    /// Span of the quoted key for duplicate-key diagnostics.
    pub key_span: Span,
    /// String key payload in the associated interner.
    pub key: Symbol,
    /// Constant JSON subtree; not an arbitrary Faber expression.
    pub value: JsonValue,
}

/// The parsed constant tree of a compile-time JSON literal.
///
/// Objects retain member order and key spans, including duplicates for later
/// diagnostics. Unlike ordinary [`Literal::Int`] and [`Literal::BigInt`], parsed
/// JSON integers must fit the parser's checked signed magnitude boundary before
/// becoming `Numerus`; floating values retain only `f64`, not exact digit text.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum JsonValue {
    /// Ordered constant object members; empty is `{}` and duplicates remain representable.
    Object(Vec<JsonMember>),
    /// Ordered constant array elements; empty is `[]`.
    Array(Vec<JsonValue>),
    /// String payload in the associated interner.
    String(Symbol),
    /// Signed integer JSON value; parser range checks precede construction.
    Int(i64),
    /// Floating JSON value stored as `f64`.
    Float(f64),
    /// JSON boolean value.
    Bool(bool),
    /// JSON null value, distinct from a missing field.
    Null,
}

/// A parsed infix operation; precedence is encoded in the recursive operand tree.
#[derive(Debug, Serialize)]
pub struct BinaryExpr {
    /// Parsed operator identity; operand compatibility is checked later.
    pub op: BinOp,
    /// Left operand; this position does not by itself specify eager evaluation.
    pub lhs: Box<Expr>,
    /// Right operand; short-circuit behavior depends on the resolved operator.
    pub rhs: Box<Expr>,
}

/// Binary operator identity retained before overload and result-type checking.
///
/// Approximate, fuzzy, strict, and membership operators remain distinct so semantic
/// analysis can choose the appropriate typed operation without reparsing spellings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum BinOp {
    // Arithmetic
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    // Infix extrema (minmax-infix-glyphs family; additive precedence)
    /// Infix maximum (`⊔`), parsed at additive precedence.
    Maximum, // ⊔ upper/max
    /// Infix minimum (`⊓`), parsed at additive precedence.
    Minimum, // ⊓ lower/min
    /// Multiplication.
    Mul,
    /// Division with type-dependent result/rounding semantics.
    Div,
    /// True division (`÷`), distinct from ordinary division.
    TrueDiv, // ÷ true division (always f64 on integers)
    /// Remainder.
    Mod,
    // Glyph products (tensor-glyphs family; multiplicative precedence)
    /// Inner product (`·`), including matrix/vector overloads.
    Dot, // · inner product (dot / matvec / matmul)
    /// Cross product (`×`).
    Cross, // × cross product (3-vectors)
    /// Outer/Kronecker product (`⊗`).
    TensorProduct, // ⊗ outer / Kronecker product
    /// Elementwise product (`⊙`).
    Hadamard, // ⊙ Hadamard / elementwise product
    /// Elementwise division (`⊘`).
    HadamardDiv, // ⊘ Hadamard / elementwise divide
    // Comparison
    /// Value equality.
    Eq,
    /// Negated value equality.
    NotEq,
    /// Approximate equality.
    ApproxEq,
    /// Negated approximate equality.
    ApproxNotEq,
    /// Fuzzy equality.
    FuzzyEq,
    /// Negated fuzzy equality.
    FuzzyNotEq,
    /// Strict equality.
    StrictEq,
    /// Negated strict equality.
    StrictNotEq,
    /// Less than.
    Lt,
    /// Greater than.
    Gt,
    /// Less than or equal.
    LtEq,
    /// Greater than or equal.
    GtEq,
    /// Whole-shape strict below (`⊏`), parsed at comparison precedence.
    SquareBelow, // ⊏
    /// Whole-shape below-or-equal (`⊑`), parsed at comparison precedence.
    SquareBelowEq, // ⊑
    /// Whole-shape strict above (`⊐`), parsed at comparison precedence.
    SquareAbove, // ⊐
    /// Whole-shape above-or-equal (`⊒`), parsed at comparison precedence.
    SquareAboveEq, // ⊒
    // Logical
    /// Logical conjunction.
    And,
    /// Logical disjunction.
    Or,
    // Nullish
    /// Nullish coalescing (`vel`), retaining the fallback as the right operand.
    Coalesce,
    /// Element-wise coalescing (`vel singula`): each none cell of the left operand becomes the
    /// right operand. Rewritten by the type checker; never reaches code generation.
    CoalesceEach,
    /// Nullish coalescing glyph (`⁇`, `U+2047`), the same tier as `Coalesce`
    /// and lowering to the same HIR operator; retained so the Faber emitter
    /// preserves the authored glyph against the word form.
    CoalesceGlyph,
    /// Element-wise coalescing glyph (`⁇ singula`): each none cell of the left operand
    /// becomes the right operand. Rewritten by the type checker; never reaches code
    /// generation.
    CoalesceEachGlyph,
    // Bitwise
    /// Bitwise conjunction.
    BitAnd,
    /// Bitwise disjunction.
    BitOr,
    /// Bitwise exclusive-or.
    BitXor,
    /// Left shift.
    Shl,
    /// Right shift.
    Shr,
    // Identity
    /// Value-form `est`; a type predicate instead uses `TypeCheckExpr`.
    Is,
    /// Negated value-form `est`.
    IsNot,
    // Membership glyphs: `∈` / `∉` (the checker picks range or collection)
    /// Membership (`∈`); semantic analysis selects range or collection behavior.
    Member,
    /// Negated membership (`∉`).
    NotMember,
    // Reverse membership glyphs: `∋` / `∌` (written operand order preserved)
    /// Reverse membership (`∋`); carrier on the left, member on the right.
    Contains,
    /// Negated reverse membership (`∌`); carrier on the left, member on the right.
    NotContains,
    // Inclusion glyphs: `⊂` / `⊆` / `⊃` / `⊇` (backed 1-to-1 by inclusion methods)
    /// Strict subset (`⊂`).
    Subset,
    /// Subset or equal (`⊆`).
    SubsetEq,
    /// Strict superset (`⊃`).
    Supset,
    /// Superset or equal (`⊇`).
    SupsetEq,
}

/// A prefix or paired-delimiter unary operation on an expression.
#[derive(Debug, Serialize)]
pub struct UnaryExpr {
    /// Parsed operator identity; operand compatibility is checked later.
    pub op: UnOp,
    /// Operand enclosed or prefixed by the operator.
    pub operand: Box<Expr>,
}

/// Parser-selected unary operator identity before operand/result type checking.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum UnOp {
    /// Numeric negation (`-`); integer literals remain unsigned magnitudes.
    Neg, // -
    /// Legacy prefix word logical negation (`non` / `not`).
    Not,
    /// Canonical logical negation glyph (`¬`, `U+00AC`).
    NotGlyph, // non
    /// Bitwise complement (`∼`).
    BitNot, // ∼
    /// Round downward (`⌊x⌋`).
    Floor, // ⌊x⌋
    /// Round upward (`⌈x⌉`).
    Ceil, // ⌈x⌉
    /// Round to nearest, with ties to the even neighbor (`⌊x⌉`).
    Nearest, // ⌊x⌉ (ties to the even neighbour)
    /// Square root (`√`).
    RadicalSqrt, // √ x
    /// Cube root (`∛`).
    RadicalCbrt, // ∛ x
    /// Fourth root (`∜`).
    RadicalFourth, // ∜ x
    /// A prefix math word (`sin x`), carrying the canonical method key it
    /// lowers to; one of `radix_lexer::MATH_PREFIX_KEYS`.
    MathWord(&'static str), // sin x
}

/// The value conditional `cond ✓ then ✗ else_`; the parser refuses nested value conditionals.
#[derive(Debug, Serialize)]
pub struct TernaryExpr {
    /// Condition expression; boolean compatibility is checked semantically.
    pub cond: Box<Expr>,
    /// Success branch evaluated when the condition is true.
    pub then: Box<Expr>,
    /// Alternative branch evaluated when the condition is false.
    pub else_: Box<Expr>,
}

/// A call with optional explicit generic arguments and ordered value arguments.
#[derive(Debug, Serialize)]
pub struct CallExpr {
    /// Unresolved callee expression; syntax does not prove callability.
    pub callee: Box<Expr>,
    /// Explicit generic arguments in source order; empty when omitted.
    pub type_args: Vec<GenericArgExpr>,
    /// Value actuals in call order, including spread/marker metadata; empty for no actuals.
    pub args: Vec<Argument>,
}

/// One call actual, preserving spread, label, and access/axis markers for validation.
#[derive(Debug, Serialize)]
pub struct Argument {
    /// Template-call label, when this actual addresses a named hole.
    ///
    /// `None` means an unlabeled actual. Template expansion consumes labels;
    /// ordinary HIR call arguments do not retain them.
    pub label: Option<Symbol>,
    /// Whether the actual is expanded by the `sparge` spread marker.
    pub is_spread: bool, // sparge
    /// Call-site access marker (`ref`/`mut`/`own`/`copy`; Latin `de`/`in`/
    /// `own`/`copy`) written before the argument expression, when present.
    pub marker: Option<TypeMode>,

    /// `axis` marker word written before the argument: the number names an
    /// axis. A second kind of marker beside `marker`; the two never combine.
    pub axis: bool,
    /// Authored value expression, not a constant-folded or typechecked result.
    pub value: Box<Expr>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// A named member access before member lookup.
#[derive(Debug, Serialize)]
pub struct MemberExpr {
    /// Explicit associated-size marker and symbolic projection.
    pub size_projection: Option<(Span, Symbol)>,
    /// Receiver expression to which this postfix operation applies.
    pub object: Box<Expr>,
    /// Unresolved member name, not a definition ID.
    pub member: Ident,
}

/// A computed index access before container/index compatibility is checked.
#[derive(Debug, Serialize)]
pub struct IndexExpr {
    /// Receiver expression to which this postfix operation applies.
    pub object: Box<Expr>,
    /// Index expression; bounds and index type are not checked here.
    pub index: Box<Expr>,
}

/// Postfix superscript integer power (`x²`, `x⁰`, `x⁻¹²`).
///
/// Kept as a dedicated syntax node rather than desugaring to an ordinary method
/// call so source-written member calls can never impersonate direct superscript
/// power semantics.
#[derive(Debug, Serialize)]
pub struct SuperscriptPowerExpr {
    /// Receiver expression to which the exponent applies.
    pub object: Box<Expr>,
    /// Whether a leading superscript minus (`⁻`) was authored.
    pub negative: bool,
    /// Unsigned integer exponent magnitude.
    pub value: u64,
    /// Source span of the superscript integer token.
    pub exponent_span: Span,
}

/// Postfix gradient-selection expression: `call(...) ∇` or `call(...) ∇ [places]`.
///
/// The gradient glyph is a structural postfix operator, not a prefix unary op.
/// `call` preserves the forward expression as parsed (semantic analysis must
/// require it to resolve to an eligible differentiable forward call); `selectors`
/// preserves the ordered request list, empty for the bare `∇` form. The bracket
/// list is consumed as part of the gradient suffix before the ordinary postfix
/// loop resumes, so later postfix operations apply to the gradient result.
#[derive(Debug, Serialize)]
pub struct GradientExpr {
    /// Forward expression to be checked as an eligible differentiable call.
    pub call: Box<Expr>,
    /// Requested gradient places in order; empty for a bare gradient suffix.
    pub selectors: Vec<Expr>,
}

/// One optional postfix step; chaining nests expression nodes rather than flattening steps.
#[derive(Debug, Serialize)]
pub struct OptionalChainExpr {
    /// Receiver expression to which this postfix operation applies.
    pub object: Box<Expr>,
    /// Single postfix step following the receiver.
    pub chain: OptionalChainKind,
}

/// Postfix operation guarded by optional-value presence.
#[derive(Debug, Serialize)]
pub enum OptionalChainKind {
    /// Named-member postfix step.
    Member(Ident),
    /// Computed-index postfix step.
    Index(Box<Expr>),
    /// Call postfix step; arguments retain order and may be empty.
    Call(Vec<Argument>),
}

/// One asserted-non-null postfix step; the assertion is syntax, not a static proof.
#[derive(Debug, Serialize)]
pub struct NonNullExpr {
    /// Receiver expression to which this postfix operation applies.
    pub object: Box<Expr>,
    /// Single postfix step following the receiver.
    pub chain: NonNullKind,
}

/// Postfix operation following a non-null assertion.
#[derive(Debug, Serialize)]
pub enum NonNullKind {
    /// Named-member postfix step.
    Member(Ident),
    /// Computed-index postfix step.
    Index(Box<Expr>),
    /// Call postfix step; arguments retain order and may be empty.
    Call(Vec<Argument>),
}

/// A right-associated assignment with preserved conversion, copy, and recovery syntax.
#[derive(Debug, Serialize)]
pub struct AssignExpr {
    /// Parsed operator identity; operand compatibility is checked later.
    pub op: AssignOp,
    /// Destination expression; assignable-place validity is checked later.
    pub target: Box<Expr>,
    /// Right-hand side before optional copying or destination-directed conversion.
    pub value: Box<Expr>,
    /// Value-side `copy` marker written before the right side
    /// (`b ← copy c`): the stored value is a deep duplicate of `c`. Only
    /// `TypeMode::Copy` is recorded here; a declaration initializer's marker
    /// lands on the declared type's mode instead.
    pub value_marker: Option<TypeMode>,
    /// `⊥ fallback` inline recovery, legal only on `↤` and `↞`.
    /// The parser attaches the recovery to the nearest conversion assignment in a
    /// right-associated chain; the operator and recovery travel through the
    /// syntax tree so no erasure happens before the destination type is known.
    pub recovery: Option<Box<Expr>>,
    /// `via HINT` rounding/codegen hint, legal only on `↤` and `↞`, and written before
    /// the `⊥` default (`a ↤ x via trunc ⊥ 0`). It is the same hint a
    /// `↦ T via HINT` conversion carries, with `T` the assigned cell's type.
    pub via: Option<PolicyClause>,
}

/// Assignment route, kept distinct until destination type and place facts are available.
#[derive(Debug, Clone, Copy, Serialize)]
pub enum AssignOp {
    /// Ordinary assignment `←`.
    Assign,
    /// Conversion-directed assignment `↤` (U+21A4): evaluate the right side,
    /// convert it to the statically known type of the left place through the
    /// `↦` route, then assign. Never normalized into [`AssignOp::Assign`].
    ConversionAssign,
    /// Shaped conversion-directed assignment `↞`, carrying the glyph span.
    ShapedConversionAssign(Span),
}

/// A postfix `∷` type ascription/conversion request, distinct from runtime `↦` syntax.
#[derive(Debug, Serialize)]
pub struct AscribeExpr {
    /// Operand expression retained for later lowering and checking.
    pub expr: Box<Expr>,
    /// Written destination/ascribed type; no resolved target type is stored.
    pub ty: TypeExpr,
}

/// Tagged-variant construction with named payload initializers and optional union ascription.
#[derive(Debug, Serialize)]
pub struct VariantExpr {
    /// Qualified variant path: `[Bonum]` for same-module construction, or
    /// `[pkg, Bonum]` when the variant is reached through an owning union or
    /// an import alias (`finge pkg.Bonum { … }`). The terminal segment names
    /// the variant; a prefix segment names the union (same-module or imported).
    pub variant: Vec<Ident>,
    /// Named payload initializers in source order; empty for no supplied fields.
    pub fields: Vec<VariantFieldInit>,
    /// Optional `∷` ascription, accepting a full type annotation, including
    /// qualified imported unions (`∷ pkg.Exitus`). `None` when not written.
    pub cast: Option<TypeExpr>,
}

/// Field-initializer operator in runtime struct, record, and variant construction literals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum FieldInitOp {
    /// Legacy `=` separator (temporarily accepted until Phase 2 migration completes).
    LegacyEq,
    /// Canonical runtime store arrow `←`.
    Assign,
    /// Conversion-directed field store arrow `↤` (with optional `via` / `⊥` tails).
    ConversionAssign,
}

/// One named variant payload initializer.
#[derive(Debug, Serialize)]
pub struct VariantFieldInit {
    /// Unresolved name of the variant payload field being initialized.
    pub name: Ident,
    /// Authored field initializer operator (`←`, `↤`, or legacy `=`).
    pub op: FieldInitOp,
    /// Authored value expression, not a constant-folded or typechecked result.
    pub value: Box<Expr>,
    /// Optional `via` policy hint on `↤` conversion-directed initialization.
    pub via: Option<PolicyClause>,
    /// Optional `⊥` inline recovery default on `↤` conversion-directed initialization.
    pub recovery: Option<Box<Expr>>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// A closure signature and body before capture analysis or type inference.
#[derive(Debug, Serialize)]
pub struct ClosureExpr {
    /// Value parameters in declaration order; empty for a zero-parameter signature.
    pub params: Vec<ClosureParam>,
    /// Capturing modifier (`captura` / `capture`).
    pub is_capturing: bool,
    /// Effect-free modifier (`purus` / `pure`).
    pub is_pure: bool,
    /// Author-enforced read-only modifier (`immutata` / `readonly`).
    pub is_readonly: bool,
    /// Allocation-free modifier (`generis` / `static`).
    pub is_static: bool,
    /// Written success-result type, or `None` when omitted; inference/defaulting is semantic
    /// policy.
    pub ret: Option<TypeExpr>,
    /// Written alternate-exit type, or `None` when no error type was declared.
    pub err: Option<TypeExpr>,
    /// Authored body; execution and body legality are handled after parsing.
    pub body: ClosureBody,
}

/// One explicitly typed closure-parameter slot.
#[derive(Debug, Serialize)]
pub struct ClosureParam {
    /// Written closure parameter type.
    pub ty: TypeExpr,
    /// Declared name, unresolved and scoped by the enclosing declaration.
    pub name: Ident,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// Closure result body form, retaining expression versus block/scoped-block syntax.
#[derive(Debug, Serialize)]
pub enum ClosureBody {
    /// Expression result body.
    Expr(Box<Expr>),
    /// Ordinary braced closure body.
    Block(BlockStmt),
    /// Single statement introduced by `then`.
    Then(BlockStmt),
    /// Scoped `fac` body with its own modifier and optional control clauses.
    Do(DoStmt),
}

/// A stream-yield expression; callable-posture legality is checked later.
#[derive(Debug, Serialize)]
pub struct YieldExpr {
    /// Operand expression retained for later lowering and checking.
    pub expr: Box<Expr>,
}

/// An ordered array/shape literal whose elements may include spread or inference syntax.
#[derive(Debug, Serialize)]
pub struct ArrayExpr {
    /// Literal entries in order; empty for an empty array/shape.
    pub elements: Vec<ArrayElement>,
}

/// One value, spread source, or shape-inference hole in an array literal.
#[derive(Debug, Serialize)]
pub enum ArrayElement {
    /// One ordinary element expression.
    Expr {
        marker: Option<TypeMode>,
        expr: Box<Expr>,
    },
    /// A spread source whose elements are expanded later.
    Spread {
        marker: Option<TypeMode>,
        expr: Box<Expr>,
    },
    /// Inference hole written as `_` in an expression shape list. Ordinary
    /// expression `_` keeps its existing name/placeholder rules.
    Infer(Span),
}

/// An object/construction field list, not the constant [`JsonValue`] object representation.
#[derive(Debug, Serialize)]
pub struct ObjectExpr {
    /// Field entries in source order; empty for an empty field list.
    pub fields: Vec<ObjectField>,
}

/// One construction field, shorthand entry, or copy-with-changes source.
///
/// `key` carries a spread source itself; such an entry does not need `value`.
#[derive(Debug, Serialize)]
pub struct ObjectField {
    /// Named/computed key or a trailing copy-source carrier.
    pub key: ObjectKey,
    /// Authored field initializer operator (`←`, `↤`, or legacy `=`), or `None` for shorthand/spread.
    pub op: Option<FieldInitOp>,
    /// Explicit field expression, or `None` for shorthand and copy-source entries.
    pub value: Option<Box<Expr>>, // None for shorthand
    /// Optional `via` policy hint on `↤` conversion-directed initialization.
    pub via: Option<PolicyClause>,
    /// Optional `⊥` inline recovery default on `↤` conversion-directed initialization.
    pub recovery: Option<Box<Expr>>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// A construction key or the special trailing source for copy-with-changes syntax.
#[derive(Debug, Serialize)]
pub enum ObjectKey {
    /// Bare field-name key, also used for shorthand entries.
    Ident(Ident),
    /// String-literal key in the associated interner.
    String(Symbol),
    /// Expression-computed key.
    Computed(Box<Expr>),
    /// Copy-with-changes source (`Genus { … } ex source`):
    /// every field the braces omit is copied from this value. Only the
    /// construction-literal `ex` suffix produces it, as the last field.
    Spread(Box<Expr>),
}

/// A range value with authored endpoint convention and optional step.
#[derive(Debug, Serialize)]
pub struct RangeExpr {
    /// Written lower/start endpoint expression.
    pub start: Box<Expr>,
    /// Whether the start was synthesized as zero from a range word.
    pub implied_start: bool,
    /// Whether an implied-zero head walks downward.
    pub descending: bool,
    /// Written upper/end endpoint expression.
    pub end: Box<Expr>,
    /// Explicit step expression, or `None` when omitted; defaulting belongs to lowering.
    pub step: Option<Box<Expr>>,
    /// Whether the written end is excluded or included.
    pub kind: RangeKind,
}

/// Upper-end convention shared by value ranges and generic range arguments.
#[derive(Debug, Clone, Copy, Serialize)]
pub enum RangeKind {
    /// Exclude the end (`‥` or `ante`).
    Exclusive, // ‥ or ante
    /// Include the end (`…` or `usque`).
    Inclusive, // … or usque
}

/// The ten conversion policy words after `via`; surface spellings belong to the active locale pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum ConversionPolicy {
    /// Little-endian byte order (`le`).
    Le,
    /// Big-endian byte order (`be`).
    Be,
    /// Hexadecimal radix (`hex`).
    Hex,
    /// Binary radix (`bin`).
    Bin,
    /// Octal radix (`oct`).
    Oct,
    /// Unicode scalar value / code point (`code`).
    Code,
    /// Round toward negative infinity (`floor`).
    Floor,
    /// Round toward positive infinity (`ceil`).
    Ceil,
    /// Round toward zero (`trunc`).
    Trunc,
    /// Round to nearest, ties to even (`half_even`).
    HalfEven,
}

impl ConversionPolicy {
    /// Complete closed set of conversion policy words in bit-index order.
    pub const ALL: [Self; 10] = [
        Self::Le,
        Self::Be,
        Self::Hex,
        Self::Bin,
        Self::Oct,
        Self::Code,
        Self::Floor,
        Self::Ceil,
        Self::Trunc,
        Self::HalfEven,
    ];

    /// Single-bit mask identifying this policy word in a per-expression verdict bitset.
    #[must_use]
    pub const fn bit(self) -> u16 {
        match self {
            Self::Le => 1 << 0,
            Self::Be => 1 << 1,
            Self::Hex => 1 << 2,
            Self::Bin => 1 << 3,
            Self::Oct => 1 << 4,
            Self::Code => 1 << 5,
            Self::Floor => 1 << 6,
            Self::Ceil => 1 << 7,
            Self::Trunc => 1 << 8,
            Self::HalfEven => 1 << 9,
        }
    }

    /// Typed canonical keyword identity for this conversion policy.
    #[must_use]
    pub const fn keyword_id(self) -> radix_lexer::KeywordId {
        match self {
            Self::Le => radix_lexer::KeywordId::Le,
            Self::Be => radix_lexer::KeywordId::Be,
            Self::Hex => radix_lexer::KeywordId::Hex,
            Self::Bin => radix_lexer::KeywordId::Bin,
            Self::Oct => radix_lexer::KeywordId::Oct,
            Self::Code => radix_lexer::KeywordId::Code,
            Self::Floor => radix_lexer::KeywordId::Floor,
            Self::Ceil => radix_lexer::KeywordId::Ceil,
            Self::Trunc => radix_lexer::KeywordId::Trunc,
            Self::HalfEven => radix_lexer::KeywordId::HalfEven,
        }
    }

    /// Map a typed canonical keyword identity to its conversion policy variant.
    #[must_use]
    pub const fn from_keyword_id(id: radix_lexer::KeywordId) -> Option<Self> {
        match id {
            radix_lexer::KeywordId::Le => Some(Self::Le),
            radix_lexer::KeywordId::Be => Some(Self::Be),
            radix_lexer::KeywordId::Hex => Some(Self::Hex),
            radix_lexer::KeywordId::Bin => Some(Self::Bin),
            radix_lexer::KeywordId::Oct => Some(Self::Oct),
            radix_lexer::KeywordId::Code => Some(Self::Code),
            radix_lexer::KeywordId::Floor => Some(Self::Floor),
            radix_lexer::KeywordId::Ceil => Some(Self::Ceil),
            radix_lexer::KeywordId::Trunc => Some(Self::Trunc),
            radix_lexer::KeywordId::HalfEven => Some(Self::HalfEven),
            _ => None,
        }
    }

    /// Canonical keyword-pack key for this conversion policy.
    #[must_use]
    pub const fn keyword_key(self) -> &'static str {
        self.keyword_id().canonical_key()
    }

    /// Map a canonical keyword-pack key to its typed policy variant.
    #[must_use]
    pub fn from_key(key: &str) -> Option<Self> {
        radix_lexer::KeywordId::from_canonical_key(key).and_then(Self::from_keyword_id)
    }

    /// Whether this policy selects a float/decimal-to-integer rounding mode.
    #[must_use]
    pub const fn is_rounding(self) -> bool {
        matches!(
            self,
            Self::Floor | Self::Ceil | Self::Trunc | Self::HalfEven
        )
    }
}

/// A `via` conversion policy clause (`x ↦ u32 via hex`, `a ↤ x via trunc`).
///
/// `word` preserves the authored identifier and span for diagnostics, while
/// `policy` records the pack-claimed policy identity when the active locale
/// pack recognizes `word` as a conversion policy keyword.
#[derive(Debug, Serialize)]
pub struct PolicyClause {
    /// Authored word after `via`, with its source span.
    pub word: Ident,
    /// Claimed policy identity under the active locale pack, or `None` if unrecognized.
    pub policy: Option<ConversionPolicy>,
}

/// Runtime conversion or clamp request with optional policy hint and failure fallback.
#[derive(Debug, Serialize)]
pub struct ConversionExpr {
    /// Operand expression retained for later lowering and checking.
    pub expr: Box<Expr>,
    /// Written target type or clamp-range expression.
    pub target: ConversionTarget,
    /// Optional `via` hint (`x ↦ u32 via hex`), absent when not written.
    /// The clause selects conversion policy; it is not part of the target type.
    pub via: Option<PolicyClause>,
    /// Inline `⊥` fallback expression, or `None` when no fallback was written.
    pub recovery: Option<Box<Expr>>,
}

/// A shaped elementwise conversion, retained separately from scalar conversions.
///
/// Its target is always a type, never a scalar conversion's interval target.
/// Parsing does not imply execution support.
#[derive(Debug, Serialize)]
pub struct ShapedConversionExpr {
    /// Span of the `↠` glyph alone.
    pub operator_span: Span,
    /// Aggregate operand retained for later checking.
    pub expr: Box<Expr>,
    /// Written scalar target element type.
    pub target: TypeExpr,
    /// Optional authored conversion policy.
    pub via: Option<PolicyClause>,
    /// Optional inline fallback expression.
    pub recovery: Option<Box<Expr>>,
}

/// A conversion tail on an `itera` head binder (`let j ↦ f32`).
///
/// Same clauses as [`ConversioExpr`] minus the operand, which the head supplies
/// as the hidden binder. Meaning and checking are the ordinary `↦` conversion.
#[derive(Debug, Serialize)]
pub struct ConversionTail {
    /// Written target type.
    pub target: ConversionTarget,
    /// Optional `via` hint (`j ↦ u32 via hex`), absent when not written.
    pub via: Option<PolicyClause>,
    /// Inline `⊥` fallback expression, or `None` when no fallback was written.
    pub recovery: Option<Box<Expr>>,
    /// Source byte span covering the tail from its `↦` to the last written token.
    pub span: Span,
}

/// Target of a conversio expression.
#[derive(Debug, Serialize)]
pub enum ConversionTarget {
    /// Runtime conversion to a declared type (`↦ numerus`, `↦ lista<T>`, …).
    Explicit(TypeExpr),
}

/// An interpolated script/template invocation preserving its builtin spelling.
#[derive(Debug, Serialize)]
pub struct FormatCallExpr {
    /// Surface spelling that claimed the builtin (`scriptum` or a pack alias).
    pub symbol: Symbol,
    /// Template string payload in the associated interner.
    pub template: Symbol,
    /// Argument expressions in source order; empty for a zero-argument form.
    pub args: Vec<Expr>,
}

/// An input request as syntax only; constructing this node does not read input.
#[derive(Debug, Serialize)]
pub struct ReadExpr {
    /// Surface spelling that claimed the builtin (`lege`/`lineam` or a pack alias).
    pub symbol: Symbol,
    /// `lineam` marker for line-oriented input.
    pub is_line: bool,
    /// Trivia between the input head and its optional line marker.
    pub line_leading_trivia: Vec<Trivia>,

    /// Source byte span covering this construct.
    pub span: Span,
}

/// Expression-form route invocation (`ad` / `call`) or channel open (`aperi` / `open`).
#[derive(Debug, Serialize)]
pub struct RouteExpr {
    /// Whether this expression was authored with `aperi` (`open`) to obtain the raw `sermo` handle.
    pub is_open: bool,
    /// Authored route literal payload; no request has been opened.
    pub path: Symbol,
    /// Optional opener expression lowered to Request `data` as `valor`.
    pub opener: Option<Box<Expr>>,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// `praefixum { … }`: a constant's build-time initializer body.
///
/// Semantic lowering requires this as the whole compile-time initializer.
/// Build-time evaluation, not AST construction, executes its return-producing body.
#[derive(Debug, Serialize)]
pub struct ComptimeExpr {
    /// Authored body; execution and body legality are handled after parsing.
    pub body: BlockStmt,
}

/// Build-time file embed: `insere "path"`.
///
/// The parser records the authored string and does not read the file. The
/// driver resolves package-relative paths and supplies file bytes or rejections
/// before semantic analysis. Lowering enforces compile-time initializer
/// placement; `insere_fold` replaces the embed from those supplied bytes after
/// typechecking, while presentation retains the path.
#[derive(Debug, Serialize)]
pub struct EmbedExpr {
    /// Authored file-path string payload, not a loaded file or canonicalized path.
    pub path: Symbol,
    /// Span of the path literal for embed diagnostics.
    pub path_span: Span,
}

/// Runtime variant check: `expr est <type>` / `expr non est <type>`.
///
/// Produced by the parser when `est` is followed by a type expression. When
/// `est` is followed by a value expression, the parser keeps the legacy
/// `Binary(Is, ...)` shape (value equality synonym).
#[derive(Debug, Serialize)]
pub struct TypeCheckExpr {
    /// `verum` for `⊨` / `est`, `falsum` for `⊭` / `non est`.
    pub positive: bool,
    /// Whether authored with the universal `⊨` / `⊭` glyphs rather than legacy `est` / `non est`.
    pub used_glyph: bool,
    /// Operand expression retained for later lowering and checking.
    pub expr: Box<Expr>,
    /// Written type predicate; variant/type resolution is deferred.
    pub ty: TypeExpr,
}

// =============================================================================
// Types
// =============================================================================

/// One source-preserving generic application argument.
///
/// A bare identifier stays `Name` until the callee's declaration metadata is
/// available. Natural literals, shape tuples, and index holes use `Size`;
/// ordinary type syntax and explicit type holes use `Type` so the shipped
/// marker-hole surface remains distinct from compile-time indices.
#[derive(Debug, Clone, Serialize)]
pub enum GenericArgExpr {
    /// Written type syntax, including explicit type holes.
    Type(TypeExpr),
    /// Natural/index/shape syntax, including index inference holes.
    Size(ShapeExpr),
    /// Explicit compile-time policy argument (`via sum`, `via V`).
    Policy {
        /// Policy name or enclosing policy parameter name.
        name: Ident,
        /// Span covering both the `via` keyword and policy name.
        span: Span,
    },
    /// Policy inference hole (`via _`), solved from context or refused.
    PolicyInfer {
        /// Span covering both the `via` keyword and the `_` hole.
        span: Span,
    },
    /// Unclassified bare name; the callee's generic sort decides its meaning.
    Name(Ident),
    /// A range after the width of a store policy (`saturating<u32, 0‥8>`): the
    /// refinement the store applies inside the explicit width. It is its own
    /// slot, not a type or a size, so `0‥W` stays unambiguous beside both.
    Range(RangeArgExpr),
}

impl GenericArgExpr {
    /// A bare, unmodified name or qualified path, before kind resolution.
    #[must_use]
    pub fn bare_path(&self) -> Option<&[Ident]> {
        match self {
            Self::Name(name) => Some(std::slice::from_ref(name)),
            Self::Type(ty) if ty.mode.is_none() && !ty.nullable && ty.iuncta_label.is_none() => {
                match &ty.kind {
                    TypeExprKind::Named(name, args) if args.is_empty() => {
                        Some(std::slice::from_ref(name))
                    }
                    TypeExprKind::Qualified(path, args) if args.is_empty() => Some(path),
                    _ => None,
                }
            }
            _ => None,
        }
    }
}

/// The range argument of a ranged store policy (`lo‥hi` or `lo…hi`).
///
/// Both ends are always written. `∞` and `-∞` mean no bound on that side.
#[derive(Debug, Clone, Serialize)]
pub struct RangeArgExpr {
    /// Written lower bound, including an explicit unbounded/name form.
    pub lo: RangeBoundExpr,
    /// Written upper bound, including an explicit unbounded/name form.
    pub hi: RangeBoundExpr,
    /// Whether the upper bound is excluded or included.
    pub kind: RangeKind,
    /// The range was written after the `size` marker (`list<T, size 1…8>`):
    /// it bounds a count, not a value. A bare range bounds a value
    /// (`trapping<u8, 0…255>`), so a list refuses it by name.
    pub sized: bool,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// One written end of a [`RangeArgExpr`].
#[derive(Debug, Clone, Serialize)]
pub enum RangeBoundExpr {
    /// Integer literal, optionally negated: `8`, `-2`. `value` includes the sign;
    /// `span` covers the written bound.
    Literal { value: i128, span: Span },
    /// Float literal, optionally negated: `0.0`, `-1.5`. `value` includes the
    /// sign; `text` is the authored literal including any leading `-` and
    /// `span` covers the written bound.
    Float {
        /// Signed value of the written literal.
        value: f64,
        /// Authored literal text, including a leading `-`.
        text: Symbol,
        /// Source byte span covering the written bound.
        span: Span,
    },
    /// `∞` or `-∞`: no bound on this side. `negative` retains the written sign
    /// and `span` covers that spelling; it is not a finite numeric sentinel.
    Unbounded { negative: bool, span: Span },
    /// A name (`W`), optionally spelled as a size lift (`size W`). The identifier
    /// remains unresolved here; semantic analysis determines whether it denotes an
    /// admissible size witness or a value name that must be refused.
    Name {
        /// Unresolved bound identifier.
        name: Ident,
        /// Whether the `size` lift marker was explicitly written.
        lifted: bool,
        /// Span of the complete written name bound.
        span: Span,
    },
    /// A size name adjusted by an integer literal (`A + 1`, `A - 1`).
    /// This preserves the affine shape for semantic resolution; it is not a
    /// general expression and does not imply that the name is a valid size witness.
    Affine {
        /// Unresolved size-name identifier.
        name: Ident,
        /// Whether the `size` lift marker was explicitly written.
        lifted: bool,
        /// Signed integer adjustment applied to the name.
        offset: i128,
        /// Span of the complete written term.
        span: Span,
    },
}

impl RangeBoundExpr {
    /// Source span of the written bound.
    #[must_use]
    pub fn span(&self) -> Span {
        match self {
            Self::Literal { span, .. }
            | Self::Float { span, .. }
            | Self::Unbounded { span, .. }
            | Self::Name { span, .. }
            | Self::Affine { span, .. } => *span,
        }
    }
}

/// Authored compression level of one type-expr node.
///
/// Transient syntax fact captured during parsing and consumed by semantic
/// lowering to build authored-form presentation records. Level meaning is
/// interpreted per semantic constructor: `LONG` is the ordinary explicit head;
/// `SHORT` is the bare width (`u32`) or width-prefixed (`lu32`, `tf32[2, 2]`)
/// form where the constructor supports one. Compression never propagates: a
/// parent and each child carry their own level.
///
/// The public tuple payload is the form tag used by the associated constants.
/// It is not a numeric width or nesting depth. Construction does not reject
/// unknown tags; use the associated constants when building syntax. Presentation
/// behavior for other tags is not verified here; the consumers to inspect are
/// `radix-semantic/src/lower/types.rs` and `radix-hir-faber/src/types.rs`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TypeFormLevel(pub u8);

impl TypeFormLevel {
    /// Ordinary explicit head (`lista<numerus<u32>>`, `tensor<f32, [2, 2]>`).
    pub const LONG: Self = Self(0);
    /// Bare-width or width-prefixed compression (`u32`, `lu32`, `tf32[2, 2]`).
    pub const SHORT: Self = Self(1);
    /// Explicit default-policy head (`trapping<u8>`, la `exactus<u8>`): the
    /// author spelled out the policy word that the bare marker (`u8`) implies.
    /// The type is identical either way; the level only keeps the spelling.
    pub const POLICY: Self = Self(2);
    /// Explicit `wrapping<inf>` / la `modulus<inf>` head. The type is bare `inf`
    /// (nothing to wrap), so presentation alone keeps the authored policy word.
    pub const WRAPPING_INF: Self = Self(3);
    /// Explicit `saturating<inf>` / la `saturatus<inf>` head (see [`Self::WRAPPING_INF`]).
    pub const SATURATING_INF: Self = Self(4);
    /// The type slot of a bare `{ field = value }` literal was left out
    /// (implied hole with a default).
    ///
    /// Distinct from an explicit hole (`_ { field = value }`, form [`Self::LONG`]):
    /// the bare form defaults to a record shaped by its fields, while an
    /// explicit hole has no default and fails closed without an expected type.
    pub const BARE_LITERAL: Self = Self(5);
    /// Ranged policy type whose width was authored as `int` / `numerus` rather
    /// than `i64` (`trapping<int, lo ‥ hi>`, `wrapping<int, lo ‥ hi>`,
    /// `saturating<int, lo ‥ hi>`). Semantically identical to `i64`; presentation
    /// alone keeps the `int` / `numerus` spelling.
    pub const RANGED_INT_WIDTH: Self = Self(6);
    /// Short-form word shorthand (`w1`..`w32`). Semantically identical to
    /// `bits[32 * N]`; presentation alone keeps the `wN` spelling.
    pub const WORDS_SHORT: Self = Self(7);
    /// Bracketed multi-word spelling (`words[N]`, la `verba[N]`). Semantically
    /// identical to `bits[32 * N]`; presentation alone keeps the `words[N]` spelling.
    pub const WORDS_LONG: Self = Self(8);
    /// Bracketed signed or unsigned integer width.
    pub const PARAM_INT: Self = Self(9);
}

/// Written type syntax with access intent and local authored-form metadata.
///
/// This is not a resolved semantic type or arena ID. A missing outer annotation
/// uses `Option::None`; a written `_` is instead [`TypeExprKind::Infer`].
#[derive(Debug, Clone, Serialize)]
pub struct TypeExpr {
    /// Legacy `si` nullability marker.
    ///
    /// This field remains explicit for migration safety, but new nullable value
    /// types are represented as [`TypeExprKind::Union`] with `nihil` as a
    /// member.
    pub nullable: bool,

    /// Access-discipline marker from `de`/`in`/`own`/`copy`, if written in type position.
    pub mode: Option<TypeMode>,

    /// Parsed shape; it does not certify semantic validity.
    pub kind: TypeExprKind,
    /// Typed compiler-owned built-in type head classified at parse time for
    /// [`TypeExprKind::Named`] heads, or `None` for user-defined and non-named types.
    ///
    /// Semantic resolution still consults the retained identifier for lexical
    /// shadowing and user-defined declarations before falling back to this head.
    pub builtin_head: Option<crate::SyntaxBuiltinTypeHead>,
    /// Source byte span covering this construct.
    pub span: Span,

    /// Authored compression level of this node. See [`TypeFormLevel`].
    pub form: TypeFormLevel,

    /// Optional contextual aggregate label at this type-argument position.
    ///
    /// `iuncta` and `ratio` lists use the same carrier, while `None` denotes an
    /// unlabeled slot. Identity consumers read `kind` only; labels are a
    /// checker-side alias layer populated from this field.
    pub iuncta_label: Option<Ident>,
}

/// Access-discipline marker written in type position.
///
/// This is syntax-level intent. Later phases decide whether the selected target
/// or semantic context supports the mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum TypeMode {
    /// `de` / `ref`: shared reference-like mode.
    Ref,

    /// `in` / `mut`: mutable reference-like mode.
    Mut,

    /// `own` / `penes`: exclusive value; transfer moves.
    Own,

    /// `copy` / `exemplum`: duplicate-then-own at acquisition.
    Copy,
}

/// Type-level tensor shape (Figura) in `tensor<T, Figura>`.
#[derive(Debug, Clone, Serialize)]
pub enum ShapeExpr {
    /// Inference hole: `_`.
    Infer,
    /// Compile-time natural literal (including `0`).
    Literal(u64),
    /// Index variable (`magnitudo N` or repetition in `[N, M]`).
    Var(Ident),
    /// Associated size projection in an extent.
    Proj {
        base: Ident,
        member: Ident,
        span: Span,
        symbol: radix_lexer::Symbol,
    },
    /// Add a natural constant to an index term (`N + 1`).
    Add(Box<ShapeExpr>, u64),
    /// Subtract a natural constant from an index term (`N - 1`).
    Subtract(Box<ShapeExpr>, u64),
    /// Add two index terms (`S + E`, `S + E + M`).
    AddExpr(Box<ShapeExpr>, Box<ShapeExpr>),
    /// Subtract two index terms (`W - S`).
    SubtractExpr(Box<ShapeExpr>, Box<ShapeExpr>),
    /// Divide an index term exactly by a positive natural constant (`D / 2`).
    Divide(Box<ShapeExpr>, u64),
    /// Spelled size lift in an extent position: `size <primary>` (la
    /// `magnitudo <primary>`). The lift is a store, so its value is checked
    /// at that extent by semantic analysis.
    Lift(Box<LiftExtent>),
    /// Rank-n shape `[d0, d1, …]`; empty tuple is rank-0 `[]`.
    Tuple(Vec<ShapeExpr>),
    /// Inclusive/exclusive literal length range used as one tensor shape slot.
    Range(RangeArgExpr),
}

/// Primary payload of a spelled size lift extent (`size <primary>`).
#[derive(Debug, Clone, Serialize)]
pub enum LiftExtent {
    /// Capacity inference hole: `size _`.
    Infer,
    /// Natural literal: `size 3` folds statically.
    Literal(u64),
    /// Value or size name: `size n`.
    Name(Ident),
    /// Associated size projection: `size M.D`.
    Proj {
        base: Ident,
        member: Ident,
        span: Span,
        symbol: radix_lexer::Symbol,
    },
    /// Negative integer literal: `size -1`. Rejected at resolve
    /// (`size_lift_negative`), like the size-declaration lift store. `value` is
    /// the unsigned magnitude and `span` covers the negative written extent.
    Negative { value: u64, span: Span },
    /// Parenthesized figura term: `size (H + 1)`.
    Paren(Box<ShapeExpr>),
    /// Whole shape: `size [4]`, `size [2, 3]` (empty is rank-0 `[]`). Each
    /// dimension is a figura term; the call-argument position this form
    /// serves admits natural-literal dimensions only.
    Shape(Vec<ShapeExpr>),
}

/// Syntactic variants inside [`TypeExpr`].
///
/// This enum is deliberately not the compiler's checked type model. It preserves
/// source spelling such as `_`, generic application, collection syntax, function
/// types, and inline unions so type checking can report errors against the
/// syntax the user wrote.
#[derive(Debug, Clone, Serialize)]
pub enum TypeExprKind {
    /// Inference hole: `_`.
    Infer,
    /// Union-shaped inference hole: a standalone `∪` in type position. The
    /// hole consumes the whole type expression; it is distinct from `Infer`
    /// (monomorphic hole) and from `Union` (explicit member list).
    UnionHole,
    /// Field-list hole: `*` as the sole argument of `record<...>` (la
    /// `ratio<*>`). It stands for the whole field list, solved from the
    /// shape. The whole `record<*>` spelling is this one node; it has no
    /// `Named` wrapper.
    FieldListHole,
    /// Unresolved type head and ordered generic arguments; empty arguments mean none were
    /// written.
    Named(Ident, Vec<GenericArgExpr>),
    /// Qualified named type: `namespace.Type`.
    Qualified(Vec<Ident>, Vec<GenericArgExpr>),
    /// Indexed tensor: `tensor<T, Figura>`.
    Tensor(Box<TypeExpr>, ShapeExpr),
    /// Indexed sparse tensor: `sparsa<T, Figura>`.
    Sparse(Box<TypeExpr>, ShapeExpr),
    /// Register-class vector: `vector<T, size N>`.
    Vector(Box<TypeExpr>, ShapeExpr),
    /// Register-class matrix: `matrix<T, [R, C]>`.
    Matrix(Box<TypeExpr>, ShapeExpr),
    /// Storage atomic cell: `atomic<T>`.
    Atomic(Box<TypeExpr>),
    /// Two-channel promise: `promissum<T ⇥ E>`.
    PromiseFailable(Box<TypeExpr>, Box<TypeExpr>),
    /// Asynchronous sequence carrier with an optional alternate channel.
    AsyncCursor(Box<TypeExpr>, Option<Box<TypeExpr>>),
    /// Written function type with normal and optional error results.
    Func(FuncTypeExpr),
    /// Inline union: `T ∪ U` (including `T ∪ nihil` for nullables).
    Union(Vec<TypeExpr>),
    /// Inline intersection: `T ∩ U`. Binds tighter than `∪`; nested
    /// intersection members are flattened at parse time like unions.
    Intersection(Vec<TypeExpr>),
    /// Parameterized integer with a signedness and a written width.
    ParamInt {
        /// Whether the integer is signed.
        signed: bool,
        /// Written width expression.
        width: Box<ShapeExpr>,
    },
    /// Parameterized binary float: `float[E, M]` (`sign: None`) or `float[S, E, M]`.
    ParamFloat {
        /// Optional sign bit count (`0` or `1` or symbolic `size` extent); `None` means `1`.
        sign: Option<Box<ShapeExpr>>,
        /// Exponent bit count `E`.
        exp: Box<ShapeExpr>,
        /// Mantissa (fraction) bit count `M`.
        mant: Box<ShapeExpr>,
    },
    /// Parameterized raw bits: `bits[W]` with a static width expression in `1..=64`.
    ParamBits {
        /// Written width expression.
        width: Box<ShapeExpr>,
    },
    /// Parameterized fixed-point decimal: `decimal[S]` (`width: None`) or `decimal[W, S]`.
    ParamDecimal {
        /// Optional carrier bit width `W` (`2..=64` or symbolic `size` extent); `None` means `64`.
        width: Option<Box<ShapeExpr>>,
        /// Decimal scale `S` (`0..=18`, `10^S <= 2^(W - 1) - 1`, or symbolic `size` extent).
        scale: Box<ShapeExpr>,
    },
    /// Parameterized multi-word raw bits: `words[N]` (la `verba[N]`), unified with `bits[32 * N]`.
    ParamWords {
        /// Static word-count expression (`1..=2047` or symbolic `size` extent).
        count: Box<ShapeExpr>,
    },
    /// Parameterized 4 KiB page-aligned buffer: `pages[N]` (la `paginae[N]`).
    ParamPages {
        /// Static page-count expression (`1..=65535` or symbolic `size` extent).
        count: Box<ShapeExpr>,
    },
    /// Typed point in a computational space: `punctum<S>` (en `point<S>`).
    Point(Box<SpaceExpr>),
    /// A domain-indexed scalar field and its static storage layout.
    Field {
        /// Receiving domain.
        domain: Box<SpaceExpr>,
        /// Stored scalar type.
        element: Box<TypeExpr>,
        /// Static layout; compact is the default.
        layout: FieldLayout,
        /// Whether a layout was explicitly written.
        explicit_layout: bool,
    },
}

/// Static storage contract of a domain-indexed field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FieldLayout {
    /// Dense compact ordinals.
    Compact,
    /// Rectangular storage with a validity mask.
    Masked,
}

/// A written function type with ordered parameter types and separate success/error channels.
#[derive(Debug, Clone, Serialize)]
pub struct FuncTypeExpr {
    /// Parameter types in order; empty for a zero-parameter function type.
    pub params: Vec<TypeExpr>,
    /// Capturing modifier (`captura` / `capture`).
    pub is_capturing: bool,
    /// Effect-free modifier (`purus` / `pure`).
    pub is_pure: bool,
    /// Author-enforced read-only modifier (`immutata` / `readonly`).
    pub is_readonly: bool,
    /// Allocation-free modifier (`generis` / `static`).
    pub is_static: bool,
    /// Required written success-result type.
    pub ret: Box<TypeExpr>,
    /// Optional written error-channel type; `None` when no alternate-exit type is present.
    pub err: Option<Box<TypeExpr>>,
}

// =============================================================================
// Annotations
// =============================================================================

/// One source annotation with its full diagnostic span and structured or raw payload.
#[derive(Debug, Serialize)]
pub struct Annotation {
    /// Parsed shape; it does not certify semantic validity.
    pub kind: AnnotationKind,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// Annotation taxonomy preserved by the parser.
///
/// An annotation may describe target translation, CLI/package surfaces, access
/// control, async/cursor behavior, test selection, or raw metadata. Syntax keeps
/// those families distinct without deciding whether a specific declaration may
/// legally use them; that policy belongs to the consumer phase.
///
/// A family does not always select a dedicated variant: the current parser
/// keeps ordinary `futura`, `cursor`, and test-marker sugar in `Statement`, and
/// general record forms in `Braced`. Consumers must inspect those carriers too
/// rather than assuming the dedicated marker variants are exhaustive.
#[derive(Debug, Serialize)]
pub enum AnnotationKind {
    /// Raw family name and token payload for annotations without a dedicated parsed shape.
    Statement(AnnotationStmt),
    /// `@ radix typus T in textus lista<textus> ...`
    RadixTypeDomain(RadixTypeDomainAnnotation),
    /// `@ faber lane "air" / "mir" / "hir-direct"` (or legacy `@ radix lane`)
    RadixLane(RadixLaneAnnotation),
    /// `@ faber deprecated ...` (`la`: `@ faber obsoletum ...`)
    FaberDeprecated(FaberDeprecatedAnnotation),
    /// `@ faber allow(...)` / `warn(...)` / `deny(...)` (`la`: `permitte`/`mone`/`nega`)
    FaberDiagnostic(FaberDiagnosticAnnotation),
    /// `@ faber kernel { suffix = "..." }` — unlocalized kernel codegen directive.
    FaberKernel(FaberKernelAnnotation),
    /// `@ nucleum` — typed modifier data, not an untyped argument.
    Kernel(KernelAnnotation),
    /// `@ conversio` marker on a standalone function declaration. The ordered
    /// concrete `(source, destination)` pair is derived from the function
    /// signature during semantic enrollment; the marker carries no payload.
    Conversion,
    /// `@ ad '<route>'` — compiler-owned route handler registration on a
    /// top-level `functio` (en `@ answer '<route>'`). Legality (placement,
    /// handler shape, reserved routes) is semantic policy, not syntax.
    Route(RouteAnnotation),
    /// CLI program metadata.
    Cli(CliAnnotation),
    /// CLI command metadata.
    Command(CommandAnnotation),
    /// Named CLI option metadata.
    Option(OptionAnnotation),
    /// Positional CLI operand metadata.
    Operand(OperandAnnotation),
    /// Payload-free future/async annotation marker.
    Future,
    /// Payload-free cursor/stream annotation marker.
    Cursor,
    /// Payload-free tag annotation marker.
    Tag,
    /// Payload-free exclusive-test marker.
    Only,
    /// Payload-free skip marker.
    Skip,
    /// Payload-free measurement marker.
    Measure,
    /// Public visibility marker.
    Public,
    /// Protected visibility marker; legality depends on attachment context.
    Protected,
    /// Private visibility marker.
    Private,
    /// `@ interna` package-internal visibility annotation.
    Internal,
    /// `@ name { field = expr, … }`
    Braced(BracedAnnotation),
}

/// Unstructured annotation family plus raw argument tokens for a later consumer.
#[derive(Debug, Serialize)]
pub struct AnnotationStmt {
    /// Annotation family name. Parsing canonicalizes declared reader spellings
    /// to keyword identities while extension names retain their parsed spelling.
    pub name: Ident,

    /// Typed compiler-owned annotation family classified at parse time, or
    /// `None` for unknown or user-defined annotation contracts.
    pub family: Option<crate::AnnotationFamily>,

    /// Token payload preserved for the eventual consumer; empty for a bare marker.
    /// Symbols inside tokens use the same interner as the enclosing AST.
    pub args: Vec<Token>,
}

/// Structured type-parameter domain directive; names/types are still unresolved.
#[derive(Debug, Serialize)]
pub struct RadixTypeDomainAnnotation {
    /// Unresolved parameter to which the domain applies.
    pub param: Ident,
    /// Written allowed types in source order; semantic validation checks the domain.
    pub allowed: Vec<TypeExpr>,
}

/// Structured execution-lane directive carrying lane text, not an availability proof.
#[derive(Debug, Serialize)]
pub struct RadixLaneAnnotation {
    /// String-literal or bare-identifier lane text in the associated interner;
    /// semantic lane validation decides whether it names a supported lane.
    pub lane: Symbol,
}

/// Scoped diagnostic policy level in `@ faber allow(...)` / `warn(...)` / `deny(...)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum DiagnosticDirectiveLevel {
    /// Suppress matching soft diagnostics in scope (`en`: `allow`, `la`: `permitte`).
    Allow,
    /// Emit matching diagnostics as warnings in scope (`en`: `warn`, `la`: `mone`).
    Warn,
    /// Promote matching diagnostics to errors in scope (`en`: `deny`, `la`: `nega`).
    Deny,
}

impl DiagnosticDirectiveLevel {
    /// Canonical English label for diagnostics and roundtrip rendering.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Warn => "warn",
            Self::Deny => "deny",
        }
    }
}

/// One diagnostic code or named group inside `@ faber allow/warn/deny(...)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DiagnosticDirectiveTarget {
    /// Group slug (e.g., `deprecated`, `future-incompat`) or diagnostic code (e.g., `I0009`, `WARN001`).
    pub name: String,
    /// Source byte span of this target token(s).
    pub span: Span,
}

/// Parsed `@ faber allow/warn/deny(...)` scoped diagnostic directive.
#[derive(Debug, Clone, Serialize)]
pub struct FaberDiagnosticAnnotation {
    /// Selected policy level (`Allow`, `Warn`, or `Deny`).
    pub level: DiagnosticDirectiveLevel,
    /// Diagnostic groups or codes targeted by this directive.
    pub targets: Vec<DiagnosticDirectiveTarget>,
    /// Span of the directive word (`allow`/`warn`/`deny` or `permitte`/`mone`/`nega`).
    pub directive_span: Span,
}

/// Parsed `@ faber deprecated` (`la`: `@ faber obsoletum`) declaration deprecation metadata.
#[derive(Debug, Clone, Serialize)]
pub struct FaberDeprecatedAnnotation {
    /// Whether the annotation was written in braced form (`{ ... }`) vs bare/sugar form.
    pub braced: bool,
    /// Introduction version (`since` / `ex`).
    pub since: Option<Symbol>,
    /// Human explanation (`note` / `ratio`).
    pub note: Option<Symbol>,
    /// Suggested replacement (`replace` / `pro`).
    pub replace: Option<Symbol>,
    /// Target retirement edition name (`retired` / `finis`).
    pub retired: Option<Symbol>,
    /// Source span of `since` / `ex` when present.
    pub since_span: Option<Span>,
    /// Source span of `note` / `ratio` when present.
    pub note_span: Option<Span>,
    /// Source span of `replace` / `pro` when present.
    pub replace_span: Option<Span>,
    /// Source span of `retired` / `finis` when present.
    pub retired_span: Option<Span>,
    /// Recorded structural defect (reason text, offending span) for strict semantic validation.
    pub malformed: Option<(String, Span)>,
}

/// Parsed `@ faber kernel { suffix = "..." }` compiler kernel-codegen directive.
///
/// Both `kernel` and its `suffix` field key are unlocalized compiler vocabulary
/// under `@ faber`. Semantic validation enforces kernel-declaration attachment
/// and ASCII-identifier spelling.
#[derive(Debug, Clone, Serialize)]
pub struct FaberKernelAnnotation {
    /// Emitted device-entry symbol suffix (`suffix = "..."`), when present.
    pub suffix: Option<Symbol>,
    /// Source span of the `suffix` literal when present.
    pub suffix_span: Option<Span>,
    /// Recorded structural defect (reason text, offending span) for strict semantic validation.
    pub malformed: Option<(String, Span)>,
}

/// The selected kernel safety/math permission tier, not a backend support guarantee.
///
/// The tiers are ordered and cumulative: `Unsafe` includes everything
/// `Relaxed` allows. They are one three-state choice, never independent
/// flags. The identities are the Latin keyword keys (`laxus`, `intutus`);
/// every reader locale spells them through its pack (en `relaxed` /
/// `unsafe`).
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    serde::Serialize,
    serde::Deserialize,
)]
pub enum KernelTier {
    /// IEEE-correct float math with FMA contraction, reduction reordering and
    /// published-bound transcendentals; unproven index checks stay. At every
    /// tier, determinism governs float extremum zero ties and NaN payloads.
    #[default]
    Default,
    /// Adds approximate `/` and `sqrt`, fast transcendentals, flush-to-zero
    /// and reassociation of ordinary float expressions.
    Relaxed,
    /// Adds removal of the index checks the compiler cannot prove.
    Unsafe,
}

impl KernelTier {
    /// Typed canonical keyword identity for this tier; `None` for the implicit default tier.
    #[must_use]
    pub const fn keyword_id(self) -> Option<radix_lexer::KeywordId> {
        match self {
            Self::Default => None,
            Self::Relaxed => Some(radix_lexer::KeywordId::Laxus),
            Self::Unsafe => Some(radix_lexer::KeywordId::Intutus),
        }
    }

    /// Map a typed canonical keyword identity to its kernel tier.
    #[must_use]
    pub const fn from_keyword_id(id: radix_lexer::KeywordId) -> Option<Self> {
        match id {
            radix_lexer::KeywordId::Laxus => Some(Self::Relaxed),
            radix_lexer::KeywordId::Intutus => Some(Self::Unsafe),
            _ => None,
        }
    }

    /// The Latin keyword identity written in the HIR annotation and looked up
    /// in the locale packs; `None` for the default tier, which has no word.
    #[must_use]
    pub const fn identity(self) -> Option<&'static str> {
        match self.keyword_id() {
            Some(id) => Some(id.canonical_key()),
            None => None,
        }
    }

    /// Resolve the exact identities `laxus` and `intutus` to their tiers.
    ///
    /// Returns `None` for every other string, including report labels and the
    /// default tier, whose source identity is implicit.
    #[must_use]
    pub fn from_identity(identity: &str) -> Option<Self> {
        radix_lexer::KeywordId::from_canonical_key(identity).and_then(Self::from_keyword_id)
    }

    /// Stable lower-case name used by reports (`default`, `relaxed`,
    /// `unsafe`); this is a report label, not a source spelling.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Relaxed => "relaxed",
            Self::Unsafe => "unsafe",
        }
    }

    /// Whether the tier allows relaxed float math (`Relaxed` and `Unsafe`).
    #[must_use]
    pub const fn allows_relaxed_math(self) -> bool {
        !matches!(self, Self::Default)
    }

    /// Whether the tier allows dropping unproven index checks (`Unsafe`).
    #[must_use]
    pub const fn allows_unchecked_indexing(self) -> bool {
        matches!(self, Self::Unsafe)
    }
}

/// Structured `@ nucleum` annotation. The parser refuses the retired
/// kernel-fragment spellings. This family remains distinct from a standalone
/// `@ fragment` annotation, which requires a user contract before it has
/// meaning. The removed `lane` binding has no AST shape: the parser rejects
/// its spelling.
#[derive(Debug, Serialize)]
pub struct KernelAnnotation {
    /// The kernel safety tier the author chose (`@ nucleum laxus`,
    /// `@ nucleum intutus`); [`KernelTier::Default`] when no tier word is
    /// written. Only the sugar form carries a tier.
    pub tier: KernelTier,
    /// True when the braced record form (`@ nucleum { … }`) was authored;
    /// re-emission keeps the authored brace shape.
    pub braced: bool,
}

/// Structured `@ ad '<route>'` / `answer '<route>' (...)` handler registration.
///
/// The route is the single-quoted ASCII literal, the same literal form as
/// expression `ad`. Only exact routes exist; pattern routes are deferred.
#[derive(Debug, Serialize)]
pub struct RouteAnnotation {
    /// Exact route literal payload in the associated interner.
    pub route: Symbol,
    /// Route-literal span for handler-registration diagnostics.
    pub route_span: Span,
    /// True when authored with the top-level `answer '<route>' (...)` head form
    /// rather than the legacy `@ answer '<route>' fn name(...)` annotation form.
    pub head_form: bool,
    /// True when the `answer '<route>' (...) external` postfix modifier marks a
    /// host-answered bodiless route declaration.
    pub external: bool,
}

/// Structured CLI program-name annotation.
#[derive(Debug, Serialize)]
pub struct CliAnnotation {
    /// Authored CLI program-name string payload.
    pub name: Symbol,
}

/// Structured command-name annotation within a CLI declaration.
#[derive(Debug, Serialize)]
pub struct CommandAnnotation {
    /// Authored command-name string payload.
    pub name: Symbol,
}

/// Structured named CLI option with authored spellings, type, help, and default metadata.
#[derive(Debug, Serialize)]
pub struct OptionAnnotation {
    /// Name introduced by this syntax; semantic resolution allocates its definition.
    pub binding: Ident,

    /// Declared value type, or `None` when omitted (as permitted for flags).
    pub ty: Option<TypeExpr>,
    /// Short option spelling, or `None` when omitted.
    pub short: Option<Symbol>,
    /// Long option spelling, or `None` when omitted.
    pub long: Option<Symbol>,
    /// Whether the option uses flag rather than value-taking syntax.
    pub is_flag: bool,
    /// Authored help string, or `None` when no description was written.
    pub description: Option<Symbol>,

    /// Whether the option applies outside one command scope.
    pub global: bool,
    /// Authored fallback/default expression, or `None` when omitted.
    pub default: Option<Box<Expr>>,
}

/// Structured positional CLI operand with type, binding, and optional help/default metadata.
#[derive(Debug, Serialize)]
pub struct OperandAnnotation {
    /// Whether this positional operand captures the remaining arguments.
    pub is_rest: bool,
    /// Written positional-operand type.
    pub ty: TypeExpr,
    /// Name introduced by this syntax; semantic resolution allocates its definition.
    pub binding: Ident,
    /// Authored help string, or `None` when no description was written.
    pub description: Option<Symbol>,

    /// Whether the operand applies outside one command scope.
    pub global: bool,
    /// Authored fallback/default expression, or `None` when omitted.
    pub default: Option<Box<Expr>>,
}

/// Canonical braced annotation: `@ family { field = value, … }`.
#[derive(Debug, Serialize)]
pub struct BracedAnnotation {
    /// Parsed family identity (`optio`, `futura`, `cli`, …); registered reader
    /// spellings are canonicalized by the parser.
    pub name: Ident,
    /// Typed compiler-owned annotation family classified at parse time, or
    /// `None` for unknown or user-defined annotation contracts.
    pub family: Option<crate::AnnotationFamily>,
    /// Field entries in source order; empty for a marker-like empty record.
    /// Names and duplicates are retained for family-specific validation/projection.
    pub fields: Vec<AnnotationField>,
}

/// One `name = value` field in a braced annotation body.
#[derive(Debug, Serialize)]
pub struct AnnotationField {
    /// Parsed field key, canonicalized for declared reader keywords; its
    /// interpretation depends on the annotation family.
    pub name: Ident,
    /// Typed compiler-owned field key classified at parse time, or `None` for
    /// unknown or user-defined annotation fields.
    pub key: Option<crate::AnnotationFieldKey>,
    /// Expression- or type-position payload selected by parsing.
    pub value: AnnotationFieldValue,
    /// Source byte span covering this construct.
    pub span: Span,
}

/// Braced-annotation field payload: expression or type position.
#[derive(Debug, Serialize)]
pub enum AnnotationFieldValue {
    /// Ordinary expression-position field value.
    Expr(Box<Expr>),
    /// Written type-position field value, not a checked semantic type.
    Type(TypeExpr),
}

#[cfg(test)]
#[path = "ast_test.rs"]
mod tests;
