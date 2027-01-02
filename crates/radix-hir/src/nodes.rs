//! Data model for the high-level intermediate representation.
//!
//! These structs are the compiler's shared contract after AST lowering. They
//! keep source-level structure recognizable enough for diagnostics and
//! language-aware analysis, while removing grammar trivia that later passes
//! should not depend on. Declarations and bindings are addressed by `DefId`;
//! expression and statement nodes carry `HirId` so analysis results can attach
//! to stable nodes without mutating the tree shape.
//!
//! HIR does not mean "fully typed." A `TypeId` in a syntactic type position is
//! the semantic reference produced from source. Optional `TypeId` fields on
//! expressions, locals, and returns are deliberately left open for typecheck to
//! fill or validate. Codegen must treat missing type information as an upstream
//! analysis failure, not as an invitation to guess.
//!
//! Ownership: this file owns the semantic node vocabulary and identity types.
//! The presentation sidecar lives in the sibling `presentation` module.
//! Producing these nodes from parsed syntax and checking them live in
//! `radix-semantic`; execution-shaped restructuring lives in `radix-mir-lower`;
//! traversal lives in this crate's `visit` module, and sibling modules here
//! carry neutral fact tables (closure captures, failable definitions, tensor
//! edge policies, `@ nondum` pruning). The crate root re-exports everything
//! defined here and in `presentation`.
//!
//! Boundary and effects: these are plain data carriers plus a few pure
//! constructors and accessors. Nothing here reads files, runs tools, emits
//! diagnostics, or mutates shared compiler state. The nodes are
//! serde-serializable because the analyzed-HIR artifact format stores them,
//! which is why several fields carry `#[serde(default)]` compatibility notes.
//!
//! INVARIANTS
//! ==========
//! - `DefId` values refer to declarations, parameters, locals, pattern bindings,
//!   imports, fields, methods, and other named semantic definitions.
//! - `HirId` values identify annotatable HIR nodes, especially statements and
//!   expressions. They come from one per-unit counter during lowering, and
//!   rewrites reuse ids so analysis tables stay valid; re-lowering produces a
//!   fresh numbering, so they are not persistent source identities.
//! - `Span` values point back to the source construct that should receive a
//!   diagnostic, even when lowering normalized the syntax around it.
//! - `Symbol` values resolve only against the interner of the unit that
//!   produced them; never resolve one against another module's interner.
//! - `TypeId` is a reference into the semantic type arena; it is not backend
//!   layout information.
//! - Variants should preserve source-level intent. Lower MIR/control-flow and
//!   target-specific lowering belong in later phases.

use crate::presentation::HirBlockEnd;
use handroll::{FxHashMap, FxHashSet};
use radix_lexer::{Span, Symbol, Token};
use radix_syntax::{
    CallablePosture, DoDiscipline, FieldModifier, GenericParamKind, JsonValue, SpaceBinOp,
    SpaceConstraintPolarity, Visibility,
};
use radix_types::{
    AppliedArg, ContractRef, GenericParamDescriptor, GenericParamSort, SemanticGenericParamDefault,
    TypeId, TypeParamConstraint,
};
use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize};

use std::collections::BTreeMap;

// An optional wire value is still a required field: explicit `None` is not
// equivalent to a missing contract fact. `deserialize_with` prevents serde's
// implicit missing-field default for Option without changing either wire shape.
fn required_option<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: Deserialize<'de>,
{
    Option::<T>::deserialize(deserializer)
}

/// Authored elementwise conversion (`↠`), not executable yet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirShapedConversion {
    /// Span of the `↠` glyph alone.
    pub operator_span: Span,
    /// Aggregate operand.
    pub source: Box<HirExpression>,
    /// Scalar target element type, not an interval.
    pub target_element: TypeId,
    /// Authored `via` hint symbols.
    pub params: Vec<Symbol>,
    /// Authored `⊥` fallback, when present.
    pub recovery: Option<Box<HirExpression>>,
    /// Span of the entire conversion.
    pub span: Span,
}

/// Authored shaped assignment (`↞`), not executable yet.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirShapedConversionAssign {
    /// Span of the `↞` glyph alone.
    pub operator_span: Span,
    /// Destination place.
    pub target: Box<HirExpression>,
    /// Aggregate source.
    pub source: Box<HirExpression>,
    /// Authored `via` hint symbols.
    pub params: Vec<Symbol>,
    /// Authored `⊥` fallback, when present.
    pub recovery: Option<Box<HirExpression>>,
    /// Span of the entire assignment.
    pub span: Span,
}

/// Stable identity for a named semantic definition.
///
/// Most `DefId` values come from name resolution; lowering also allocates
/// synthetic ids for locals and bindings introduced below the resolver's scope.
/// Later passes should carry these ids instead of re-resolving textual names.
/// One definition may own many HIR nodes: a function has one `DefId`, while its
/// body contains many `HirId` values.
pub use radix_types::DefId;

/// Stable identity for an annotatable HIR node.
pub use radix_types::HirId;

// ---------------------------------------------------------------------------
// Program and library surface
// ---------------------------------------------------------------------------

/// HIR for one source module: declarations, import bindings, and one optional
/// executable entry block.
///
/// `entry` is the executable block of this source module (`incipit` or implicit
/// top-level statements). It is not a package or program root.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirModule {
    /// Top-level declarations in source order; synthesized builtin declarations
    /// (error and trap carrier types, and similar) may be present beyond what
    /// the source spelled.
    pub items: Vec<HirItem>,

    /// Executable block of this source module (`incipit` or implicit top-level
    /// statements). Not a package or program root.
    pub entry: Option<HirBlock>,

    /// Normalized metadata attached to the `incipit` statement.
    pub entry_annotations: Vec<HirAnnotation>,

    /// `argumenta` binding when the entry declares CLI args (`incipit argumenta args`).
    pub entry_args_name: Option<Symbol>,

    /// Whether the entry uses async `incipiet` spelling.
    pub entry_is_async: bool,
}

/// Provider identity for an imported library module.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LibraryProvider {
    /// Built-in library bundled with this Faber distribution.
    Builtin(String),

    /// Reserved shape for future package-backed providers.
    Package(String),
}

/// Target-neutral identity of a resolved library import.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LibraryIdentity {
    /// Who ships the module.
    pub provider: LibraryProvider,

    /// Path segments of the imported module, as the library interface spells
    /// them.
    pub module_path: Vec<String>,
}

/// Kind of declaration imported from a library interface.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LibraryItemKind {
    /// Behavioral contract imported from an `implendum`.
    Interface,

    /// Callable declaration imported from a `functio`.
    Function,

    /// Type alias imported from an `alias`.
    TypeAlias,

    /// Product type imported from a `genus`.
    Struct,

    /// Sum type imported from an enum-like declaration.
    Enum,

    /// Constant imported from a top-level constant declaration.
    Const,
}

/// Provenance for a local binding introduced by a library import.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryBinding {
    /// Definition of the local name the import introduced.
    pub local_def_id: DefId,

    /// Library module this binding imports.
    pub identity: LibraryIdentity,

    /// Retired legacy schema-169 placeholder. Always `None` in canonical HIR;
    /// retained until Canonical HIR `format 1` removes it from the wire shape.
    pub rust_runtime_module: Option<String>,

    /// Retired legacy schema-169 placeholder. Always empty in canonical HIR;
    /// retained until Canonical HIR `format 1` removes it from the wire shape.
    pub rust_runtime_methods: BTreeMap<String, String>,
}

/// Provenance for a declaration imported from a library interface.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryItem {
    /// Definition of the imported declaration in this program's surface.
    pub def_id: DefId,

    /// Library module the declaration comes from.
    pub identity: LibraryIdentity,

    /// Exported library name before local aliasing.
    pub exported_name: String,

    /// What kind of declaration was imported.
    pub kind: LibraryItemKind,

    /// Whether an imported function declares an alternate-exit channel.
    pub is_failable: bool,

    /// Whether an imported function returns a future that must be awaited.
    pub is_async: bool,

    /// Retired legacy schema-169 placeholder. Always `None` in canonical HIR;
    /// retained until Canonical HIR `format 1` removes it from the wire shape.
    pub rust_runtime_type: Option<String>,

    /// Retired legacy schema-169 placeholder. Always `false` in canonical HIR;
    /// retained until Canonical HIR `format 1` removes it from the wire shape.
    pub elide_rust_decl: bool,
}

/// Side table carrying library provenance across analysis and codegen.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LibraryRegistry {
    /// Imported module bindings keyed by their local `DefId`.
    pub bindings: FxHashMap<DefId, LibraryBinding>,

    /// Imported library declarations keyed by their own `DefId`.
    pub items: FxHashMap<DefId, LibraryItem>,

    /// Public member names exposed by library namespace bindings.
    pub exports: FxHashMap<DefId, FxHashSet<String>>,

    /// Explicit `publica` child imports exported by a library namespace, mapped to
    /// target-neutral `<package>:<segment>/<segment>` module identities.
    pub reexports: FxHashMap<(DefId, String), String>,
}

/// Top-level declaration with shared identity and diagnostic context.
///
/// The item-level `DefId` is the definition reached by paths that name this
/// declaration. The item-level `HirId` exists for analyses that attach facts to
/// the declaration node itself rather than to its body expressions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirItem {
    /// Item-level analysis identity, distinct from the declaration's `DefId`.
    pub id: HirId,

    /// Definition reached by paths that name this declaration.
    pub def_id: DefId,

    /// Source-level annotations attached to this top-level declaration.
    pub annotations: Vec<HirAnnotation>,

    /// Which declaration this item is.
    pub kind: HirItemKind,

    /// Source span of the declaration, for diagnostics.
    pub span: Span,
}

// ---------------------------------------------------------------------------
// Declarations
// ---------------------------------------------------------------------------

/// Source-level declaration taxonomy preserved after lowering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HirItemKind {
    /// Concrete or declared function.
    Function(Box<HirFunction>),

    /// Genus-like product type with fields and methods.
    Struct(HirStruct),

    /// Sum type with named variants.
    Enum(HirEnum),

    /// Behavioral contract with method signatures but no bodies.
    Interface(HirInterface),

    /// Alias from a source name to a resolved semantic type.
    TypeAlias(HirTypeAlias),

    /// Relational-view schema declaration: partial, ordered, type-level.
    Schema(HirSchema),

    /// Top-level constant whose value remains an expression for typecheck.
    Constant(HirConst),

    /// Import declaration retained for diagnostics and public surface tracking.
    Import(HirImport),

    /// Computational space declaration (`spatium`).
    Space(HirSpaceDecl),
}

/// Normalized declaration metadata after lowering.
///
/// All `@` surfaces lower to this record. Downstream passes should prefer
/// `HirAnnotation` over reparsing AST `AnnotationKind` variants or token payloads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirAnnotation {
    /// Annotation family (`optio`, `futura`, `radix`, …).
    pub family: Symbol,

    /// Canonical field records for structured and promoted families.
    pub fields: Vec<HirAnnotationField>,

    /// Token payload for unpromoted `AnnotationKind::Statement` families.
    pub raw_args: Vec<Token>,

    /// Set only by the statement fallback that retains tokens.
    #[serde(default)]
    pub has_unpromoted_args: bool,

    /// Whether the source authored the braced record form (`@ futura { }`)
    /// as opposed to the bare marker (`@ futura`). Empty-body re-emission
    /// keeps the authored shape; the serde default preserves braced output
    /// for artifacts serialized before the flag existed.
    #[serde(default = "annotation_brace_authored_default")]
    pub brace_authored: bool,

    /// Resolved annotation-contract definition when this application named a contract.
    ///
    /// Compiler-owned families leave this `None`. Target/framework consumers should
    /// match on `contract_id` when present instead of reparsing family strings.
    pub contract_id: Option<DefId>,

    /// Source span of the annotation application.
    pub span: Span,
}

impl HirAnnotation {
    /// Build a non-contract annotation with empty raw args.
    #[must_use]
    pub fn with_fields(family: Symbol, fields: Vec<HirAnnotationField>, span: Span) -> Self {
        Self {
            family,
            fields,
            raw_args: Vec::new(),
            has_unpromoted_args: false,
            brace_authored: true,
            contract_id: None,
            span,
        }
    }

    /// The string role of a promoted shader contract annotation.
    #[must_use]
    pub fn shader_contract_role(&self, interner: &radix_lexer::Interner) -> Option<Symbol> {
        if radix_syntax::AnnotationFamily::from_symbol(self.family, interner)
            != Some(radix_syntax::AnnotationFamily::ShaderContract)
        {
            return None;
        }
        self.fields.iter().find_map(|field| match field.value {
            HirAnnotationValue::String(role)
                if radix_syntax::AnnotationFieldKey::from_symbol(field.name, interner)
                    == Some(radix_syntax::AnnotationFieldKey::Role) =>
            {
                Some(role)
            }
            _ => None,
        })
    }

    /// The route of a compiler-owned `@ ad '<route>'` / `answer '<route>'` handler
    /// annotation, or `None` for every other family. Lowering records the route as
    /// the family `ad` with one `route` string field.
    #[must_use]
    pub fn ad_route(&self, interner: &radix_lexer::Interner) -> Option<Symbol> {
        if radix_syntax::AnnotationFamily::from_symbol(self.family, interner)
            != Some(radix_syntax::AnnotationFamily::Route)
        {
            return None;
        }
        self.fields.iter().find_map(|field| match field.value {
            HirAnnotationValue::String(route)
                if radix_syntax::AnnotationFieldKey::from_symbol(field.name, interner)
                    == Some(radix_syntax::AnnotationFieldKey::Route) =>
            {
                Some(route)
            }
            _ => None,
        })
    }

    /// Authored route spelling for source formatting: returns the pre-alias
    /// `"authored_route"` string when alias expansion occurred, falling back to
    /// [`Self::ad_route`].
    #[must_use]
    pub fn authored_ad_route(&self, interner: &radix_lexer::Interner) -> Option<Symbol> {
        if radix_syntax::AnnotationFamily::from_symbol(self.family, interner)
            != Some(radix_syntax::AnnotationFamily::Route)
        {
            return None;
        }
        self.fields
            .iter()
            .find_map(|field| match field.value {
                HirAnnotationValue::String(route)
                    if interner.resolve(field.name) == "authored_route" =>
                {
                    Some(route)
                }
                _ => None,
            })
            .or_else(|| self.ad_route(interner))
    }

    /// Whether this route annotation marks a host-answered `answer '<route>' (...) external`
    /// declaration (bodiless contract fulfilled by the host rather than a Faber body).
    #[must_use]
    pub fn is_route_external(&self, interner: &radix_lexer::Interner) -> bool {
        if radix_syntax::AnnotationFamily::from_symbol(self.family, interner)
            != Some(radix_syntax::AnnotationFamily::Route)
        {
            return false;
        }
        self.fields.iter().any(|field| {
            interner.resolve(field.name) == "external"
                && matches!(field.value, HirAnnotationValue::Bool(true))
        })
    }

    /// Whether this route annotation was authored with the `answer '<route>' (...)`
    /// declaration head rather than the legacy `@ answer '<route>' fn name(...)` form.
    #[must_use]
    pub fn is_route_head_form(&self, interner: &radix_lexer::Interner) -> bool {
        if radix_syntax::AnnotationFamily::from_symbol(self.family, interner)
            != Some(radix_syntax::AnnotationFamily::Route)
        {
            return false;
        }
        self.fields.iter().any(|field| {
            interner.resolve(field.name) == "head"
                && matches!(field.value, HirAnnotationValue::Bool(true))
        })
    }
}

impl HirItem {
    /// Whether this item is a bodiless `answer '<route>' (...) external` declaration.
    #[must_use]
    pub fn is_external_route(&self, interner: &radix_lexer::Interner) -> bool {
        let HirItemKind::Function(function) = &self.kind else {
            return false;
        };
        function.body.is_none()
            && self
                .annotations
                .iter()
                .any(|annotation| annotation.is_route_external(interner))
    }
}

impl HirAnnotation {
    /// The safety tier of an `@ nucleum` annotation: the tier word the author
    /// wrote, or `KernelTier::Default` for every other family and for an
    /// annotation with no tier. Lowering records the tier as one `tier`
    /// field holding its Latin keyword identity.
    #[must_use]
    pub fn kernel_tier(&self, interner: &radix_lexer::Interner) -> radix_syntax::KernelTier {
        if radix_syntax::AnnotationFamily::from_symbol(self.family, interner)
            != Some(radix_syntax::AnnotationFamily::Kernel)
        {
            return radix_syntax::KernelTier::Default;
        }
        self.fields
            .iter()
            .find_map(|field| match field.value {
                HirAnnotationValue::Symbol(identity)
                    if radix_syntax::AnnotationFieldKey::from_symbol(field.name, interner)
                        == Some(radix_syntax::AnnotationFieldKey::Tier) =>
                {
                    radix_syntax::KernelTier::from_identity(interner.resolve(identity))
                }
                _ => None,
            })
            .unwrap_or_default()
    }
}

/// The declared kernel tier of a function from its annotations.
#[must_use]
pub fn kernel_tier_of(
    annotations: &[HirAnnotation],
    interner: &radix_lexer::Interner,
) -> radix_syntax::KernelTier {
    annotations
        .iter()
        .map(|annotation| annotation.kernel_tier(interner))
        .max()
        .unwrap_or_default()
}

impl HirAnnotation {
    /// Emitted device-entry symbol suffix declared by `@ faber kernel { suffix = "..." }`.
    ///
    /// Reads only `family` and `fields` (not `raw_args`) so the suffix survives
    /// FHIR round-tripping and v2 IR cache persistence unchanged.
    #[must_use]
    pub fn kernel_symbol_suffix(&self, interner: &radix_lexer::Interner) -> Option<Symbol> {
        if radix_syntax::AnnotationFamily::from_symbol(self.family, interner)
            != Some(radix_syntax::AnnotationFamily::Faber)
        {
            return None;
        }
        self.fields.iter().find_map(|field| match field.value {
            HirAnnotationValue::String(suffix) if interner.resolve(field.name) == "suffix" => {
                Some(suffix)
            }
            _ => None,
        })
    }
}

/// The declared emitted kernel symbol suffix of a function from its annotations.
#[must_use]
pub fn kernel_symbol_suffix_of(
    annotations: &[HirAnnotation],
    interner: &radix_lexer::Interner,
) -> Option<Symbol> {
    annotations
        .iter()
        .find_map(|annotation| annotation.kernel_symbol_suffix(interner))
}

/// Serde default for [`HirAnnotation::brace_authored`].
fn annotation_brace_authored_default() -> bool {
    true
}

/// One named field in a normalized annotation record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirAnnotationField {
    /// Field name as interned from source.
    pub name: Symbol,

    /// Field payload.
    pub value: HirAnnotationValue,

    /// Source span of the field.
    pub span: Span,
}

/// Field payload for normalized annotations.
///
/// Compiler-owned families use `Expr`/`Type`/`Symbol`/`String`/`Bool` as today.
/// Resolved annotation contracts prefer the explicit constant arms (`Int`,
/// `Float`, `Nihil`) so consumers do not re-walk expression trees.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HirAnnotationValue {
    /// Expression payload (compiler-owned families).
    Expr(Box<HirExpression>),

    /// Type payload, already resolved.
    Type(TypeId),

    /// Identifier payload, for example a tier or route word.
    Symbol(Symbol),

    /// String payload, interned like [`Self::Symbol`].
    String(Symbol),

    /// Boolean payload.
    Bool(bool),

    /// Integer constant from a validated annotation contract payload.
    Int(i64),
    /// Floating constant from a validated annotation contract payload.
    Float(f64),
    /// Explicit `nihil` for optional contract fields.
    Nil,
}

/// Function signature and optional lowered body.
///
/// Function HIR is shared by top-level functions and methods. A missing body
/// means the source declared a signature-only surface, such as an interface
/// method. A missing return type means the source did not force one and
/// typecheck must infer or validate the effective return.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct HirFunction {
    /// Function name as interned from source.
    pub name: Symbol,

    /// Declared generic parameters in source order.
    pub type_params: Vec<HirTypeParam>,

    /// Parameters in source order.
    pub params: Vec<HirParam>,

    /// CLI argument bundle synthesized for mounted command entrypoints.
    pub cli_args: Option<HirParam>,

    /// Return type; `None` until typecheck infers it.
    pub ret_ty: Option<TypeId>,

    /// Recoverable alternate-exit type declared with `⇥`.
    pub err_ty: Option<TypeId>,

    /// Function body; `None` for interface methods.
    pub body: Option<HirBlock>,

    /// Canonical callable posture (four-cell identity).
    pub posture: CallablePosture,

    /// Async callable (`fiet` / `futura`).
    pub is_async: bool,

    /// Generator callable (`fiunt`/`fient` / `cursor`).
    pub is_generator: bool,

    /// Capturing callable (`captura` / `capture`; always `false` on functions and methods).
    #[serde(default)]
    pub is_capturing: bool,

    /// Effect-free callable (`purus` / `pure`).
    #[serde(default)]
    pub is_pure: bool,

    /// Author-enforced read-only callable (`immutata` / `readonly`).
    #[serde(default)]
    pub is_readonly: bool,

    /// Allocation-free callable (`generis` / `static`).
    #[serde(default)]
    pub is_static: bool,

    /// Authored contextual postfix `arena` function/method modifier.
    #[serde(default)]
    pub is_arena: bool,

    /// Device classification (`@ nucleum`), shared by every device lane.
    /// Launch eligibility is the visibility gate, not this bit.
    pub is_kernel: bool,

    /// Structured metadata for lowered Faber test cases.
    pub test: Option<HirTestMetadata>,

    /// Generic function whose body walks the fields of one of its own type parameters,
    /// checked and lowered per concrete instantiation rather than once.
    #[serde(default)]
    pub field_walk_template: bool,

    /// Compiler-synthesized concrete instantiation of a [`Self::field_walk_template`].
    #[serde(default)]
    pub field_walk_instance: bool,
}

/// Lowered test metadata attached to the generated test function item.
///
/// The function still behaves like a normal HIR function for traversal and
/// typecheck. This side channel preserves source-level test taxonomy for
/// harness/codegen decisions.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirTestMetadata {
    /// Display/test name after lowering.
    pub name: Symbol,

    /// Suite nesting path used by generated test output.
    pub suite_path: Vec<Symbol>,

    /// Source modifiers that affect scheduling or selection.
    pub modifiers: Vec<HirTestModifier>,

    /// Half-open statement range of the authored case body within the semantic
    /// function body. Hooks remain spliced around this range for test semantics,
    /// while source emission writes the hooks at suite scope. `None` is for
    /// hand-built test HIR that has no recorded hook boundary.
    pub case_body: Option<HirTestBodyBoundary>,

    /// Authored case posture, independent of inherited hooks.
    pub is_async: bool,

    /// Expanded hook statement ranges and their authored postures.
    pub hook_bodies: Vec<(HirTestBodyBoundary, bool)>,

    /// Source span of the authored test case declaration.
    pub span: Span,
}

/// Authored test-body statement boundary in a hook-expanded test function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirTestBodyBoundary {
    /// Inclusive index of the first authored test-body statement.
    pub start: u32,

    /// Exclusive index after the last authored test-body statement.
    pub end: u32,
}

/// Kind of authored setup/teardown hook retained for source re-emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirTestHookKind {
    /// Synchronous setup hook.
    Setup,
    /// Asynchronous setup hook.
    SetupAsync,
    /// Synchronous teardown hook.
    Teardown,
    /// Asynchronous teardown hook.
    TeardownAsync,
}

/// Suite-scoped authored hook retained alongside semantic hook expansion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirTestHook {
    /// Suite nesting path that owns this hook.
    pub suite_path: Vec<Symbol>,

    /// Hook kind, including its synchronous/asynchronous distinction.
    pub kind: HirTestHookKind,

    /// Whether the source used the `omnia` marker.
    pub all: bool,

    /// Hook body used by source re-emission.
    pub body: HirBlock,

    /// Source span of the hook declaration.
    pub span: Span,
}

/// Test modifier taxonomy preserved for harness selection.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirTestModifier {
    /// Expected-failure marker; the proba runner owns its strict-xfail policy.
    ExpectedFailure,

    /// Skip marker with the source reason/label.
    Skip(Symbol),

    /// Async/future marker with source payload.
    Future(Symbol),

    /// Run only this test.
    Only,

    /// Arbitrary tag used by test selection.
    Tag(Symbol),

    /// Timeout or duration-like modifier, stored as the parsed numeric value.
    Timeout(i64),

    /// Measurement/benchmark marker.
    Measure,

    /// Repeat-count modifier.
    Repeat(i64),

    /// Allowed flake/failure tolerance marker.
    Flaky(i64),

    /// Suite-scoped only marker.
    OnlyIn(Symbol),
}

/// Generic parameter introduced by an item or callable signature.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirTypeParam {
    /// Definition identity of the parameter itself.
    pub def_id: DefId,

    /// Type vs compile-time size/index parameter.
    pub kind: GenericParamKind,

    /// Parameter name as interned from source.
    pub name: Symbol,

    /// Source span of the parameter declaration.
    pub span: Span,

    /// Source-declared admission rule for concrete type arguments.
    pub constraint: HirTypeParamConstraint,

    /// Declaration-time `=` default; the variant always matches `kind` because
    /// the parser enforces the pairing at the source spelling.
    pub default: Option<SemanticGenericParamDefault>,

    /// Scoped policy domain written `via P ∈ MyEnum` or `via P ∈ [a, b]`,
    /// resolved to bare member spellings during lowering.
    #[serde(default)]
    pub domain: Option<HirTypeParamDomain>,
}

/// Resolved scoped policy domain of one `via` parameter.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirTypeParamDomain {
    /// `via P ∈ MyEnum`: the written enum name and its member spellings.
    Named {
        /// Source spelling of the enum that supplies the members.
        enum_name: Symbol,
        /// Member spellings in ascending definition-ID order.
        members: Vec<Symbol>,
    },
    /// `via P ∈ [a, b]`: an anonymous member list in declaration order.
    Members(Vec<Symbol>),
}

/// Admission rule a concrete type argument must satisfy at instantiation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirTypeParamConstraint {
    /// No restriction; any type argument is admitted.
    Any,

    /// Closed set of allowed type arguments.
    OneOf(Vec<TypeId>),

    /// Contract bounds written `T implet C<…> ∩ D<…>`: a type argument must
    /// implement every listed contract.
    Implements(Vec<ContractRef>),

    /// Float parameters written `fractus F`: a type argument must be a float type.
    Float,

    /// Signed parameters written `signatus I`: a type argument must be `i8`..`i64`.
    Signed,

    /// Unsigned parameters written `insignatus U`: a type argument must be `u8`..`u64`.
    Unsigned,

    /// Raw-bits parameters written `bits B`: a type argument must be `b8`..`b64`.
    Bits,

    /// Word parameters written `verbum W` (en `word W`): a type argument must be `w1`..`w32`.
    Word,

    /// Page parameters written `pagina P` (en `page P`): a type argument must be `p1`..`p32`.
    Page,

    /// Decimal parameters written `decimalis D` (en `decimal D`): a type argument must be a concrete decimal width (`d64`, `decimal[S]`, `decimal[W, S]`).
    Decimal,
}

impl HirTypeParamConstraint {
    /// Numeric family a `fractus` / `signatus` / `insignatus` / `bits` / `verbum` / `pagina` / `decimalis` marker admits, if any.
    #[must_use]
    pub fn numeric_family(&self) -> Option<radix_syntax::NumericParamKind> {
        match self {
            Self::Float => Some(radix_syntax::NumericParamKind::Float),
            Self::Signed => Some(radix_syntax::NumericParamKind::Signed),
            Self::Unsigned => Some(radix_syntax::NumericParamKind::Unsigned),
            Self::Bits => Some(radix_syntax::NumericParamKind::Bits),
            Self::Word => Some(radix_syntax::NumericParamKind::Word),
            Self::Page => Some(radix_syntax::NumericParamKind::Page),
            Self::Decimal => Some(radix_syntax::NumericParamKind::Decimal),
            Self::Any | Self::OneOf(_) | Self::Implements(_) => None,
        }
    }
}

impl HirTypeParam {
    /// Whether this parameter lowers to a backend type parameter.
    #[must_use]
    pub fn is_typus(&self) -> bool {
        self.kind == GenericParamKind::Type
    }

    /// Type parameters only — size/index parameters are compile-time facts for a later phase.
    pub fn typus_params(params: &[Self]) -> impl Iterator<Item = &Self> {
        params.iter().filter(|param| param.is_typus())
    }

    /// Semantic descriptor for this declared parameter.
    #[must_use]
    pub fn descriptor(&self) -> GenericParamDescriptor {
        GenericParamDescriptor {
            name: self.name,
            sort: match self.kind {
                GenericParamKind::Type => GenericParamSort::Type,
                GenericParamKind::Size => GenericParamSort::Size,
                GenericParamKind::Policy => GenericParamSort::Policy,
            },
            constraint: match &self.constraint {
                HirTypeParamConstraint::Any => TypeParamConstraint::Any,
                HirTypeParamConstraint::OneOf(allowed) => {
                    TypeParamConstraint::OneOf(allowed.clone())
                }
                HirTypeParamConstraint::Implements(bounds) => {
                    TypeParamConstraint::Implements(bounds.clone())
                }
                HirTypeParamConstraint::Float => TypeParamConstraint::Float,
                HirTypeParamConstraint::Signed => TypeParamConstraint::Signed,
                HirTypeParamConstraint::Unsigned => TypeParamConstraint::Unsigned,
                HirTypeParamConstraint::Bits => TypeParamConstraint::Bits,
                HirTypeParamConstraint::Word => TypeParamConstraint::Word,
                HirTypeParamConstraint::Page => TypeParamConstraint::Page,
                HirTypeParamConstraint::Decimal => TypeParamConstraint::Decimal,
            },
            default: self.default.clone(),
            domain: self.domain.as_ref().map(|domain| match domain {
                HirTypeParamDomain::Named { members, .. } => {
                    radix_types::PolicyDomain::named(members.clone())
                }
                HirTypeParamDomain::Members(members) => {
                    radix_types::PolicyDomain::listed(members.clone())
                }
            }),
        }
    }

    /// Ordered semantic descriptors for one declaration's generic row.
    #[must_use]
    pub fn descriptors(params: &[Self]) -> Vec<GenericParamDescriptor> {
        params.iter().map(Self::descriptor).collect()
    }
}

/// Function, method, closure, or CLI parameter binding.
///
/// Parameter types are resolved during lowering because Faber parameters are
/// type-first source syntax. Call-site optionality and provider-slot markers are
/// distinct source contracts and are kept as separate flags.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirParam {
    /// Definition identity of the parameter binding.
    pub def_id: DefId,

    /// Parameter name as interned from source.
    pub name: Symbol,

    /// Resolved parameter type; type-first source syntax resolves during
    /// lowering.
    pub ty: TypeId,

    /// Source ownership/borrowing marker.
    pub mode: HirParamMode,

    /// Whether callers may omit this argument.
    ///
    /// This includes source `sponte` parameters and parameters with defaults;
    /// `sponte` below records only the explicit source marker.
    pub optional: bool,

    /// Post-name declaration marker: the slot is voluntary (not required from provider).
    pub sponte: bool,

    /// Optional source-level default supplied with `vel`.
    pub default: Option<HirExpression>,

    /// Source span of the parameter.
    pub span: Span,
}

/// Source ownership/borrowing markers preserved through HIR lowering.
///
/// Semantic analysis maps these to [`radix_types::SemanticParamMode`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum HirParamMode {
    /// Default value-passing mode when no ownership marker is written.
    #[serde(rename = "Owned")]
    Owned,

    /// `de`: shared reference parameter.
    #[serde(rename = "De")]
    Ref,

    /// `in`: mutable reference parameter.
    #[serde(rename = "In")]
    Mut,

    /// `ex`: explicit move parameter.
    #[serde(rename = "Ex")]
    From,

    /// `axis`: an owned number that names an axis. Passed by value like
    /// `Owned`; the marker word is signature presentation, not a type.
    Axis,
}

/// Product type declaration with fields, methods, and declared contracts.
///
/// HIR stores interface references as `DefId` values so later checks can
/// reason about conformance without reopening lexical scopes. Class
/// inheritance does not exist: shared behaviour is a contract (`implet`),
/// shared data is composition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirStruct {
    /// Type name as interned from source.
    pub name: Symbol,

    /// Declared generic parameters in source order.
    pub type_params: Vec<HirTypeParam>,

    /// Instance/static fields in source order.
    pub fields: Vec<HirField>,

    /// Declared methods in source order; [`HirMethod::receiver`] distinguishes
    /// static from instance members.
    pub methods: Vec<HirMethod>,

    /// Resolved contracts this type declares in its `implet` clause, each
    /// with its type arguments (`implet Orderable<Persona>`).
    pub implements: Vec<ContractRef>,
}

/// Field declaration inside a product type.
///
/// Field type is already a resolved semantic type reference. Initializer
/// expressions remain HIR because typecheck still owns compatibility and
/// default-value validation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirField {
    /// Definition identity of the field; member definitions are addressable
    /// by [`HirOwnerRef::Def`].
    pub def_id: DefId,

    /// Field name as interned from source.
    pub name: Symbol,

    /// Resolved field type.
    pub ty: TypeId,

    /// Authored leading modifier: `sit` (read-only per instance, assigned only
    /// during construction), `varia` (reassignable), or `fixum` (a type-level
    /// compile-time constant, not per instance). `None` is an unmarked field.
    /// Source `sit` maps to `FieldModifier::Let` and source `fixum` to
    /// `FieldModifier::Const`.
    pub modifier: Option<FieldModifier>,

    /// Post-name declaration marker: the field is voluntary in object literals / construction.
    pub sponte: bool,

    /// Source-level annotations attached to this field.
    pub annotations: Vec<HirAnnotation>,

    /// Optional source initializer/default expression.
    pub init: Option<HirExpression>,

    /// Source span of the field declaration.
    pub span: Span,
}

impl HirField {
    /// Whether this field belongs to the type (a `fixum` constant member) rather than instances.
    #[must_use]
    pub fn is_static(&self) -> bool {
        self.modifier == Some(FieldModifier::Const)
    }

    /// Whether this field is `sit` (read-only): assigned only during
    /// construction, never reassigned afterwards.
    #[must_use]
    pub fn is_fixum(&self) -> bool {
        self.modifier == Some(FieldModifier::Let)
    }
}

/// Method declaration paired with receiver metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirMethod {
    /// Method definition identity reached by method lookup.
    pub def_id: DefId,

    /// Shared function payload for the method signature and body.
    pub func: HirFunction,

    /// Source-level annotations attached to this member declaration.
    pub annotations: Vec<HirAnnotation>,

    /// Receiver mode lowered from method syntax.
    pub receiver: HirReceiver,

    /// Source span of the method declaration.
    pub span: Span,
}

/// Receiver mode for methods after source lowering.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum HirReceiver {
    /// Static method with no instance receiver.
    None,

    /// Shared receiver.
    Ref,

    /// Mutable receiver.
    MutRef,

    /// Owned receiver.
    Owned,
}

/// Sum type declaration with resolved variant definitions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirEnum {
    /// Type name as interned from source.
    pub name: Symbol,

    /// Declared generic parameters in source order.
    pub type_params: Vec<HirTypeParam>,

    /// Fields declared in the union's `@ commune` region.
    ///
    /// Backends prepend these fields to every variant payload. Keeping the
    /// declaration separate from variant-owned fields lets emitters recognize
    /// unconditional member access without inferring a shared contract from
    /// coincidentally identical variant shapes.
    #[serde(default)]
    pub commune_fields: Vec<HirVariantField>,

    /// Declared variants in source order.
    pub variants: Vec<HirVariant>,
}

/// Enum variant declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirVariant {
    /// Definition identity of the variant; `casu` variant patterns resolve to
    /// this id.
    pub def_id: DefId,

    /// Variant name as interned from source.
    pub name: Symbol,

    /// Typed payload slots carried by the variant.
    pub fields: Vec<HirVariantField>,

    /// Source span of the variant declaration.
    pub span: Span,
}

/// Field carried by an enum variant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirVariantField {
    /// Payload-slot name as interned from source; payload rows are type-first
    /// and always named.
    pub name: Symbol,

    /// Resolved payload type.
    pub ty: TypeId,

    /// Source span of the payload row.
    pub span: Span,
}

/// Interface declaration whose methods define a callable contract.
///
/// Interface methods intentionally carry signatures only; implementation
/// matching is a later semantic check against these resolved parameter and
/// return type references. Associated sizes are bodyless contract rows.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirInterface {
    /// Contract name as interned from source.
    pub name: Symbol,

    /// Declared generic parameters in source order.
    pub type_params: Vec<HirTypeParam>,

    /// Associated size declarations in source order.
    #[serde(default)]
    pub sizes: Vec<HirInterfaceSize>,

    /// Required method signatures.
    pub methods: Vec<HirInterfaceMethod>,
}

/// Associated size declaration required by an interface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirInterfaceSize {
    /// Identity for presentation attachments.
    pub def_id: DefId,

    /// Authored annotations on the size row.
    pub annotations: Vec<HirAnnotation>,

    /// Declared size name as interned from source.
    pub name: Symbol,

    /// Source span of the declaration.
    pub span: Span,
}

/// Signature required by an interface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirInterfaceMethod {
    /// Contract-method identity. A call through a type-parameter bound
    /// targets this id until monomorphization picks the witness's own method.
    pub def_id: DefId,

    /// Target availability metadata. Empty means available for every target.
    pub availability: Vec<HirAvailability>,

    /// Method name as interned from source.
    pub name: Symbol,

    /// Required parameters in source order.
    pub params: Vec<HirParam>,

    /// Declared return type, or `None` when typecheck must infer/validate absence.
    pub ret_ty: Option<TypeId>,

    /// Declared recoverable alternate-exit type.
    pub err_ty: Option<TypeId>,

    /// Canonical callable posture (four-cell identity).
    pub posture: CallablePosture,

    /// Capturing callable (`captura` / `capture`; always `false` on functions and methods).
    #[serde(default)]
    pub is_capturing: bool,

    /// Effect-free callable (`purus` / `pure`).
    #[serde(default)]
    pub is_pure: bool,

    /// Author-enforced read-only callable (`immutata` / `readonly`).
    #[serde(default)]
    pub is_readonly: bool,

    /// Allocation-free callable (`generis` / `static`).
    #[serde(default)]
    pub is_static: bool,

    /// Source span of the method signature.
    pub span: Span,
}

/// Availability gate attached to a declaration.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirAvailability {
    /// Declaration exists in the source interface, but is not implemented yet.
    NotYet {
        /// Target token such as `rs`, when the gate is target-specific.
        target: Option<Symbol>,

        /// Optional human explanation from the annotation string payload.
        reason: Option<Symbol>,
    },
}

/// Declaration deprecation metadata lowered from `@ faber deprecated` (`la`: `@ faber obsoletum`).
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HirDeprecation {
    /// Optional version introduced (`since` / `ex`).
    pub since: Option<Symbol>,
    /// Optional human explanation (`note` / `ratio`).
    pub note: Option<Symbol>,
    /// Optional replacement hint (`replace` / `pro`).
    pub replace: Option<Symbol>,
    /// Optional target retirement edition name (`retired` / `finis`).
    pub retired: Option<Symbol>,
}

/// Severity level for a module-scoped `@ faber allow/warn/deny(...)` directive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HirDiagnosticLevel {
    /// `@ faber allow(...)` (`la`: `@ faber permitte(...)`).
    Allow,
    /// `@ faber warn(...)` (`la`: `@ faber mone(...)`).
    Warn,
    /// `@ faber deny(...)` (`la`: `@ faber nega(...)`).
    Deny,
}

/// Module-scoped diagnostic policy directive attached to `regio`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirDiagnosticDirective {
    /// Policy level (`allow`, `warn`, `deny`).
    pub level: HirDiagnosticLevel,
    /// Target diagnostic codes or group names in authored order.
    pub targets: Vec<Symbol>,
}

/// Neutral per-module side table carrying structured `@ faber deprecated` metadata
/// and module-scoped `@ faber allow/warn/deny(...)` policy directives across semantic
/// analysis, `FileInterface` extraction, FHIR serialization, and `radix-hir-faber`
/// source re-emission.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct HirDeprecationTable {
    /// Module-level deprecation attached to `regio`, if any.
    #[serde(default)]
    pub module: Option<HirDeprecation>,
    /// Module-level `@ faber allow/warn/deny(...)` policy directives attached to `regio`.
    #[serde(default)]
    pub module_policies: Vec<HirDiagnosticDirective>,
    /// Declaration-level deprecation rows `(def_id, deprecation)` for top-level items,
    /// methods, variants, and interface methods.
    #[serde(default)]
    pub defs: Vec<(DefId, HirDeprecation)>,
    /// Member-level deprecation rows `(owner_def_id, member_name, deprecation)` for struct
    /// fields, struct methods, enum/union variants, and interface methods.
    #[serde(default)]
    pub members: Vec<(DefId, Symbol, HirDeprecation)>,
}

impl HirDeprecationTable {
    /// Return whether no module, policy, declaration, or member rows are recorded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.module.is_none()
            && self.module_policies.is_empty()
            && self.defs.is_empty()
            && self.members.is_empty()
    }

    /// Record or replace declaration-level deprecation metadata for `def_id`.
    pub fn insert_def(&mut self, def_id: DefId, dep: HirDeprecation) {
        if let Some((_, existing)) = self.defs.iter_mut().find(|(id, _)| *id == def_id) {
            *existing = dep;
        } else {
            self.defs.push((def_id, dep));
        }
    }

    /// Record or replace member-level deprecation metadata for `(owner, member)`.
    pub fn insert_member(&mut self, owner: DefId, member: Symbol, dep: HirDeprecation) {
        if let Some((_, _, existing)) = self
            .members
            .iter_mut()
            .find(|(o, m, _)| *o == owner && *m == member)
        {
            *existing = dep;
        } else {
            self.members.push((owner, member, dep));
        }
    }

    /// Look up declaration-level deprecation metadata for `def_id`.
    #[must_use]
    pub fn def(&self, def_id: DefId) -> Option<&HirDeprecation> {
        self.defs
            .iter()
            .find_map(|(id, dep)| (*id == def_id).then_some(dep))
    }

    /// Look up member-level deprecation metadata for `(owner, member)`.
    #[must_use]
    pub fn member(&self, owner: DefId, member: Symbol) -> Option<&HirDeprecation> {
        self.members
            .iter()
            .find_map(|(o, m, dep)| (*o == owner && *m == member).then_some(dep))
    }
}

/// Source alias from a name to a resolved semantic type.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirTypeAlias {
    /// Alias name as interned from source.
    pub name: Symbol,

    /// Declared generic parameters in source order.
    pub type_params: Vec<HirTypeParam>,

    /// The aliased semantic type, already resolved.
    pub ty: TypeId,
}

/// Relational-view schema declaration: `schema Name { columna<T> name [: source] … }`.
///
/// A schema is a partial application-owned relational heading
/// (docs/design/relational-views.md §2): it names only the columns the
/// application needs, and extra source columns stay invisible. The name is a
/// type-namespace identity and is **never** lowered to MIR or any backend
/// leaf. Each column carries five-field metadata (public name, source mapping,
/// Faber type, required/nullability, canonical order) as an ordered row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirSchema {
    /// Schema name (type-namespace identity; never a runtime value).
    pub name: Symbol,

    /// Ordered per-column metadata in canonical source order.
    pub columns: Vec<HirSchemaColumn>,
}

/// One ordered column of a lowered schema — the five-field metadata row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirSchemaColumn {
    /// Schema-facing public name; result rows are keyed by it.
    pub name: Symbol,

    /// Resolved source-column identity: the `name : source` alias row, or the
    /// public name when the alias is absent (identity mapping).
    pub source: Symbol,

    /// Faber type contract as written (`T` or `T ∪ nihil` in the type
    /// position).
    pub ty: TypeId,

    /// Whether the column is nullable — derived from `T ∪ nihil` in the type
    /// position (the lowered type is `Option<T>`).
    pub nullable: bool,

    /// Canonical column order (source order index).
    pub order: u32,
}

/// Computational space declaration (`spatium Name<...> { ... }` or `spatium Name = space_expr`).
///
/// Axes preserve declaration order in `axes` separately from `axis_lookup` (`name -> DefId`).
/// Predicates, methods, and domain algebra operands remain unexpanded.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirSpaceDecl {
    /// Declared space name as interned from source.
    pub name: Symbol,

    /// Declared generic parameters in source order.
    pub type_params: Vec<HirTypeParam>,

    /// Witness markers corresponding to `type_params`.
    pub witness_kinds: Vec<Option<radix_syntax::SpaceParamKind>>,

    /// Immutable family value parameters in declaration order.
    pub value_params: Vec<HirParam>,

    /// Derived domain algebra expression (`spatium Name = space_expr`), when present.
    pub derived: Option<HirSpaceExpr>,

    /// Ordered coordinate axes in declaration order.
    pub axes: Vec<HirSpaceAxis>,

    /// Lookup map from axis name to its resolved `DefId`, separate from declaration order.
    pub axis_lookup: FxHashMap<Symbol, DefId>,

    /// Stacked positive (`cum`/`with`) and negative (`sine`/`without`) constraints in order.
    pub constraints: Vec<HirSpaceConstraint>,

    /// Zero-argument expression methods in declaration order.
    pub methods: Vec<HirSpaceMethod>,

    /// Lookup map from method name to its resolved `DefId`.
    pub method_lookup: FxHashMap<Symbol, DefId>,
}

/// One ordered typed coordinate axis in a `spatium` declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirSpaceAxis {
    /// Resolved definition identity of this axis.
    pub def_id: DefId,

    /// Axis coordinate name as interned from source.
    pub name: Symbol,

    /// Resolved coordinate type (`magnitudo` / `size` or an ordinary type).
    pub ty: TypeId,

    /// Finite domain expression after `∈`, lowered without expanding combinations.
    pub domain: HirExpression,

    /// Source-level annotations attached to this axis.
    pub annotations: Vec<HirAnnotation>,

    /// Zero-based declaration position matching `HirSpaceDecl::axes`.
    pub order: u32,

    /// Source span of the axis declaration.
    pub span: Span,
}

/// One constraint predicate in a `spatium` declaration or inline refinement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirSpaceConstraint {
    /// Whether the constraint is positive (`cum`/`with`) or negative (`sine`/`without`).
    pub polarity: SpaceConstraintPolarity,

    /// Source-level annotations attached to this constraint.
    pub annotations: Vec<HirAnnotation>,

    /// Boolean predicate expression for this constraint.
    pub predicate: HirExpression,

    /// Source span of the constraint.
    pub span: Span,
}

/// One zero-argument expression method in a `spatium` declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirSpaceMethod {
    /// Resolved definition identity of this method.
    pub def_id: DefId,

    /// Method name as interned from source.
    pub name: Symbol,

    /// Resolved explicit result type.
    pub ret_ty: TypeId,

    /// Expression body after `∴`.
    pub body: HirExpression,

    /// Source-level annotations attached to this method.
    pub annotations: Vec<HirAnnotation>,

    /// Source span of the method declaration.
    pub span: Span,

    /// Resolved `DefId`s of enclosing space axes referenced by this method.
    #[serde(default)]
    pub axis_deps: Vec<DefId>,
}

/// Lowered computational space domain algebra expression (`space_expr`).
///
/// Named references carry resolved `DefId`s; algebra operands (`×`, `∩`, `∪`, `∖`)
/// and refinements remain structured without expanding point combinations.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirSpaceExpr {
    /// Node identity for analyses attaching facts to space expressions.
    pub id: HirId,

    /// Expression kind.
    pub kind: HirSpaceExprKind,

    /// Source span covering this space expression.
    pub span: Span,
}

/// Lowered forms of a computational space expression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HirSpaceExprKind {
    /// Resolved reference to a named space declaration (`Patch`, `pkg.Patch`).
    Named {
        /// Resolved space declaration identity (`None` on recovery after an error).
        def_id: Option<DefId>,
        /// Authored path segments in source order (`["Patch"]` or `["pkg", "Patch"]`).
        path: Vec<Symbol>,
    },
    /// Parenthesized grouping (`(A ∪ B)`).
    Paren(Box<HirSpaceExpr>),
    /// Postfix generic specialization (`Patch<size 8>`, `Patch<16, 3>`).
    Specialize {
        /// Base space expression being specialized.
        base: Box<HirSpaceExpr>,
        /// Applied generic arguments in source order.
        args: Vec<AppliedArg>,
    },
    /// Postfix inline constraint refinement (`Patches { with edge ≼ 4 }`).
    Refine {
        /// Base space expression being refined.
        base: Box<HirSpaceExpr>,
        /// Lowered inline constraint list in order.
        constraints: Vec<HirSpaceConstraint>,
    },
    /// Binary set-algebra operation (`A × B`, `A ∩ B`, `A ∪ B`, `A ∖ B`).
    Binary {
        /// Left operand.
        left: Box<HirSpaceExpr>,
        /// Binary space operator.
        op: SpaceBinOp,
        /// Right operand.
        right: Box<HirSpaceExpr>,
    },
    /// Finite total functions from the domain to the codomain.
    Mapping {
        /// Input space.
        domain: Box<HirSpaceExpr>,
        /// Output space.
        codomain: Box<HirSpaceExpr>,
    },
    /// Directed relation domain with ordered endpoint syntax.
    Relation {
        /// Left endpoint.
        left: Box<HirSpaceExpr>,
        /// Right endpoint.
        right: Box<HirSpaceExpr>,
    },
    /// Application of a family to scoped value witnesses.
    Apply {
        /// Family expression.
        base: Box<HirSpaceExpr>,
        /// Authored argument expressions.
        args: Vec<HirExpression>,
    },
    /// Dependent sum or product binder (`∑ t ∈ Team { Roster(t) }`, `∏ t ∈ Team { Roster(t) }`).
    Binder {
        /// Whether this binder is a dependent sum (`∑`) or product (`∏`).
        op: radix_syntax::SpaceBinderOp,
        /// Fresh definition identity assigned to the scoped binder.
        binder_def_id: DefId,
        /// Authored binder identifier name.
        binder: Symbol,
        /// Source span of the binder declaration identifier.
        binder_span: Span,
        /// Base domain space expression (outside `binder`'s scope).
        domain: Box<HirSpaceExpr>,
        /// Fiber domain space expression (with `binder` in scope).
        body: Box<HirSpaceExpr>,
    },
}

impl HirSpaceExpr {
    /// Convert this lowered space expression into a semantic [`radix_types::SpaceRef`],
    /// returning `None` when any nested named reference failed to resolve.
    #[must_use]
    pub fn to_space_ref(&self) -> Option<radix_types::SpaceRef> {
        match &self.kind {
            HirSpaceExprKind::Named {
                def_id: Some(id), ..
            } => Some(radix_types::SpaceRef::Named(*id)),
            HirSpaceExprKind::Named { def_id: None, .. } => None,
            HirSpaceExprKind::Paren(inner) => inner.to_space_ref(),
            HirSpaceExprKind::Apply { base, .. } => Some(radix_types::SpaceRef::Apply {
                base: Box::new(base.to_space_ref()?),
                span: (self.span.start, self.span.end),
            }),
            HirSpaceExprKind::Binder {
                op, domain, body, ..
            } => Some(radix_types::SpaceRef::Binder {
                op: *op,
                domain: Box::new(domain.to_space_ref()?),
                body: Box::new(body.to_space_ref()?),
                span: (self.span.start, self.span.end),
            }),
            HirSpaceExprKind::Specialize { base, args } => {
                Some(radix_types::SpaceRef::Specialize {
                    base: Box::new(base.to_space_ref()?),
                    args: args.clone(),
                })
            }
            HirSpaceExprKind::Refine { base, .. } => Some(radix_types::SpaceRef::Refine {
                base: Box::new(base.to_space_ref()?),
                span: (self.span.start, self.span.end),
            }),
            HirSpaceExprKind::Binary { left, op, right } => Some(radix_types::SpaceRef::Binary {
                left: Box::new(left.to_space_ref()?),
                op: *op,
                right: Box::new(right.to_space_ref()?),
            }),
            HirSpaceExprKind::Mapping { domain, codomain } => {
                Some(radix_types::SpaceRef::Mapping {
                    domain: Box::new(domain.to_space_ref()?),
                    codomain: Box::new(codomain.to_space_ref()?),
                })
            }
            HirSpaceExprKind::Relation { left, right } => Some(radix_types::SpaceRef::Relation {
                left: Box::new(left.to_space_ref()?),
                right: Box::new(right.to_space_ref()?),
            }),
        }
    }
}

/// Top-level constant declaration.
///
/// The value remains an expression because constant evaluation and type
/// compatibility are later-phase responsibilities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirConst {
    /// Constant name as interned from source.
    pub name: Symbol,

    /// Explicit constant type, when declared.
    pub ty: Option<TypeId>,

    /// The constant's value expression.
    pub value: HirExpression,

    /// Whether the source declaration permits mutation.
    pub mutable: bool,

    /// Whether the initializer should be awaited.
    pub is_await: bool,

    /// Present for a module-level constant (`const T X = e` / la `fixum`);
    /// absent for a top-level `fixum`/`varia` store, which semantic analysis
    /// rejects rather than treating as implicit runtime state. After semantic
    /// analysis its `value` is the compile-time folded constant.
    #[serde(default)]
    pub statica: Option<HirStatic>,
}

/// Module-constant facts for a top-level [`HirConst`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirStatic {
    /// The authored initializer, kept only when constant folding replaced
    /// `value`. Faber re-emission prints it so formatting never rewrites the
    /// source; every other consumer reads the folded `value`.
    pub authored: Option<Box<HirExpression>>,

    /// The constant was declared with the static `const size` / `fixum magnitudo` form.
    /// This source-form witness distinguishes it from an ordinary numeric module constant.
    #[serde(default)]
    pub size_decl: bool,
}

/// Import declaration retained after package/library resolution.
///
/// Import items introduce definitions into the local semantic surface. Keeping
/// the declaration in HIR lets later diagnostics and generated metadata refer
/// back to the source import instead of losing that boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirImport {
    /// Import specifier exactly as spelled in source.
    pub path: Symbol,

    /// Source visibility marker for the imported names.
    pub visibility: Visibility,

    /// Named items introduced by the import.
    pub items: Vec<HirImportItem>,

    /// Selective import (`importa ex "…" sit { member [ut local], … }`).
    ///
    /// When true, `items` are ordered caller-owned value bindings (functions
    /// and consts), not namespace members: `name` is the exported spelling and
    /// `alias` the caller-owned local when one was spelled. Legacy namespace
    /// imports keep `false` and their existing item shape.
    #[serde(default)]
    pub selective: bool,

    /// Target word of a target-native import (`import python "math" m`).
    ///
    /// When set, `path` is the target's own module specifier, copied
    /// verbatim, and every item binds a trusted `ignotum` value. The program
    /// is bound to that target.
    #[serde(default)]
    pub target: Option<Symbol>,
}

/// One binding introduced by an import declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirImportItem {
    /// Definition identity of the imported binding in this program.
    pub def_id: DefId,

    /// Exported/source name.
    pub name: Symbol,

    /// Local alias, when the import renames the item.
    pub alias: Option<Symbol>,
}

// ---------------------------------------------------------------------------
// Blocks and statements
// ---------------------------------------------------------------------------

/// Breakable scope kind for [`HirBlock::breakable`].
///
/// Loops (`itera`) use expression-level lowering and do not set this field.
/// `fac` statement and closure bodies do.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirBreakableKind {
    /// `fac { }` try body (not the `cape` handler).
    Do,
    /// `fac omnia { }` try body: the legacy spelling, with the same breakable
    /// semantics as `FacBatch`; the marker stays in HIR for re-emission and
    /// enables deferred delivery of recoverable kernel errors to the owning
    /// handler.
    DoAll,
    /// `fac gregatim { }` (en `do batch`) try body: same delivery semantics as
    /// `FacOmnia`, while preserving the authored modifier for re-emission.
    DoBatch,
    /// `fac machina { }` (en `do device`) try body: a checked device-resident
    /// region. It is a breakable scope like `Fac` and lowers exactly as
    /// `FacOmnia` in V0.
    DoDevice,
    /// `fac idonea` (en `do eligible`): active-execution permission for proved
    /// device variants, with regular `fac` fault delivery.
    DoEligible,
}

impl HirBreakableKind {
    /// Typed keyword identity of the modifier the authored `fac` carried, for the
    /// re-emitter (`omnia`, `gregatim`, `machina`, or `idonea`); `None` for a plain `fac`.
    #[must_use]
    pub const fn fac_modifier_id(self) -> Option<radix_lexer::KeywordId> {
        match self {
            Self::Do => None,
            Self::DoAll => Some(radix_lexer::KeywordId::Omnia),
            Self::DoBatch => Some(radix_lexer::KeywordId::Gregatim),
            Self::DoDevice => Some(radix_lexer::KeywordId::Machina),
            Self::DoEligible => Some(radix_lexer::KeywordId::Idonea),
        }
    }

    /// Latin keyword key of the modifier the authored `fac` carried, for the
    /// re-emitter (`omnia`, `gregatim`, `machina`, or `idonea`); `None` for a plain `fac`.
    #[must_use]
    pub const fn fac_modifier_key(self) -> Option<&'static str> {
        match self.fac_modifier_id() {
            Some(id) => Some(id.canonical_key()),
            None => None,
        }
    }

    /// Whether this modifier defers recoverable kernel-error delivery in a
    /// handled block (`omnia`, `gregatim`, and the existing `machina` region).
    /// Delivery can occur before block exit, including when a host read
    /// synchronizes device data.
    #[must_use]
    pub fn defers_faults(self) -> bool {
        matches!(self, Self::DoAll | Self::DoBatch | Self::DoDevice)
    }

    /// Whether the block is a device region (`fac machina`).
    #[must_use]
    pub fn is_device_region(self) -> bool {
        matches!(self, Self::DoDevice)
    }

    /// Whether this marks active eligibility permission (never fault deferral).
    #[must_use]
    pub fn is_eligibility_region(self) -> bool {
        matches!(self, Self::DoEligible)
    }
}

/// Ordered statement block with an optional trailing expression.
///
/// HIR keeps expression-position blocks and statement-position blocks in one
/// shape. Typecheck decides whether the trailing expression contributes a value
/// in its context.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HirBlock {
    /// Statements in source order.
    pub statements: Vec<HirStatement>,

    /// Optional tail expression.
    pub expr: Option<Box<HirExpression>>,

    /// Source span covering the block.
    pub span: Span,

    /// Compile-time discipline, non-default only on authored `fac` bodies,
    /// independently of `breakable`.
    pub discipline: DoDiscipline,

    /// When set, `rumpe` may exit this block before its syntactic end.
    pub breakable: Option<HirBreakableKind>,

    /// Structural end anchor for an authored executable block.
    ///
    /// Present only when the block was lowered from an authored executable
    /// `BlockStmt` boundary; compiler-synthesized blocks carry no authored
    /// end. The end is presentation structure, not a statement: visitors must
    /// never count it or recurse into it, and it never lowers to a no-op.
    pub end: Option<HirBlockEnd>,
}

impl HirBlock {
    /// Block with no breakable scope (default for most lowered blocks).
    #[must_use]
    pub fn simple(
        statements: Vec<HirStatement>,
        expr: Option<Box<HirExpression>>,
        span: Span,
    ) -> Self {
        Self {
            statements,
            expr,
            span,
            discipline: DoDiscipline::default(),
            breakable: None,
            end: None,
        }
    }
}

/// Statement node with stable analysis identity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirStatement {
    /// Statement identity for analysis tables.
    pub id: HirId,

    /// Which statement this is.
    pub kind: HirStatementKind,

    /// Source span for diagnostics.
    pub span: Span,
}

/// Statement taxonomy after syntax normalization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HirStatementKind {
    /// Local binding declaration.
    Local(HirLocal),

    /// Expression used for effects.
    Expr(HirExpression),

    /// Function return with optional value.
    Return(Option<HirExpression>),

    /// End the current lane iteration, without returning from the function.
    ReturnThread(Option<HirExpression>),

    /// Advance the innermost carried reduction with the next state value (`return v`).
    ReduceNext(HirExpression),

    /// End the innermost carried reduction and yield its incoming state (`stop`).
    ReduceStop,

    /// Legacy source-shape stop carrier; consumers reject it rather than lowering `ReduceStop`.
    UnsupportedReduceStop,

    /// Loop break, with optional coordinate-targeted destination.
    Break(Option<HirControlTarget>),

    /// Loop continue, with optional coordinate-targeted destination.
    Continue(Option<HirControlTarget>),

    /// Explicit no-op.
    Pass,

    /// Postfix increment/decrement statement (`place ↑` / `place ↓`).
    IncDec(HirIncDec),

    /// Source-ordered guard section (`custodi { si ... }`).
    Guard(HirGuard),
}

/// Targeted loop-control destination attached to a targeted `break` or `continue`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirControlTarget {
    /// Authored coordinate bindings in source order (non-empty).
    pub coordinates: Vec<(DefId, Symbol)>,
    /// Semantic destination resolved by typecheck (`None` before typecheck or when invalid).
    pub target_id: Option<crate::ControlTargetId>,
}

/// Guard section made of sequential early-exit clauses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirGuard {
    /// Guard clauses in authored order; downstream control flow decides how a
    /// taken guard exits the section.
    pub clauses: Vec<HirGuardClause>,
}

/// One `si` clause inside a `custodi` section.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirGuardClause {
    /// Guard condition.
    pub cond: HirExpression,

    /// Body executed when the guard condition is true.
    pub body: HirBlock,

    /// Source span of the clause.
    pub span: Span,
}

/// Postfix increment or decrement of a mutable `numerus` place.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirIncDec {
    /// Assignment target evaluated once for read-modify-write.
    pub target: HirExpression,

    /// Increment (`↑`) or decrement (`↓`).
    pub op: HirIncDecOp,
}

/// Direction of a postfix increment/decrement.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum HirIncDecOp {
    /// `↑`.
    Inc,

    /// `↓`.
    Dec,
}

/// Source spelling and evaluation mode of a local size declaration.
///
/// The declaration is either an ordinary local, a runtime size lift, or a
/// compile-time size constant. Keeping these states together avoids an
/// invalid `size_static` flag on a non-size declaration.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum HirLocalSize {
    /// This local is not declared using `size` / `magnitudo`.
    #[default]
    None,

    /// Runtime `let size N ← e` form.
    Runtime,

    /// Static `const size N = 3` form.
    Static,
}

impl HirLocalSize {
    /// Whether this is one of the source-level size declaration forms.
    #[must_use]
    pub const fn is_decl(self) -> bool {
        matches!(self, Self::Runtime | Self::Static)
    }

    /// Whether this is the compile-time size declaration form.
    #[must_use]
    pub const fn is_static(self) -> bool {
        matches!(self, Self::Static)
    }
}

/// Local binding introduced inside a block.
///
/// The optional type distinguishes explicit annotations from inference. The
/// initializer remains an expression so typecheck can establish the final local
/// type from annotation, initializer, or both.
#[derive(Debug, Clone, PartialEq)]
pub struct HirLocal {
    /// Definition identity of the local binding.
    pub def_id: DefId,

    /// Local name as interned from source.
    pub name: Symbol,

    /// Explicit local type annotation, if present.
    pub ty: Option<TypeId>,

    /// Initializer expression, if present.
    pub init: Option<HirExpression>,

    /// Whether the source declaration permits mutation.
    pub mutable: bool,

    /// Whether the initializer should be awaited.
    pub is_await: bool,

    /// Binding is initialized by runtime/entry effects before any user statement.
    pub runtime_provided: bool,

    /// Set by typecheck on an await-binding whose awaited value narrows into
    /// the declared slot. The stored value is the awaited
    /// result, which has no expression node, so the store rides the local:
    /// after the await, the value is checked against the slot under its
    /// policy (trap, `wrapping` reduce, `saturating` clamp). `None` when the
    /// result is assignable to the slot.
    pub await_store: Option<HirStoreSite>,

    /// Source declared this binding with the `size` (la `magnitudo`) form.
    /// Static versus runtime spelling is represented by [`HirLocalSize`].
    pub size: HirLocalSize,
}

impl Serialize for HirLocal {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let mut state = serializer.serialize_struct("HirLocal", 10)?;
        state.serialize_field("def_id", &self.def_id)?;
        state.serialize_field("name", &self.name)?;
        state.serialize_field("ty", &self.ty)?;
        state.serialize_field("init", &self.init)?;
        state.serialize_field("mutable", &self.mutable)?;
        state.serialize_field("is_await", &self.is_await)?;
        state.serialize_field("runtime_provided", &self.runtime_provided)?;
        state.serialize_field("await_store", &self.await_store)?;
        // Retain the established artifact field names and shape while the
        // in-memory representation uses the three-state size declaration.
        state.serialize_field("size_decl", &self.size.is_decl())?;
        state.serialize_field("size_static", &self.size.is_static())?;
        state.end()
    }
}

impl<'de> Deserialize<'de> for HirLocal {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct LocalVisitor;

        impl<'de> serde::de::Visitor<'de> for LocalVisitor {
            type Value = HirLocal;

            fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                formatter.write_str("a HIR local")
            }

            fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                let mut def_id = None;
                let mut name = None;
                let mut ty = None;
                let mut init = None;
                let mut mutable = None;
                let mut is_await = None;
                let mut runtime_provided = None;
                let mut await_store = None;
                let mut size_decl = None;
                let mut size_static = None;

                macro_rules! read_field {
                    ($slot:ident, $field:literal) => {{
                        if $slot.is_some() {
                            return Err(serde::de::Error::duplicate_field($field));
                        }
                        $slot = Some(map.next_value()?);
                    }};
                }

                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "def_id" => read_field!(def_id, "def_id"),
                        "name" => read_field!(name, "name"),
                        "ty" => read_field!(ty, "ty"),
                        "init" => read_field!(init, "init"),
                        "mutable" => read_field!(mutable, "mutable"),
                        "is_await" => read_field!(is_await, "is_await"),
                        "runtime_provided" => read_field!(runtime_provided, "runtime_provided"),
                        "await_store" => read_field!(await_store, "await_store"),
                        "size_decl" => read_field!(size_decl, "size_decl"),
                        "size_static" => read_field!(size_static, "size_static"),
                        _ => {
                            let _: serde::de::IgnoredAny = map.next_value()?;
                        }
                    }
                }

                let size_static = size_static.unwrap_or(false);
                let size_decl = size_decl.unwrap_or(false);
                let size = if size_static {
                    HirLocalSize::Static
                } else if size_decl {
                    HirLocalSize::Runtime
                } else {
                    HirLocalSize::None
                };
                Ok(HirLocal {
                    def_id: def_id.ok_or_else(|| serde::de::Error::missing_field("def_id"))?,
                    name: name.ok_or_else(|| serde::de::Error::missing_field("name"))?,
                    ty: ty.ok_or_else(|| serde::de::Error::missing_field("ty"))?,
                    init: init.ok_or_else(|| serde::de::Error::missing_field("init"))?,
                    mutable: mutable.ok_or_else(|| serde::de::Error::missing_field("mutable"))?,
                    is_await: is_await
                        .ok_or_else(|| serde::de::Error::missing_field("is_await"))?,
                    runtime_provided: runtime_provided
                        .ok_or_else(|| serde::de::Error::missing_field("runtime_provided"))?,
                    await_store: await_store
                        .ok_or_else(|| serde::de::Error::missing_field("await_store"))?,
                    size,
                })
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let def_id = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(0, &self))?;
                let name = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(1, &self))?;
                let ty = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(2, &self))?;
                let init = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(3, &self))?;
                let mutable = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(4, &self))?;
                let is_await = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(5, &self))?;
                let runtime_provided = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(6, &self))?;
                let await_store = seq
                    .next_element()?
                    .ok_or_else(|| serde::de::Error::invalid_length(7, &self))?;
                let size_decl: bool = seq.next_element()?.unwrap_or(false);
                let size_static: bool = seq.next_element()?.unwrap_or(false);
                let size = if size_static {
                    HirLocalSize::Static
                } else if size_decl {
                    HirLocalSize::Runtime
                } else {
                    HirLocalSize::None
                };
                Ok(HirLocal {
                    def_id,
                    name,
                    ty,
                    init,
                    mutable,
                    is_await,
                    runtime_provided,
                    await_store,
                    size,
                })
            }
        }

        deserializer.deserialize_struct(
            "HirLocal",
            &[
                "def_id",
                "name",
                "ty",
                "init",
                "mutable",
                "is_await",
                "runtime_provided",
                "await_store",
                "size_decl",
                "size_static",
            ],
            LocalVisitor,
        )
    }
}

impl HirLocal {
    /// The stored value of a narrowing await-binding, as one expression a
    /// backend can emit through its ordinary checked-narrowing path:
    /// `Conversio { implicit, source: ReturnAwait(init) }` targeting the slot.
    /// `None` when the local carries no [`HirLocal::await_store`].
    ///
    /// The synthetic nodes reuse the initializer's own node unchanged; their
    /// ids are outside the range the lowering assigns, so no per-node plan
    /// keyed on an id matches them.
    #[must_use]
    pub fn await_store_init(&self, types: &radix_types::TypeTable) -> Option<HirExpression> {
        let site = self.await_store.clone()?;
        let init = self.init.as_ref()?;
        let slot = self.ty?;
        let future = init.ty?;
        let awaited = match types.get(future) {
            radix_types::Type::Promise(inner) | radix_types::Type::PromiseFailable(inner, _) => {
                *inner
            }
            _ => return None,
        };
        let awaited_expr = HirExpression {
            id: HirId(u32::MAX),
            kind: HirExpressionKind::ReturnAwait(Box::new(init.clone())),
            ty: Some(awaited),
            span: init.span,
        };
        Some(HirExpression {
            id: HirId(u32::MAX - 1),
            kind: HirExpressionKind::Conversion {
                source: Box::new(awaited_expr),
                target: HirConversionTarget::Type(slot),
                params: Vec::new(),
                recovery: None,
                route: None,
                implicit: Some(site),
            },
            ty: Some(slot),
            span: init.span,
        })
    }
}

/// Expression node with stable identity, optional type facts, and source span.
///
/// The `ty` slot is analysis-owned. Lowering may seed it when the expression
/// syntax carries an unavoidable type reference, but downstream consumers should
/// expect `None` until typecheck has run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirExpression {
    /// Expression identity for analysis tables.
    pub id: HirId,

    /// Which expression this is.
    pub kind: HirExpressionKind,

    /// Type established by typecheck, or absent before analysis.
    pub ty: Option<TypeId>,

    /// Source span for diagnostics.
    pub span: Span,
}

impl HirExpression {
    /// Replace this expression with a computed width constant, preserving its
    /// identity and span. `inner_id` must be fresh when a negative integer
    /// requires a unary expression. Unsupported widths or members leave it unchanged.
    #[must_use]
    pub fn rewrite_width_constant(
        &mut self,
        width: radix_types::NumericWidth,
        member: &str,
        ty: TypeId,
        inner_id: HirId,
    ) -> bool {
        use radix_types::numeric_width::{WidthConstant, width_constant};

        let Some(value) = width_constant(width, member) else {
            return false;
        };
        let kind = match value {
            WidthConstant::Integer(value) => {
                let mag = value.unsigned_abs();
                let literal = match u64::try_from(mag) {
                    Ok(magnitude) => HirExpressionKind::Literal(HirLiteral::Int(magnitude)),
                    Err(_) => HirExpressionKind::Literal(HirLiteral::BigInt(
                        mag.to_string().into_boxed_str(),
                    )),
                };
                if value < 0 {
                    HirExpressionKind::Unary(
                        HirUnOp::Neg,
                        Box::new(HirExpression {
                            id: inner_id,
                            kind: literal,
                            ty: Some(ty),
                            span: self.span,
                        }),
                    )
                } else {
                    literal
                }
            }
            WidthConstant::BigInteger(value) => {
                let neg = value.is_negative();
                let mag = value.abs();
                let literal = HirExpressionKind::Literal(HirLiteral::BigInt(
                    mag.to_string().into_boxed_str(),
                ));
                if neg {
                    HirExpressionKind::Unary(
                        HirUnOp::Neg,
                        Box::new(HirExpression {
                            id: inner_id,
                            kind: literal,
                            ty: Some(ty),
                            span: self.span,
                        }),
                    )
                } else {
                    literal
                }
            }
            WidthConstant::FloatBits(bits) => {
                HirExpressionKind::Literal(HirLiteral::Float(f64::from_bits(bits)))
            }
        };
        self.kind = kind;
        self.ty = Some(ty);
        true
    }

    /// Whether evaluating this expression can have no observable effect —
    /// no call, no trap, no allocation-visible state: a literal, a resolved
    /// path, or a unary operator over a literal (`-1`).
    ///
    /// WHY: short-circuiting operators (`vel`) may evaluate such an operand
    /// eagerly without changing program meaning, which keeps backends free
    /// to emit a single select/`unwrap_or` for the common constant fallback
    /// instead of a branch.
    #[must_use]
    pub fn is_effect_free_operand(&self) -> bool {
        match &self.kind {
            HirExpressionKind::Literal(_) | HirExpressionKind::Path(_) => true,
            HirExpressionKind::Unary(_, operand) => {
                matches!(operand.kind, HirExpressionKind::Literal(_))
            }
            _ => false,
        }
    }
}

/// Key expressions of a grouped reduction's `per` / `pro` clause.
///
/// WHY: `per [i, j]` is a bracketed coordinate list and `per k` is the
/// one-key case, so `per k` and `per [k]` name the same single key. A spread
/// element yields its inner expression; typecheck refuses it, so later passes
/// only see plain keys.
#[must_use]
pub fn reduction_group_keys(group: &HirExpression) -> Vec<&HirExpression> {
    match &group.kind {
        HirExpressionKind::Array(elements) => elements
            .iter()
            .filter_map(|element| match element {
                HirArrayElement::Expr(expr) | HirArrayElement::Spread(expr) => Some(expr),
                HirArrayElement::Infer(_) => None,
            })
            .collect(),
        _ => vec![group],
    }
}

/// Indices into `coordinates` of the coordinates a grouped reduction reduces.
///
/// WHY: a source coordinate is KEPT when it appears as a plain key, every
/// other coordinate is REDUCED. A bare coordinate name such as `pro [i]`
/// lowers to `HirExpressionKind::Path(DefId)`; a composed key (an index
/// expression, a field read) names no coordinate and keeps them all. The
/// returned indices are ascending.
#[must_use]
pub fn reduction_reduced_coordinates(
    coordinates: &[(DefId, Symbol)],
    group: &HirExpression,
) -> Vec<usize> {
    let keys = reduction_group_keys(group);
    coordinates
        .iter()
        .enumerate()
        .filter_map(|(index, (coordinate, _name))| {
            let kept = keys.iter().any(|key| {
                matches!(
                    key.kind,
                    HirExpressionKind::Path(key_def) if key_def == *coordinate
                )
            });
            (!kept).then_some(index)
        })
        .collect()
}

/// Function or method call argument.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirCallArg {
    /// Source field name for named construction forms such as `finge`.
    pub name: Option<Symbol>,

    /// Whether the source argument used `sparge`.
    pub spread: bool,

    /// Call-site access marker written on this argument, when present.
    #[serde(default)]
    pub marker: Option<HirArgMarker>,

    /// The argument expression itself.
    pub expr: HirExpression,

    /// Source span of the argument.
    pub span: Span,
}

/// Access marker written at a call argument (`ref x`, `mut x`, `own x`, `copy x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirArgMarker {
    /// `ref` / `de`: the explicit spelling of the read-only default.
    Ref,
    /// `mut` / `in`.
    Mut,
    /// `own`.
    Own,
    /// `copy`.
    Copy,
    /// `axis`: the number names an axis. A second kind of marker (what a
    /// number means, not how a value is passed).
    Axis,
}

/// Recoverable error handler binding and body.
///
/// `cape` introduces a binding for the recovered value. HIR records that binding
/// as a normal definition so visitors and typecheck see the handler scope
/// without special-case name resolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirCatch {
    /// Definition introduced for the caught value.
    pub binding_def_id: DefId,

    /// Name the handler body uses for the caught value.
    pub binding_name: Symbol,

    /// Declared or inferred binding type.
    pub binding_ty: Option<TypeId>,

    /// Handler body.
    pub body: HirBlock,

    /// Source span of the `cape` clause.
    pub span: Span,
}

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

/// One additional source in an authored lockstep reduction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirReductionLockstep {
    /// The additional collection, lowered in the enclosing scope.
    pub source: HirExpression,

    /// The element binder paired with this source and visible in the reduction body.
    pub binding: (DefId, Symbol),

    /// Hidden raw-element binder paired with a converted lockstep binder's prelude local.
    pub raw_binding: Option<(DefId, Symbol)>,
}

/// Authored thread directive for a reduction or scan.
///
/// `Ordered` fixes the combination order without constraining contraction in
/// the body. Cooperative groups are loop directives, not reduction directives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirFilumDirective {
    /// Use the default combination order.
    Lane,
    /// Use a defined combination order.
    Ordered,
}

/// Authored thread execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirFilumMode {
    /// Independent lanes.
    Lane,
    /// Cooperative group (not yet lowered).
    Group,
}

/// Authored mode and the domain shared by a comma-separated loop head.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirFilum {
    /// Authored directive word.
    pub mode: HirFilumMode,
    /// Domain unique within this lowering run.
    pub domain: u32,
}

/// Expression taxonomy after AST-to-HIR normalization.
///
/// Variants preserve language intent rather than backend strategy. For example,
/// optional chaining, non-null assertions, conversion, and recoverable handling
/// remain explicit here so typecheck can enforce Faber semantics before MIR or
/// codegen chooses a target representation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HirExpressionKind {
    /// Resolved path to a definition.
    Path(DefId),

    /// Literal value.
    Literal(HirLiteral),

    /// Contextual empty value: `vacua`.
    Empty,

    /// Binary operator application; operands keep source order.
    Binary(HirBinOp, Box<HirExpression>, Box<HirExpression>),

    /// Unary operator application.
    Unary(HirUnOp, Box<HirExpression>),

    /// Direct call: callee expression, explicit type arguments, arguments in
    /// source order, and the error-conversion arm typecheck may select to
    /// propagate a failable call's error into the enclosing function's error
    /// channel. Lowering itself never selects an arm; it always passes
    /// `None`.
    Call(
        Box<HirExpression>,
        Vec<TypeId>,
        Vec<HirCallArg>,
        Option<DefId>,
    ),

    /// Postfix gradient selection: `call(...) ∇` or `call(...) ∇ [places]`.
    ///
    /// Dedicated node, not a unary operation: it preserves the forward
    /// expression and the ordered selector expressions whose adjoints are
    /// requested. The bare form has an empty selector list (every eligible
    /// argument, in call order). Semantic analysis resolves the call to an
    /// eligible differentiable forward and the selectors to direct call
    /// argument places.
    Gradient {
        /// The forward call whose adjoints are requested.
        call: Box<HirExpression>,

        /// Ordered selector expressions; empty for the bare form (every
        /// eligible argument, in call order).
        selected_arguments: Vec<HirExpression>,
    },

    /// Method call normalized from receiver syntax: receiver expression,
    /// method name, explicit type arguments, arguments in source order, and
    /// the same optional error-conversion arm as [`Self::Call`].
    MethodCall(
        Box<HirExpression>,
        Symbol,
        Vec<TypeId>,
        Vec<HirCallArg>,
        Option<DefId>,
    ),

    /// Member access (`place.member`).
    Field(Box<HirExpression>, Symbol),

    /// Index access (`place[index]`).
    Index(Box<HirExpression>, Box<HirExpression>),

    /// Optional chaining for null-safe member, index, or call access.
    OptionalChain(Box<HirExpression>, HirOptionalChainKind),

    /// Non-null assertion for member, index, or call access.
    NonNull(Box<HirExpression>, HirNonNullKind),

    /// Block in expression position; its value is the block's tail expression.
    Block(HirBlock),

    /// Conditional expression or statement form.
    If {
        /// Branch condition.
        cond: Box<HirExpression>,

        /// Body of the `ergo` arm.
        then_block: HirBlock,

        /// `cape` handler attached directly to the then arm, when authored.
        then_catch: Option<Box<HirCatch>>,

        /// `secus` body, when authored.
        else_block: Option<HirBlock>,
    },

    /// Pattern or value dispatch (`discerne`, or `elige` normalized to one subject).
    ///
    /// `exhaustive` carries the source-level `omnia` marker: when set, the
    /// exhaustiveness pass forbids catchall arms and requires a single enum
    /// scrutinee so every variant is named explicitly. `elige` always sets
    /// this to `false` (value dispatch has no variant set to enumerate).
    Match {
        /// Subject expressions in source order; an arm's patterns match
        /// positions against this sequence.
        scrutinees: Vec<HirExpression>,

        /// Arms in source order.
        arms: Vec<HirMatchArm>,

        /// Source `omnia` marker (see the variant documentation above).
        exhaustive: bool,
    },

    /// Compile-time dispatch over a bounded `via` policy parameter (`discerne P { ... }`).
    ///
    /// Exhaustiveness and bare-member validity are checked at definition time against
    /// `param`'s resolved policy domain. Specialization folds this node into the matching
    /// arm's body, dropping dead arms so zero runtime branches reach host or device codegen.
    PolicyDispatch {
        /// Enclosing `via` policy parameter name.
        param: Symbol,

        /// Source span of the policy parameter subject.
        param_span: Span,

        /// Arms in source order (including any trailing `ceterum` default arm).
        arms: Vec<HirPolicyDispatchArm>,

        /// Source `omnia` marker when written (`discerne omnia P { ... }`).
        exhaustive: bool,
    },

    /// Compile-time boolean predicate comparing a bounded `via` policy parameter to a
    /// bare domain member (`P ≡ a` / `P ≢ a`).
    ///
    /// Valid in boolean expression positions such as `si` and `✓ ✗`. Specialization folds
    /// this node to a boolean literal (`verum` / `falsum`) and drops dead enclosing branches.
    PolicyTest {
        /// Enclosing `via` policy parameter name.
        param: Symbol,

        /// Bare domain member name compared against `param`.
        member: Symbol,

        /// `true` for `≢` (not equal), `false` for `≡` (equal).
        negated: bool,

        /// Source span of the bare member identifier.
        member_span: Span,
    },

    /// Iteration loop with coordinate and element bindings introduced by the loop head.
    For {
        /// Iteration source mode.
        mode: HirForMode,
        /// Coordinate bindings from the optional `apud` clause.
        coordinates: Vec<(DefId, Symbol)>,
        /// Authored `thread lane` or `thread group` directive (`filum_clause`), carried as data,
        /// not a binding: it defines no name and nothing enters the body
        /// scope. The domain id is minted by lowering, one per
        /// authored clause group and shared across that group's comma-head
        /// nests, so re-emission keeps one comma head apart from two nested
        /// `thread lane` loops. It is unique per lowering run and carries no
        /// meaning across modules. Group mode is refused pending lowering. The
        /// runner lowers a lane as a plain loop and ignores the metadata. An
        /// error that escapes a lane is admitted and follows
        /// the kernel fault rule: backends must deliver the lowest failing
        /// lane's first throw site in program order, identical at every
        /// thread count, and may commit any subset of the other lanes'
        /// writes on a failing loop.
        filum: Option<HirFilum>,
        /// Element binding definition.
        binding: DefId,
        /// Element binding name.
        binding_name: Symbol,
        /// Resolved declared type of the element binding, filled during type checking.
        #[serde(default)]
        binding_ty: Option<TypeId>,
        /// Iterable expression.
        iter: Box<HirExpression>,
        /// Number of leading statements in `body` that establish head bindings
        /// (range coordinate local, destructuring pattern projections, or binder
        /// conversion local) and therefore execute before `guard` and `filter`.
        #[serde(default)]
        guard_prelude_len: usize,
        /// Optional termination guard (`dum <cond>` / `while <cond>` or `donec <cond>` /
        /// `until <cond>`), evaluated on each iteration after head bindings and before
        /// `filter` and the body.
        #[serde(default)]
        guard: Option<HirLoopGuard>,
        /// Optional filter guard (`si <cond>`, en `if <cond>`), evaluated after
        /// `guard` and before the body. Skips to the next iteration when false.
        #[serde(default)]
        filter: Option<Box<HirExpression>>,
        /// Loop body.
        body: HirBlock,
        /// Whether the source declared the element binder `varia`.
        mutable: bool,
    },

    /// Lockstep `itera ex` walk over N >= 2 aligned collections.
    ///
    /// N == 1 lowers through [`HirExpressionKind::For`] unchanged; this node
    /// exists only for same-clause source and binder series. Typecheck requires
    /// exact equal-length evidence (or repeated use of one immutable binding),
    /// and MIR retains a defensive admission guard. The walk never truncates to
    /// the minimum length.
    ForLockstep {
        /// Aligned source expressions, one per binder.
        sources: Vec<HirExpression>,
        /// Coordinate binding from the optional shared `apud [i]` clause
        /// (at most one; the count law is enforced at typecheck).
        coordinates: Vec<(DefId, Symbol)>,
        /// Element bindings visible in the body, one per source.
        bindings: Vec<(DefId, Symbol)>,
        /// Number of leading statements in `body` that establish head bindings
        /// (binder conversion locals) and therefore execute before `guard` and `filter`.
        #[serde(default)]
        guard_prelude_len: usize,
        /// Optional termination guard (`dum <cond>` / `while <cond>` or `donec <cond>` /
        /// `until <cond>`).
        #[serde(default)]
        guard: Option<HirLoopGuard>,
        /// Optional filter guard (`si <cond>`, en `if <cond>`).
        #[serde(default)]
        filter: Option<Box<HirExpression>>,
        /// Body evaluated for each aligned element tuple.
        body: HirBlock,
        /// Whether the source declared the element binders `varia`.
        mutable: bool,
        /// Authored `thread lane` directive, carried as data like the
        /// [`HirExpressionKind::For`] lane field. The lockstep clause is one
        /// axis of the whole-head lane: every source is fetched at the same
        /// coordinate and the loop owns one element per source. A standalone
        /// threaded lockstep mints its own domain; a clause of a comma head
        /// shares that head's domain. `None` is an ordinary sequential walk.
        #[serde(default)]
        thread: Option<HirFilum>,
    },

    /// Concrete field walk `itera ex <subject> apud [name] <value>`.
    ///
    /// Typecheck unrolls the walk over one subject whose type is a structural
    /// record or a nominal `genus` (class), producing one
    /// [`HirFieldStep`] per immediate instance field. Static (`fixum`) fields
    /// are excluded. `name` binds each field's spelling as text and `value`
    /// binds that field's own concrete type, so no union or erased carrier is
    /// introduced. `authored_body` is the source body before unrolling;
    /// `steps` holds the checked per-field clones.
    ///
    /// When at least one field exists, the first checked step supplies the
    /// emitted body; zero-field walks retain the authored body. Which step runs
    /// first is decided by the producer for determinism only: no field order is
    /// promised, so a program may not depend on it.
    ForFields {
        /// Subject expression whose record or genus fields are walked.
        source: Box<HirExpression>,
        /// `apud` binder receiving each field's spelling as text.
        name_binding: DefId,
        /// Source spelling of the `apud` binder.
        name_binding_name: Symbol,
        /// Element binder receiving each field's value at its own type.
        value_binding: DefId,
        /// Source spelling of the value binder.
        value_binding_name: Symbol,
        /// Optional termination guard (`dum <cond>` / `while <cond>` or `donec <cond>` /
        /// `until <cond>`) preserved for re-emission.
        #[serde(default)]
        guard: Option<HirLoopGuard>,
        /// Optional filter guard (`si <cond>`, en `if <cond>`) preserved for re-emission.
        #[serde(default)]
        filter: Option<Box<HirExpression>>,
        /// Authored body, before per-field unrolling. It remains the source for
        /// zero-field walks, whose body has no checked step clone.
        authored_body: Box<HirBlock>,
        /// One checked body clone per immediate instance field.
        steps: Vec<HirFieldStep>,
    },

    /// Concrete field map `mapa ex <source> sit <binder> { <body> }`.
    ///
    /// Typecheck unrolls the map over one source whose type is a structural
    /// record or a nominal `genus` (class), producing one [`HirFieldStep`]
    /// per immediate instance field. Static (`fixum`) fields are excluded.
    /// The binder receives each field's value at that field's own concrete
    /// type, and with no `→` conversion every field keeps its type, so the
    /// map's result type is the source's type. `authored_body` is the source
    /// body before unrolling; `steps` holds the checked per-field clones,
    /// each marked pure. `conversion` preserves an authored `→ <type>` head
    /// and typechecking the uniform result record.
    MapFields {
        /// Source expression whose record or genus fields are mapped.
        source: Box<HirExpression>,
        /// Element binder receiving each field's value at its own type.
        binder: DefId,
        /// Source spelling of the value binder.
        binder_name: Symbol,
        /// Additional lockstep source, binder identity, and spelling.
        #[serde(default)]
        additional: Vec<(HirExpression, DefId, Symbol)>,
        /// Optional field-name binder and its spelling.
        #[serde(default)]
        name_binding: Option<(DefId, Symbol)>,
        /// Additional positional bindings for a space source.
        #[serde(default)]
        coordinates: Vec<(DefId, Symbol)>,
        /// Typechecking identified the source as a space traversal.
        #[serde(default)]
        space_map: bool,
        /// Authored `→ <type>` result conversion, when written.
        #[serde(default)]
        conversion: Option<TypeId>,
        /// Authored body, before per-field unrolling.
        authored_body: Box<HirBlock>,
        /// One checked body clone per immediate instance field.
        #[serde(default)]
        steps: Vec<HirFieldStep>,
    },

    /// Cartesian `itera ab` range-product walk over N >= 2 declared domains.
    ///
    /// N == 1 lowers through [`HirExpressionKind::For`] unchanged. The
    /// ranges and binders keep source order: the first range is the
    /// outermost walk, later ranges nest inward (leftmost-outermost). Range
    /// expressions are lowered outside the binder scope, so an extent may
    /// not shadow a binder name (typecheck declines it). Unlike
    /// [`HirExpressionKind::ForLockstep`] this is a product, never a zip:
    /// no equal-length law applies and no `apud` clause is carried.
    ForRange {
        /// Range expressions, one per binder, in source order.
        ranges: Vec<HirExpression>,
        /// Bindings visible in the body, one per range, in source order.
        bindings: Vec<(DefId, Symbol)>,
        /// Body evaluated for every element of the Cartesian product.
        body: HirBlock,
        /// Whether the source declared the range binders `varia`.
        mutable: bool,
    },

    /// Range (`intervallum`).
    Range {
        /// Inclusive lower endpoint.
        start: Box<HirExpression>,

        /// Upper endpoint; its inclusion follows `kind`.
        end: Box<HirExpression>,

        /// Step expression, when authored.
        step: Option<Box<HirExpression>>,

        /// Whether the zero start was implied by a range word (`ante`/`usque`,
        /// en `exclusive`/`inclusive`) instead of authored. Only the lowered
        /// forms carry `true`: an authored `0 ‥ n` keeps `false` so the
        /// two-bound and implied-zero origins stay distinguishable.
        /// The written head determines walk direction. A nonpositive authored
        /// step traps at entry even for an empty walk.
        #[serde(default)]
        implied_start: bool,

        /// Whether an implied-zero head walks downward.
        #[serde(default)]
        descending: bool,

        /// Whether `end` is included.
        kind: HirRangeKind,

        /// Statically classified magnitude of the authored `step`. Semantic
        /// lowering writes `Absent` for no authored step and `Unknown` for an
        /// authored one; typecheck reclassifies an authored step with the
        /// shared `const_int_value` evaluator. Direct walk consumers use it
        /// to trap `RangeStep` at entry before constructing an interval
        /// value: `KnownNonpositive` steps never build a value, `Unknown`
        /// steps are tested for positivity in their own resolved type.
        #[serde(default)]
        step_fact: HirRangeStepFact,
    },

    /// Plain assignment (`place ← value`); it rebinds the target's name and
    /// never copies into existing storage (that is
    /// [`HirExpressionKind::CopyInto`]).
    Assign(Box<HirExpression>, Box<HirExpression>),

    /// Value-side `copy` marker on an assignment right side (`b ← copy c`):
    /// the value is a deep duplicate of `expr`. Declaration initializers carry
    /// the marker as the declared type's access mode instead, so this node
    /// also appears as an array element or spread operand.
    Marked {
        /// The access marker written.
        marker: HirArgMarker,

        /// The duplicated value.
        expr: Box<HirExpression>,
    },

    /// Conversion-directed assignment (`↤`, U+21A4).
    ///
    /// `target ↤ source` evaluates `source`, converts it to the statically
    /// known type of `target` through the `↦` conversion route, then stores
    /// once. `recovery` is the optional `⊥ fallback`, legal only on this form;
    /// the fallback satisfies the same target-type rule as explicit `↦`
    /// recovery. Lowering preserves the operator (never erasing it into
    /// [`HirExpressionKind::Assign`]); typecheck resolves the destination type
    /// from the left place through the ordinary lvalue rules and records it on
    /// this node's `ty`.
    ConversionAssign {
        /// Destination place; typecheck resolves its type through the ordinary
        /// lvalue rules.
        target: Box<HirExpression>,

        /// Converted value, evaluated once.
        source: Box<HirExpression>,

        /// Optional `⊥ fallback`, legal only on this form.
        recovery: Option<Box<HirExpression>>,
        /// `via HINT` of `a ↤ x via HINT ⊥ d`: the same hint symbols a
        /// `↦ T via HINT` [`HirExpressionKind::Conversion`] carries in `params`
        /// (empty when no `via` is written).
        #[serde(default)]
        params: Vec<Symbol>,
    },

    /// Array literal with its elements in source order.
    Array(Vec<HirArrayElement>),

    /// Struct literal whose type name is already resolved: the type's
    /// definition and `(field, value)` entries in source order.
    Struct(DefId, Vec<(Symbol, HirExpression)>),

    /// Tuple expression, including multiple-return carriers.
    ///
    /// The optional `Vec<TypeId>` holds explicit type arguments lowered from an
    /// `iuncta<A, B>` construction site. When present and no contextual expected
    /// type is available, typecheck uses these instead of synthesizing from
    /// element expressions.
    Tuple(Vec<HirExpression>, Option<Vec<TypeId>>),

    /// String interpolation (`scriptum`): the template with its `§` holes and
    /// the interpolated expressions in hole order.
    FormatCall(Symbol, Vec<HirExpression>),

    /// Read the whole active input stream (`lege`, en `read`). The line read
    /// (`lege lineam`, en `read line`) is rewritten to `console.read_line()`
    /// before HIR and has no node here.
    ReadLine,

    /// Compile-time evaluation marker (`praefixum`).
    Comptime(Box<HirExpression>),

    /// Build-time file embed (`insere "path"`) carrying the authored
    /// path. Legal only inside a compile-time initializer; its type comes
    /// from the slot it fills (`textus` or `octeti`). The post-typecheck
    /// `insere_fold` pass replaces it with the file's literal, so no backend
    /// ever sees this node.
    Embed(Symbol),

    /// Assertion: condition plus optional message expression.
    Assert(Box<HirExpression>, Option<Box<HirExpression>>),

    /// Unrecoverable panic expression.
    Panic(Box<HirExpression>),

    /// Recoverable throw expression (`iace`).
    Throw(Box<HirExpression>),

    /// Structured recoverable-error handler from an attached `cape` clause.
    Handled {
        /// The guarded body.
        body: HirBlock,

        /// The `cape` handler.
        catch: Box<HirCatch>,
    },

    /// Capture boundary (`capta { ... }`): reifies the error channel into a
    /// value union. The block's trailing expression is the success value;
    /// every alternate exit inside the body (failable call, `iace`) wraps
    /// into the trap carrier instead of propagating. Not sugar over
    /// `Handled` — do/catch is derivable as trap+match, not the reverse.
    Trap(Box<HirBlock>),

    /// Call default `call ⊥ default`, desugared through the trap
    /// machinery: `body` is a trap body whose trailing expression is the
    /// failable call. On success the expression is the call's value; when
    /// the call fails through its `⇥` channel, `default` is evaluated (only
    /// then) and becomes the value. `mori` and runtime traps are never
    /// caught. The expression type is the call's success type.
    CallDefault {
        /// Trap body whose trailing expression is the failable call.
        body: Box<HirBlock>,

        /// Evaluated only when the call fails; becomes the value.
        default: Box<HirExpression>,
        /// Error channel type the body's failure carries, recorded by
        /// typecheck; backends use it to type the discarded error.
        #[serde(default)]
        err_ty: Option<TypeId>,
    },

    /// Closure: parameters, optional declared return type, optional declared
    /// `⇥` error type, and the body expression.
    Closure(
        Vec<HirParam>,
        Option<TypeId>,
        Option<TypeId>,
        Box<HirExpression>,
    ),

    /// Legacy serialized/imported context-dependent `cede` carrier. New source
    /// lowers `cede value` as `Yield`, while awaited operations use `ReturnAwait`,
    /// `Await`, or await locals.
    LegacySuspend(Box<HirExpression>),

    /// Return-await (la `reddet`): await a promise and return its resolved value
    /// (fiet only).
    ReturnAwait(Box<HirExpression>),

    /// Await (la `exspecta`): await a promise to completion and discard the success value.
    Await(Box<HirExpression>),

    /// `cede value` — yield one item from a fiunt/fient stream.
    Yield(Box<HirExpression>),

    /// Static type-ascription expression (via ∷).
    ///
    /// Typed constructors and object literals may still lower through this
    /// internal carrier so backends can reuse target-shaped aggregate logic.
    Ascribe {
        /// The ascribed expression.
        source: Box<HirExpression>,

        /// The ascription's target type.
        target: TypeId,

        /// Extracted object fields for map/struct construction.
        /// Present when source is an object literal being constructed into a Map or Struct.
        entries: Option<Vec<HirObjectField>>,
    },

    /// Runtime value conversion (`↦ target`).
    ///
    /// Unlike Verte (compile-time cast), this performs actual parsing/conversion
    /// and supports inline recovery values via `⊥`.
    Conversion {
        /// The converted value.
        source: Box<HirExpression>,

        /// What the value is converted to (see [`HirConversionTarget`]).
        target: HirConversionTarget,

        /// Codegen hint parameters (e.g., `i32`, `hex` in `↦ i32 via hex`).
        /// Stored as raw symbols because these are target-specific hints, not Faber types.
        params: Vec<Symbol>,

        /// Inline `⊥ fallback` value, when authored.
        recovery: Option<Box<HirExpression>>,

        /// Non-primitive conversion row selected by typecheck, when one
        /// applies: a built-in `ordo` row or a registered `@ conversio`
        /// function. `None` means the backend's own scalar/structural
        /// conversion rules decide the lowering.
        #[serde(deserialize_with = "required_option")]
        route: Option<HirConversionRoute>,

        /// `Some` marks an **implicit store node** inserted by typecheck where
        /// an integer value lands in a narrower slot.
        /// The node's target type is the slot; the slot's overflow policy
        /// decides the outcome: a trapping slot traps (never routed to `⇥`
        /// or `cape`), a `wrapping` slot reduces, a `saturating` slot clamps.
        /// Authored `↦` sites carry `None` and stay recoverable.
        #[serde(deserialize_with = "required_option")]
        implicit: Option<HirStoreSite>,
    },

    /// Implicit lossless widening into `inf` or rational, inserted by typecheck
    /// where a value lands in a compatible slot or joins a compatible peer.
    /// Never authored: the Faber re-emitter prints only the operand.
    ///
    /// `operand` keeps its source type (`operand.ty == Some(from)`);
    /// the node itself is typed `to`. Backends convert from `from`
    /// without guessing the operand's carrier from side tables. Total: it
    /// never fails and never traps.
    Widen {
        /// The operand; its own type stays `from`.
        operand: Box<HirExpression>,

        /// The operand's source type.
        from: TypeId,

        /// The destination type this node is typed with.
        to: TypeId,
    },

    /// Expression-form stream `ad` (blockless, evaluates to `sermo`).
    Route {
        /// Authored route literal payload; constructing this node opens no
        /// request.
        route: Symbol,

        /// Optional opener expression, lowered to the request's `data` as
        /// `valor`.
        opener: Option<Box<HirExpression>>,
    },

    /// Borrow expression with its sharing mode.
    Ref(HirRefKind, Box<HirExpression>),

    /// Dereference expression.
    Deref(Box<HirExpression>),

    /// Runtime variant check: `expr est <type>` / `expr non est <type>`.
    /// Lowers to a tag check (`matches!` in Rust) when the LHS is `valor`.
    TypeCheck {
        /// Whether the check is the positive `est` form rather than `non est`.
        positive: bool,

        /// The checked value.
        expr: Box<HirExpression>,

        /// Resolved target type whose Valor variant is being checked.
        ty: TypeId,
    },

    /// Copy-into: `target ⇇ value` (U+21C7).
    ///
    /// Copies every value of `value` into the existing storage of `target`;
    /// the storage identity of `target` is preserved (`←` only rebinds names).
    /// The expression is `vacuum`-shaped. Typecheck owns the tensor-storage,
    /// exact-type and aliasing rules; lowering evaluates `value` once.
    CopyInto {
        /// Destination place whose storage is filled.
        target: Box<HirExpression>,

        /// The copied value.
        value: Box<HirExpression>,
    },

    /// Sink-into: `sink ⇇ item` (U+21C7).
    ///
    /// The operator form of `sink.sink(item)`. A failed write dies here, while
    /// the method form reports it. The expression is a statement with no value
    /// (`vacuum`-shaped). Typecheck owns the sink typing and effect rules;
    /// lowering evaluates `sink` then `item`, the `item` exactly once.
    SinkInto {
        /// The sink written through.
        sink: Box<HirExpression>,

        /// The written item.
        item: Box<HirExpression>,
    },

    /// Format operator `value ¶ "spec"`, producing `textus`.
    ///
    /// `spec` is the literal's text. Typecheck parses and validates it against
    /// the value's type through `radix_types::format_spec`; backends re-parse
    /// the same text with the same parser.
    Format {
        /// The formatted value.
        value: Box<HirExpression>,

        /// The format specification's literal text.
        spec: Symbol,
    },

    /// Error placeholder that keeps the tree traversable after a diagnostic.
    /// Shared dispatch rejects it before any leaf emits code, so it must never
    /// become target placeholder output.
    Error,

    /// Closed reduction family. Body and binder are jointly present or absent.
    Reduction {
        /// The reduction operation.
        op: HirReductionOp,

        /// The reduced collection.
        source: Box<HirExpression>,

        /// Additional lockstep sources from authored `et` clauses, in source order.
        lockstep: Vec<HirReductionLockstep>,

        /// Named coordinates of the source, from the `apud` clause.
        coordinates: Vec<(DefId, Symbol)>,

        /// Synthetic walk coordinates filled by typecheck: for a lockstep reduction
        /// with no authored `apud`, one coordinate identity per source rank. Target
        /// qualification gives each identity a distinct `__reducta_coord_*` spelling
        /// and merges them into `coordinates`.
        walk_coordinates: Vec<(DefId, Symbol)>,

        /// Grouping key, when the reduction is grouped.
        group: Option<Box<HirExpression>>,

        /// Authored thread directive, carried as data,
        /// not a binding: it defines no name and nothing enters the body scope.
        filum: Option<HirFilumDirective>,

        /// Element binding; present exactly when `body` is.
        binding: Option<(DefId, Symbol)>,

        /// Optional filter guard (`si <cond>`), combined from repeatable clauses via `&&`.
        filter: Option<Box<HirExpression>>,

        /// Per-element body; present exactly when `binding` is.
        body: Option<HirBlock>,

        /// Authored identity element, when the source spelled one.
        identity: Option<Box<HirExpression>>,

        /// Whether the source declared the element binder `varia`.
        mutable: bool,

        /// Ordered prelude statements checked before the filter and body.
        ///
        /// For a source binder conversion:
        /// when nonempty, the raw source element is bound first, the statements
        /// run in order as initialized locals, and the final local must define
        /// `binding`. That local's inferred type feeds the filter and body
        /// instead of the raw element type.
        prelude: Vec<HirStatement>,

        /// Distinct binding for the raw source element, required when `prelude`
        /// is nonempty. Conversion between the raw element and the authored
        /// binder can change the type and the interval facts, so the authored
        /// binder must not alias this definition.
        raw_binding: Option<(DefId, Symbol)>,
    },
    /// Carried-state reduction head and fold body.
    ///
    /// `init` is evaluated before the walk. `carry` is bound only in the
    /// innermost clause body and its filters; `walk` is the nested itera-family
    /// loop nest whose leaf contains that body. Typecheck owns the carried-state
    /// contract; MIR lowering still refuses this source-shaped node.
    CarriedReduction {
        /// Initial carried state, evaluated once before the walk.
        init: Box<HirExpression>,

        /// Read-only carry binding visible to innermost filters and body.
        carry: (DefId, Symbol),

        /// Nested itera-family walk with the carried body at its leaf.
        walk: Box<HirExpression>,
    },
    /// Carried-state reduction `reduce <head> with <init> as <carry> [let …] { … }`.
    ///
    /// Wraps the ordinary lowered `for` loop nest (`nest`, with `levels` comma-separated
    /// clause layers) while keeping the carried-state fold, its `ReduceNext`/`ReduceStop`
    /// step boundary, and its state type explicit through typecheck, FHIR, and lowering.
    CarriedReduce {
        /// Initial carried state, evaluated once before the nest begins.
        init: Box<HirExpression>,

        /// Read-only carry binding visible inside the carried body and its filters.
        carry: (DefId, Symbol),

        /// Resolved state type (from destination or initializer), filled during typecheck.
        #[serde(default)]
        state_ty: Option<TypeId>,

        /// Number of comma-separated head clauses nested in `nest` (always >= 1).
        levels: usize,

        /// Lowered `Itera` / `IteraLockstep` / `IteraRange` / `IteraCampi` loop nest.
        nest: Box<HirExpression>,
    },
    /// Source-shaped ordered prefix scan. `group_domain` is populated only
    /// after typecheck proves each grouping key lies in a finite integer range.
    Scan {
        /// The reduction applied along the scan.
        op: HirReductionOp,

        /// Whether each output includes its own input element.
        total: HirScanTotal,

        /// The scanned collection.
        source: Box<HirExpression>,

        /// Named coordinates of the source, from the `apud` clause.
        coordinates: Vec<(DefId, Symbol)>,

        /// Grouping key, when the scan is grouped.
        group: Option<Box<HirExpression>>,

        /// Compiler-proven finite domain per grouping-key component (see the
        /// variant documentation above).
        group_domain: Option<HirScanGroupDomain>,

        /// Scan direction.
        order: HirSortDirection,

        /// Required thread directive. It binds no name.
        directive: HirFilumDirective,

        /// Element binding visible in the body.
        binding: (DefId, Symbol),

        /// Per-element body.
        body: HirBlock,
    },
    /// Sort expression `sort via asc|desc from|ref source [body]`.
    ///
    /// Source-shaped like `Reduction`: `binding` and `body` are jointly
    /// present or absent, and the body returns the sort key. Typecheck owns
    /// the source, key-order and direction rules; the result is a new list.
    Sort {
        /// Sort direction.
        direction: HirSortDirection,

        /// Whether the sort orders values or body-produced keys.
        source_mode: HirSortSource,

        /// The sorted collection.
        source: Box<HirExpression>,

        /// Element binding; present exactly when `body` is.
        binding: Option<(DefId, Symbol)>,

        /// Key-producing body; present exactly when `binding` is.
        body: Option<HirBlock>,

        /// Whether the source declared the element binder `varia`.
        mutable: bool,
    },
    /// Internal fused whole-shape comparison reduction (`⊏`, `⊑`, `⊐`, `⊒` /
    /// `below`, `beloweq`, `above`, `aboveeq`).
    ///
    /// Evaluates operands once in source order (`left`, then `right`) and reduces
    /// directly to a scalar `bool` without materializing an intermediate boolean
    /// mask buffer. Appended to keep existing FHIR discriminants stable; not yet
    /// exposed as a Faber language feature.
    ShapedCompare(radix_types::shaped_compare::ShapedCompare<Box<HirExpression>>),
    /// Authored elementwise conversion request (`↠`).
    ShapedConversion(HirShapedConversion),
    /// Authored shaped assignment request (`↞`).
    ShapedConversionAssign(HirShapedConversionAssign),
    /// Typed point constructor expression (`point<S> { axis <- value, ... }`).
    ///
    /// Retains the resolved space expression and coordinate entries without
    /// expanding space combinations.
    PointConstruct {
        /// Resolved space expression inside `point<...>`.
        space: HirSpaceExpr,
        /// Resolved `Type::Point(...)` target type.
        target: TypeId,
        /// Coordinate field assignments and optional `from p` spread entries.
        fields: Vec<HirObjectField>,
    },
    /// Explicitly specialized computational space source in an `ex` loop head
    /// (`Pixels<size N>`, `pkg.Pixels<size 2, size 3>`).
    ///
    /// Preserves the exact applied generic arguments so typechecking, flow range,
    /// thread independence, and MIR/KIR lowering resolve the specialized domain
    /// instead of a bare unspecialized `Type::Space(DefId)`.
    SpaceSpecialize {
        /// Resolved space expression carrying its base `DefId` and applied arguments.
        space: HirSpaceExpr,
    },
    /// Keyed sort expression `sort from|ref <source> by [<key> <triangle>, ...] [range|exclusive|inclusive <expr>]`.
    ///
    /// Preserves source order, resolved key bindings/types, postfix triangle directions
    /// (including missing-value placement), and optional trailing observation range for
    /// downstream execution (#4982, #4983). Appended to preserve existing FHIR discriminants.
    SortKeys {
        /// Whether the sort orders values (`ex`) or map keys (`de`).
        source_mode: HirSortSource,
        /// The sorted source collection.
        source: Box<HirExpression>,
        /// Nonempty ordered list of triangle sort keys.
        keys: Vec<HirSortKey>,
        /// Optional trailing positional range restricting the ordered observation.
        range: Option<HirSortRange>,
    },
}

/// Sort direction; locale packs own the words.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirSortDirection {
    /// Smallest first.
    Ascending,

    /// Largest first.
    Descending,

    /// Enclosing via parameter; emitters render its authored word. Scan order is never a parameter.
    Param(Symbol),
}

impl HirSortDirection {
    /// Resolve a built-in policy identity during specialization, rejecting other words.
    #[must_use]
    pub const fn from_keyword_id(id: radix_lexer::KeywordId) -> Option<Self> {
        match id {
            radix_lexer::KeywordId::Ascendens => Some(Self::Ascending),
            radix_lexer::KeywordId::Descendens => Some(Self::Descending),
            _ => None,
        }
    }

    /// Typed keyword identity (`ascendens` / `descendens`); `None` for a `Param`.
    #[must_use]
    pub const fn keyword_id(self) -> Option<radix_lexer::KeywordId> {
        match self {
            Self::Ascending => Some(radix_lexer::KeywordId::Ascendens),
            Self::Descending => Some(radix_lexer::KeywordId::Descendens),
            Self::Param(_) => None,
        }
    }

    /// Canonical keyword identity (`ascendens` / `descendens`); the Faber
    /// re-emitter renders it through the output locale's contextual-keyword
    /// lookup. Not the rendered word itself.
    #[must_use]
    pub const fn keyword_key(self) -> &'static str {
        match self.keyword_id() {
            Some(id) => id.canonical_key(),
            None => "",
        }
    }
}

/// Which side of the source a sort orders: values (`ex`) or keys (`de`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirSortSource {
    /// Order the elements' own values.
    Values,

    /// Order by the key the body returns.
    Keys,
}

impl HirSortSource {
    /// Typed keyword identity (`ex` / `de`).
    #[must_use]
    pub const fn keyword_id(self) -> radix_lexer::KeywordId {
        match self {
            Self::Values => radix_lexer::KeywordId::Ex,
            Self::Keys => radix_lexer::KeywordId::De,
        }
    }

    /// Canonical keyword identity (`ex` / `de`), rendered through the output
    /// locale like [`HirSortDirection::keyword_key`].
    #[must_use]
    pub const fn keyword_key(self) -> &'static str {
        self.keyword_id().canonical_key()
    }
}

/// Direction and missing-value placement for a postfix triangle sort key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirSortKeyDirection {
    /// `▲` (U+25B2): ascending, absent values last.
    AscNullsLast,
    /// `▼` (U+25BC): descending, absent values last.
    DescNullsLast,
    /// `△` (U+25B3): ascending, absent values first.
    AscNullsFirst,
    /// `▽` (U+25BD): descending, absent values first.
    DescNullsFirst,
}

impl HirSortKeyDirection {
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

/// One named projection key paired with its triangle direction and resolved type.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirSortKey {
    /// Authored projection key name.
    pub name: Symbol,
    /// Postfix triangle direction and missing-value placement.
    pub direction: HirSortKeyDirection,
    /// Resolved projection value type populated by typecheck (`None` before typecheck).
    pub ty: Option<TypeId>,
    /// Source span covering `<name> <triangle>`.
    pub span: Span,
}

/// Mode of a trailing observation range after triangle sort keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirSortRangeMode {
    /// `range <range-expr>` (la `ab`), e.g. `range 20 ‥ 40`.
    Range,
    /// `exclusive <expr>` (la `ante`), e.g. `exclusive 20`.
    Exclusive,
    /// `inclusive <expr>` (la `usque`), e.g. `inclusive 19`.
    Inclusive,
}

impl HirSortRangeMode {
    /// Typed keyword identity (`ab` / `ante` / `usque`).
    #[must_use]
    pub const fn keyword_id(self) -> radix_lexer::KeywordId {
        match self {
            Self::Range => radix_lexer::KeywordId::Ab,
            Self::Exclusive => radix_lexer::KeywordId::Ante,
            Self::Inclusive => radix_lexer::KeywordId::Usque,
        }
    }
}

/// Trailing positional range restricting an ordered observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirSortRange {
    /// Authored range keyword mode preserved verbatim for formatting/locale round-trip.
    pub mode: HirSortRangeMode,
    /// Authored range or bound expression.
    pub expr: Box<HirExpression>,
    /// Source span covering the range keyword and expression.
    pub span: Span,
}

/// Reduction identities are stable; locale packs own their words.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirReductionOp {
    /// Sum of elements (`summa`).
    Sum,

    /// Product of elements (`factum`).
    Product,

    /// Maximum element (`maxima`).
    Max,

    /// Minimum element (`minima`).
    Min,

    /// Index of the maximum element (`argmaxima`).
    ArgMax,

    /// Index of the minimum element (`argminima`).
    ArgMin,

    /// Whether every element is truthy (`omnia`).
    All,

    /// Whether any element is truthy (`quilibet`).
    Any,

    /// Number of elements (`numeratio`).
    Count,

    /// The first element whose body predicate holds (`prima`); `T ∪ nihil`.
    First,

    /// Enclosing via parameter; emitters render its authored word.
    Param(Symbol),
}

/// Whether a prefix output includes its own input element.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirScanTotal {
    /// The output at position `i` includes the input at `i`.
    Inclusive,

    /// The output at position `i` excludes the input at `i`.
    Exclusive,
}

impl HirScanTotal {
    /// Typed keyword identity (`scan_inclusive` / `scan_exclusive`).
    #[must_use]
    pub const fn keyword_id(self) -> radix_lexer::KeywordId {
        match self {
            Self::Inclusive => radix_lexer::KeywordId::ScanInclusive,
            Self::Exclusive => radix_lexer::KeywordId::ScanExclusive,
        }
    }

    /// Canonical keyword-table key (`scan_inclusive` / `scan_exclusive`),
    /// rendered through the output locale like
    /// [`HirSortDirection::keyword_key`].
    #[must_use]
    pub const fn keyword_key(self) -> &'static str {
        self.keyword_id().canonical_key()
    }
}

/// Compiler-proven finite domain for a grouped scan's key components.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirScanGroupDomain {
    /// Proven finite domain per grouping-key component, in key order; device
    /// admission requires this length to match the grouping-key count.
    pub key_domains: Vec<HirScanKeyDomain>,
}

/// Finite integer domain proven for one grouped-scan key component.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirScanKeyDomain {
    /// Inclusive range proved from a literal or source-coordinate extent.
    /// `max < min` represents an empty coordinate extent.
    IntegerRange { min: i128, max: i128 },
    /// The complete finite domain of a sized integer type. Device planners
    /// may reject a width whose dense state exceeds their resource limit.
    IntegerWidth(radix_types::NumericWidth),
}

impl HirReductionOp {
    /// Resolve a built-in policy identity during specialization, rejecting other words.
    #[must_use]
    pub const fn from_keyword_id(id: radix_lexer::KeywordId) -> Option<Self> {
        match id {
            radix_lexer::KeywordId::Summa => Some(Self::Sum),
            radix_lexer::KeywordId::Factum => Some(Self::Product),
            radix_lexer::KeywordId::Maxima => Some(Self::Max),
            radix_lexer::KeywordId::Minima => Some(Self::Min),
            radix_lexer::KeywordId::Argmaxima => Some(Self::ArgMax),
            radix_lexer::KeywordId::Argminima => Some(Self::ArgMin),
            radix_lexer::KeywordId::Omnia => Some(Self::All),
            radix_lexer::KeywordId::Quilibet => Some(Self::Any),
            radix_lexer::KeywordId::Numeratio => Some(Self::Count),
            radix_lexer::KeywordId::Prima => Some(Self::First),
            _ => None,
        }
    }

    /// Typed keyword identity for the reduction word; `None` for a `Param`.
    #[must_use]
    pub const fn keyword_id(self) -> Option<radix_lexer::KeywordId> {
        match self {
            Self::Sum => Some(radix_lexer::KeywordId::Summa),
            Self::Product => Some(radix_lexer::KeywordId::Factum),
            Self::Max => Some(radix_lexer::KeywordId::Maxima),
            Self::Min => Some(radix_lexer::KeywordId::Minima),
            Self::ArgMax => Some(radix_lexer::KeywordId::Argmaxima),
            Self::ArgMin => Some(radix_lexer::KeywordId::Argminima),
            Self::All => Some(radix_lexer::KeywordId::Omnia),
            Self::Any => Some(radix_lexer::KeywordId::Quilibet),
            Self::Count => Some(radix_lexer::KeywordId::Numeratio),
            Self::First => Some(radix_lexer::KeywordId::Prima),
            Self::Param(_) => None,
        }
    }

    /// Canonical keyword identity for the reduction word, rendered through
    /// the output locale like [`HirSortDirection::keyword_key`].
    #[must_use]
    pub const fn keyword_key(self) -> &'static str {
        match self.keyword_id() {
            Some(id) => id.canonical_key(),
            None => "",
        }
    }
}

/// Array literal element, including spread syntax.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HirArrayElement {
    /// One element expression.
    Expr(HirExpression),

    /// `sparge` element: the expression's contents are spliced into the array
    /// being built.
    Spread(HirExpression),

    /// Structural expression-shape inference hole written as `_`.
    Infer(Span),
}

/// Object/map construction field used by literals and conversion forms.
///
/// `value: None` represents shorthand forms where the key also names the value
/// binding; typecheck is responsible for validating that lookup.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirObjectField {
    /// Key syntax preserved for diagnostics and codegen.
    pub key: HirObjectKey,

    /// Explicit value expression, or absent for shorthand.
    pub value: Option<HirExpression>,
}

/// Object key taxonomy after lowering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HirObjectKey {
    /// Identifier key as interned from source.
    Ident(Symbol),

    /// String-literal key.
    String(Symbol),

    /// Computed key expression.
    Computed(HirExpression),

    /// Copy-with-changes source (`Genus { … } ex source`):
    /// every field the entries omit is copied, shallowly, from this value.
    /// Produced only by the construction-literal `ex` suffix, as the last
    /// entry of a struct construction.
    Spread(HirExpression),
}

/// One optional-chain operation after the base expression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HirOptionalChainKind {
    /// Null-safe member access.
    Member(Symbol),

    /// Null-safe index access.
    Index(Box<HirExpression>),

    /// Null-safe call.
    Call(Vec<HirCallArg>),
}

/// One non-null assertion operation after the base expression.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HirNonNullKind {
    /// Assert only: the node's value is the asserted payload of the base.
    ///
    /// Lowering produces this as the receiver of `base!.method(...)`, so the
    /// call is an ordinary `MethodCall` whose receiver traps on `nihil`.
    Value,

    /// Assert then access a member.
    Member(Symbol),

    /// Assert then index.
    Index(Box<HirExpression>),

    /// Assert then call.
    Call(Vec<HirCallArg>),
}

/// Iteration source mode lowered from `itera` syntax.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirForMode {
    /// Iterate values from a collection.
    From,

    /// Iterate entries/keys from an object-like source.
    Ref,

    /// Iterate numeric ranges from an `ab` loop source.
    Range,
}

/// Polarity of a first-class `for` (`itera`) head termination guard.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HirLoopGuardPolarity {
    /// Continuation guard (`dum <cond>`, en `while <cond>`): breaks when false.
    While,

    /// Stop guard (`donec <cond>`, en `until <cond>`): breaks when true.
    Until,
}

/// First-class `for` (`itera`) head termination guard carrying authored polarity
/// and condition expression for verbatim re-emission, flow narrowing, and lowering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirLoopGuard {
    /// Authored guard polarity (`While` / `dum` vs `Until` / `donec`).
    pub polarity: HirLoopGuardPolarity,

    /// Guard condition expression.
    pub cond: Box<HirExpression>,
}

/// Target of a runtime `↦` conversion after lowering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HirConversionTarget {
    /// Declared destination type (`↦ numerus`, `↦ lista<T>`, …).
    Type(TypeId),
}

/// Store position that an implicit store node stands for. Naming the
/// position lets a runtime trap say where the value was being stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirStoreKind {
    /// `fixum`/`varia T x ← e`.
    Declaration,
    /// `place ← e`.
    Assignment,
    /// Call, method or transfer argument.
    Argument,
    /// Parameter default `vel e`.
    ParameterDefault,
    /// `redde e` / `reddet e`, or a closure body against its declared return.
    Return,
    /// `cede e` against the generator element type.
    Yield,
    /// `iace e` against the `⇥` type.
    Throw,
    /// `T { f = e }` field, `finge` variant field or positional variant field.
    Field,
    /// Collection element, `tabula` key or value.
    Element,
    /// `iuncta<T1, T2>[a, b]` position.
    TuplePosition,
    /// The default of `x ↦ T ⊥ d`.
    ConversionDefault,
    /// `sit T x ↢ future`, `figendum T x ← e`: the awaited value.
    AwaitBinding,
}

/// Where an implicit store lands: the position kind, the slot's name when it
/// has one, and — for a slot whose type was inferred (`_`) — the span of the
/// expression the type was inferred from.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirStoreSite {
    /// Which store position this is.
    pub kind: HirStoreKind,

    /// Name of the slot being stored into, when the position has one.
    pub slot: Option<Symbol>,

    /// For a slot whose type was inferred (`_`): the span of the expression
    /// the type was inferred from.
    pub inferred_from: Option<Span>,

    /// The source text of that expression, when the analysis had the source.
    pub inferred_text: Option<Box<str>>,
}

impl HirStoreSite {
    /// How a trap message names the inferring expression: its quoted source
    /// text, else its byte range; `None` when the slot was not inferred.
    /// Declaration origins identify inferred bindings, but their first store
    /// has no prior inference to report. Shared by every backend.
    #[must_use]
    pub fn inferred_origin(&self) -> Option<String> {
        if self.kind == HirStoreKind::Declaration {
            return None;
        }
        let from = self.inferred_from?;
        Some(self.inferred_text.as_deref().map_or_else(
            || format!("the expression at bytes {}..{}", from.start, from.end),
            |text| format!("`{text}`"),
        ))
    }
}

/// Conversion row resolved by typecheck for one `↦` site.
///
/// Carried on the expression so every backend lowers the same decision; the
/// Faber re-emitter ignores it and keeps the authored `↦`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HirConversionRoute {
    /// Built-in `ordo` row. `members` lists every member in declaration
    /// order with its resolved discriminant.
    Enum {
        /// Which direction the row converts.
        row: HirEnumConversionRow,

        /// Every `ordo` member, in declaration order.
        members: Vec<HirEnumConversionMember>,
    },

    /// Registered `@ conversio` function for the direct (source,
    /// destination) pair: `def_id` names the function; `failable` is set when
    /// the function declares `⇥ E`, in which case its failure propagates or
    /// yields the site's `⊥` default.
    Function { def_id: DefId, failable: bool },
}

impl HirConversionRoute {
    /// The call a [`HirConversionRoute::Function`] route stands for:
    /// `function(source)`, carrying the conversion expression's identity and
    /// result type. Backends emit it through their ordinary call path.
    #[must_use]
    pub fn function_call(
        def_id: DefId,
        source: &HirExpression,
        conversio: &HirExpression,
    ) -> HirExpression {
        let span = conversio.span;
        HirExpression {
            id: conversio.id,
            kind: HirExpressionKind::Call(
                Box::new(HirExpression {
                    id: conversio.id,
                    kind: HirExpressionKind::Path(def_id),
                    ty: None,
                    span,
                }),
                Vec::new(),
                vec![HirCallArg {
                    name: None,
                    spread: false,
                    marker: None,
                    expr: source.clone(),
                    span: source.span,
                }],
                None,
            ),
            ty: conversio.ty,
            span,
        }
    }
}

/// Direction of a built-in `ordo` conversion row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirEnumConversionRow {
    /// `Ordo ↦ numerus`: the member's discriminant. Infallible.
    ToInt,
    /// `numerus ↦ Ordo`: the first member whose discriminant equals the
    /// value. Failable when no member matches.
    FromInt,
    /// `Ordo ↦ textus`: the member name. Infallible.
    ToString,
}

/// One `ordo` member as a conversion row sees it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HirEnumConversionMember {
    /// Definition identity of the enum variant.
    pub variant: DefId,

    /// Interned variant name.
    pub name: Symbol,
    /// Resolved integer discriminant: the authored number, or the previous
    /// member's plus one (the first member defaults to 0). `None` on the
    /// `ToString` row for a string-valued member, and on the `FromInt`
    /// row for a member whose discriminant an earlier member already has
    /// (the first match wins, so it is never selected).
    pub value: Option<i64>,
}

/// Range endpoint inclusion policy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum HirRangeKind {
    /// End is excluded.
    Exclusive,

    /// End is included.
    Inclusive,
}

/// Statically classified magnitude of a range's authored step.
///
/// Set by semantic analysis: lowering initializes an authored step as
/// `Unknown` (`Absent` when none is authored) and the typecheck dispatcher
/// reclassifies it with the shared `const_int_value` evaluator. `step ≤ 0`
/// traps `RangeStep` at range entry, so consumers use `KnownNonpositive` to
/// trap without constructing a value and `Unknown` to test before any
/// conversion or construction. `KnownPositive` skips only the sign test;
/// the step is still evaluated once at entry.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HirRangeStepFact {
    /// No step was authored; the walk uses the unit stride.
    Absent,
    /// The authored step folded to a positive integer magnitude.
    KnownPositive,
    /// The authored step folded to zero or a negative integer.
    KnownNonpositive,
    /// The authored step's value is not statically known.
    #[default]
    Unknown,
}

/// Direction of an unbounded range endpoint (`∞` or `-∞`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HirUnboundedRangeDirection {
    /// Ascending without upper bound (`∞`).
    Ascending,

    /// Descending without lower bound (`-∞`).
    Descending,
}

/// Classify a range endpoint expression as an unbounded infinity sentinel.
#[must_use]
pub fn unbounded_range_direction(end: &HirExpression) -> Option<HirUnboundedRangeDirection> {
    match &end.kind {
        HirExpressionKind::Literal(HirLiteral::Infinity) => {
            Some(HirUnboundedRangeDirection::Ascending)
        }
        HirExpressionKind::Unary(HirUnOp::Neg, inner)
            if matches!(inner.kind, HirExpressionKind::Literal(HirLiteral::Infinity)) =>
        {
            Some(HirUnboundedRangeDirection::Descending)
        }
        _ => None,
    }
}

/// Whether `expr` is an `Intervallum` with an unbounded (`∞` or `-∞`) endpoint.
#[must_use]
pub fn is_unbounded_intervallum(expr: &HirExpression) -> bool {
    matches!(
        &expr.kind,
        HirExpressionKind::Range { end, .. } if unbounded_range_direction(end).is_some()
    )
}

/// Literal values preserved directly in HIR.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HirLiteral {
    /// WHY: Ordinary expression integers carry an unsigned u64 magnitude;
    /// negative expressions are unary negation over this magnitude. MIR and
    /// AIR lower through explicit checked conversions until their own
    /// unsigned carriers land.
    Int(u64),
    /// Ordinary integer that also retains a non-plain authored spelling
    /// (`0x…`, `0b…`, `0o…`, or `_`-separated decimal). `value` is the same
    /// unsigned magnitude as [`Self::Int`]; `text` is the exact source
    /// spelling in the associated interner. Pattern lowering keeps this form
    /// so Faber re-emission can print `casu 0xFF` instead of `casu 255`.
    /// Expression lowering still uses [`Self::Int`] plus presentation
    /// `IntLiteralText` for the same surface forms.
    IntText {
        /// Parsed unsigned magnitude.
        value: u64,
        /// Exact authored source spelling in the associated interner.
        text: Symbol,
    },
    /// Integer literal beyond `u64`: its exact value as canonical decimal
    /// digits (no sign, no separators, no radix prefix). An untyped exact
    /// constant that only an `inf` slot (or a value-joining `inf` operand)
    /// can hold. Self-contained so constant folding needs no interner.
    BigInt(Box<str>),

    /// Widthless infinity literal (`∞`); negated via unary `HirUnOp::Neg` for `-∞`.
    /// Materializes into a concrete IEEE float infinity when claimed by a float context,
    /// or acts as an unbounded bound in range contexts.
    Infinity,

    /// Widthless non-number literal (`NaN`).
    /// Materializes into a concrete IEEE float NaN when claimed by a float context.
    NaN,

    /// Finite floating value produced by compiler folding or synthetic lowering;
    /// authored decimal literals lower as [`Self::FloatText`], and authored `∞`
    /// and `nan` lower as [`Self::Infinity`] and [`Self::NaN`].
    Float(f64),

    /// Decimal literal carrying exact digit text. `value` re-derives f64
    /// exactly as the `Float` path always did; `text` preserves the decimal
    /// spelling for scaled-integer decimal widths; `atom` records that an
    /// authored math constant glyph (`π`) supplied the digits, so a written
    /// decimal equal to those digits stays an ordinary decimal.
    FloatText {
        /// Lexer-computed floating approximation.
        value: f64,

        /// Exact literal digit text in the associated interner.
        text: Symbol,

        /// The authored math constant the digits came from, or `None` for an
        /// ordinary decimal literal.
        atom: Option<radix_lexer::MathAtom>,
    },

    /// String contents without delimiters; authored escapes remain in the
    /// interner for later decoding.
    String(Symbol),

    /// Single-quoted ASCII character payload.
    Ascii(Symbol),

    /// Byte-literal payload as raw hex text and whitespace, not decoded
    /// bytes; semantic analysis validates the hex pairs.
    Bytes(Symbol),
    /// Compile-time JSON object literal typed `valor`. The payload is the parsed
    /// constant JSON tree carried straight from the AST; duplicate keys are
    /// rejected in the typecheck pass.
    JsonValue(JsonValue),
    /// Inline regex literal: the pattern body between slashes, plus a flags
    /// slot the surface syntax never fills (`None` from lowering; the slot
    /// exists for consumers that carry flags).
    Regex(Symbol, Option<Symbol>),

    /// Boolean literal.
    Bool(bool),

    /// The null literal (`nulla`, en `null`).
    Nil,
}

/// Binary operator taxonomy after lexical/operator resolution.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum HirBinOp {
    /// Addition.
    Add,

    /// Subtraction.
    Sub,

    /// Multiplication.
    Mul,

    /// Division with type-dependent result/rounding semantics.
    Div,

    /// True division (`÷`), distinct from ordinary division: always f64,
    /// including on integer operands.
    TrueDiv,

    /// Remainder.
    Mod,

    // Glyph products (tensor-glyphs family; multiplicative precedence):
    // `·` inner product (dot/matvec/matmul), `×` cross product of 3-vectors,
    // `⊗` outer/Kronecker product, `⊙` elementwise product, `⊘` elementwise
    // division. Lanes that have not implemented the glyph surface fail
    // closed on these before any lowering or emission.
    Dot,
    Cross,
    TensorProduct,
    Hadamard,
    HadamardDiv,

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

    /// Logical conjunction.
    And,

    /// Logical disjunction.
    Or,

    /// Nullish coalescing (`vel`), retaining the fallback as the right
    /// operand.
    Coalesce,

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

    /// Value-form `est`; the type predicate is
    /// [`HirExpressionKind::TypeCheck`] instead.
    Is,

    /// Negated value-form `est`.
    IsNot,

    /// Range test.
    InRange,

    /// Between test.
    Between,

    /// Negated range test.
    NotInRange,

    /// Negated between test.
    NotBetween,

    /// Reverse membership test (`∋`); preserves written operand order (carrier on left).
    Contains,

    /// Negated reverse membership test (`∌`); preserves written operand order (carrier on left).
    NotContains,
}

impl HirBinOp {
    /// Return whether this is one of the tensor-glyphs product operators
    /// (`·` `×` `⊗` `⊙` `⊘`). Lanes that have not implemented the glyph surface
    /// fail closed on these before any lowering or emission.
    #[must_use]
    pub fn is_glyph_product(&self) -> bool {
        matches!(
            self,
            Self::Dot | Self::Cross | Self::TensorProduct | Self::Hadamard | Self::HadamardDiv
        )
    }

    /// Unicode spelling of a glyph operator: the glyph products and `÷` true
    /// division (named in diagnostics); `None` for ops with no glyph spelling.
    #[must_use]
    pub fn glyph_spelling(&self) -> Option<&'static str> {
        match self {
            Self::Dot => Some("⋅"),
            Self::Cross => Some("×"),
            Self::TensorProduct => Some("⊗"),
            Self::Hadamard => Some("⊙"),
            Self::HadamardDiv => Some("⊘"),
            Self::TrueDiv => Some("÷"),
            _ => None,
        }
    }
}

/// Unary operator taxonomy after lexical/operator resolution.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum HirUnOp {
    /// Numeric negation (`-`); integer literals stay unsigned magnitudes.
    Neg,

    /// Logical negation (`non`).
    Not,

    /// Bitwise complement (`∼`).
    BitNot,
}

/// Reference expression mode.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum HirRefKind {
    /// Shared borrow/reference.
    Shared,

    /// Mutable borrow/reference.
    Mutable,
}

/// One `casu` arm in a `discerne` expression.
///
/// Patterns introduce definitions and are therefore part of the HIR semantic
/// surface, not parser-only syntax.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirMatchArm {
    /// Patterns this arm matches, in authored order.
    pub patterns: Vec<HirPattern>,

    /// The arm's value expression.
    pub body: HirExpression,

    /// Source span of the arm.
    pub span: Span,
}

/// One arm in a compile-time [`HirExpressionKind::PolicyDispatch`] (`discerne P`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirPolicyDispatchArm {
    /// Policy member pattern or catchall matched by this arm.
    pub pattern: HirPolicyPattern,

    /// `true` when lowered from a trailing `ceterum` / `else` clause rather than `casu _`.
    pub is_default: bool,

    /// Arm body expression (a block expression).
    pub body: HirExpression,

    /// Source span of the arm.
    pub span: Span,
}

/// Compile-time pattern matching a bounded `via` policy parameter inside `PolicyDispatch`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirPolicyPattern {
    /// Bare domain member spelling (`casu half`).
    Member(Symbol),

    /// Catchall pattern (`casu _` or trailing `ceterum`).
    Wildcard,

    /// Alternative policy patterns (`casu a aut b`).
    Or(Vec<HirPolicyPattern>),
}

impl HirPolicyPattern {
    /// Return `true` when this pattern matches the concrete policy member `member`.
    #[must_use]
    pub fn matches_member(&self, member: Symbol) -> bool {
        match self {
            Self::Member(candidate) => *candidate == member,
            Self::Wildcard => true,
            Self::Or(alternatives) => alternatives
                .iter()
                .any(|alternative| alternative.matches_member(member)),
        }
    }

    /// Return `true` when this pattern matches every member of any policy domain.
    #[must_use]
    pub fn is_catchall(&self) -> bool {
        match self {
            Self::Member(_) => false,
            Self::Wildcard => true,
            Self::Or(alternatives) => alternatives.iter().any(Self::is_catchall),
        }
    }
}

/// Pattern taxonomy for `discerne` and related binding positions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum HirPattern {
    /// Wildcard pattern that binds nothing.
    Wildcard,

    /// New binding introduced by the pattern.
    Binding(DefId, Symbol),

    /// Alias binding layered over another pattern.
    Alias(DefId, Symbol, Box<HirPattern>),

    /// Resolved enum/variant pattern with nested subpatterns.
    Variant(DefId, Vec<HirPattern>),

    /// A type predicate pattern. `candidate` preserves a same-spelled variant
    /// so semantic checking can apply the scrutinee-directed discrimination
    /// rule before emission; `binding` names the narrowed value, if any.
    TypeTest {
        ty: TypeId,
        candidate: Option<DefId>,
        binding: Option<(DefId, Symbol)>,
    },

    /// A family predicate (`ratio`/`record` or `tensor`) resolved against a closed scrutinee set.
    /// `resolved` is populated only when exactly one member has that family; consumers must not
    /// treat an unresolved family as a wildcard or infer a target from its spelling.
    Family {
        family: HirPatternFamily,
        binding: Option<(DefId, Symbol)>,
        resolved: Option<TypeId>,
    },

    /// Alternatives for one subject pattern, written `casu A aut B`.
    ///
    /// Every alternative shares one binding environment; semantic checking
    /// rejects alternatives that do not bind the same names and types.
    Or(Vec<HirPattern>),

    /// Literal pattern.
    Literal(HirLiteral),

    /// Negated number literal pattern (`casu -1`, `casu -2.5`, `casu -∞`).
    ///
    /// WHY: `HirLiteral::Int` / `HirLiteral::IntText` carry an unsigned
    /// magnitude, so the sign lives on the pattern. The payload is always
    /// `Int`, `IntText`, `Float`, or `FloatText` holding the non-negative
    /// magnitude (`casu -0b1` keeps `IntText` with spelling `0b1`).
    NegatedLiteral(HirLiteral),
}

/// Closed concrete type families that may be selected by a family pattern.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HirPatternFamily {
    /// Structural records (`ratio` in the canonical locale).
    Record,
    /// Dense tensors.
    Tensor,
}

/// One unrolled field step of an [`HirExpressionKind::ForFields`] walk.
///
/// The step owns a checked clone of the authored body whose local definition
/// identities were remapped away from the authored body's, so every step is
/// independently typed and lowered. Step order is for determinism only; no
/// field order is promised to a program.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirFieldStep {
    /// Field spelling, bound to the walk's `name` binder.
    pub name: Symbol,

    /// Checked body clone for this field.
    pub body: Box<HirBlock>,
}
