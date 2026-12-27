//! AST-to-HIR construction after definition collection and name resolution.
//!
//! This module coordinates declaration/entry partitioning, local binding scopes,
//! synthetic identities, test-function expansion, and presentation capture. Sibling
//! modules own declaration, statement, expression, pattern, annotation, and type
//! lowering. Type compatibility, exhaustiveness, flow analysis, target admission,
//! and execution are deliberately left to subsequent phases. This is part of
//! semantic analysis, but producing HIR alone does not establish analyzed HIR.
//!
//! `lower` borrows one parsed `Program`, its prepared `Resolver`, and the matching
//! `TypeTable` and `Interner`. Optional CLI, reader-locale, and annotation-contract
//! metadata must describe that same source context. Collection/resolution must have
//! established coherent definition identities; inspection and error-reporting paths
//! may still supply unresolved uses. The result pairs `HirModule` with its
//! `HirPresentation` sidecar and a separate list of `LowerError`s. Types and symbols
//! may be interned, and sibling lowering may extend resolver metadata; no files are
//! opened, tools launched, or source/build-time expressions executed here.
//!
//! Resolver definitions retain their `DefId`s. Lowering allocates local/recovery
//! definitions from `HIR_SYNTHETIC_DEF_ID_BASE`, relying on the definition-range
//! partition in `radix-types`. Node `HirId`s and presentation source anchors each
//! start at zero in separate per-run namespaces; none is a persistent source ID.
//! Retain the accompanying resolver, type table, interner, and presentation rather
//! than combining numerical handles from different runs. Source spans remain byte
//! ranges in the original source body, including on synthesized recovery nodes.
//!
//! Ordinary top-level declarations become items; executable statements form an
//! implicit entry unless an explicit `incipit` is present. Executable statements
//! beside an explicit entry are diagnosed rather than merged into that entry.
//! Most expression types remain `None` until typecheck, and recovery can leave
//! error expressions, wildcard/nil patterns, or synthetic unresolved references.
//! Diagnostics accumulate while traversal continues: callers must inspect them,
//! not infer validity from a returned tree or nonempty item list.
//!
//! The semantic coordinator in `crate::analyze_with_cli` converts lowering errors
//! to diagnostics and stops before typecheck if any error is present. On the
//! successful path, `passes::typecheck` and post-typecheck analyses establish the
//! facts needed by HIR consumers and HIR-to-MIR lowering in `radix-mir-lower`.
//! Presentation consumers, including the Faber re-emitter, use the sidecar to
//! retain comments, structural boundaries, and authored forms erased by lowering.

/// Transient lowering-to-typecheck metadata for a comma-separated `itera` head
/// that carries an `apud` clause.
#[derive(Debug, Clone)]
pub(crate) struct CommaHeadCoordMeta {
    /// Number of comma-separated clauses in this head (`>= 2`).
    pub clause_count: usize,
    /// For each provisionally bound head coordinate, the outer binding it
    /// shadowed before the loop (if any). Typecheck restores that outer binding
    /// if an inner clause source references a coordinate assigned to itself or
    /// a later clause, or reports `SEM001:unknown_identifier` when none existed.
    pub shadowed_outer: FxHashMap<radix_hir::DefId, radix_hir::DefId>,
}

/// HIR and presentation produced together for one source module, before typecheck.
///
/// Keep this pair with the resolver and arenas used to lower it: the fields
/// contain run-local IDs and interned handles. Construction does not prove that
/// lowering succeeded; `lower` returns diagnostics separately, and even an empty
/// diagnostic list does not establish final types or backend eligibility.
#[derive(Debug)]
pub struct LoweredProgram {
    /// The lowered module, including any recovery nodes. Empty `items` is valid
    /// for an entry-only or empty source; `entry: None` means no executable entry
    /// was formed, not necessarily failure.
    pub hir: HirModule,

    /// Presentation sidecar from the same run: trivia ownership, source anchors,
    /// structural ends, and authored-form witnesses. IDs refer to this `hir` and
    /// its arenas. An empty witness list means no records of that form were
    /// captured; the tree alone cannot reconstruct all authored distinctions.
    pub presentation: HirPresentation,

    /// Outermost loop expression IDs for comma-separated `itera` heads that
    /// carry an `apud` clause, mapped to their clause count and shadowed-outer
    /// bindings. Typecheck uses this transient table to split the flat head
    /// coordinate list across every clause once iterable ranks are known.
    pub(crate) comma_head_coords: FxHashMap<radix_hir::HirId, CommaHeadCoordMeta>,

    /// Source spans of authored member/method identifiers keyed by the lowered
    /// `MethodCall` / `Field` HIR expression ID, used for exact `TextEdit` spans
    /// on deprecated intrinsic and library-member diagnostics.
    pub(crate) member_name_spans: FxHashMap<radix_hir::HirId, radix_lexer::Span>,
}

/// Annotation lowering: parsed `@` metadata into `HirAnnotation` records.
pub mod annotation;
/// Declaration lowering: top-level declarations into `HirItem`s.
pub(crate) mod decl;
/// Compile-time initializer and `insere` file-embed lowering.
mod embed;
/// Expression lowering: parser expressions into HIR expression nodes.
pub(crate) mod expr;
pub(crate) use expr::INCLUSION_GLYPH_MARKER;
/// Shared literal mapping for expression and pattern lowering.
mod literal;
/// Pattern lowering for `discerne` arms and binding-sensitive forms.
mod pattern;

pub(crate) mod policy_domain;
/// Statement lowering: executable statements into HIR flow.
mod stmt;
/// Type-syntax lowering into interned semantic types.
mod types;

/// Pre-scanned generic parameter sort and optional resolved policy domain for a
/// local callable, used when lowering explicit call generic arguments before
/// later declarations have been lowered.
#[derive(Clone, Debug)]
pub(super) struct CallableGenericParamMeta {
    pub(super) kind: GenericParamKind,
    pub(super) policy_domain: Option<radix_types::PolicyDomain>,
}

/// One in-progress authored form node while an authored site lowers.
///
/// Child forms land here in lowering order as `HirTypeFormArg` entries;
/// `named` captures the resolved user-definition identity when the node
/// spelled a nominal/alias path, so the completed head can carry the authored
/// symbol path beside the semantic `DefId`.
#[derive(Default)]
pub(super) struct TypeFormFrame {
    /// Child forms in lowering order; they become the completed form's
    /// arguments.
    args: Vec<HirTypeFormArg>,
    /// The resolved definition and authored symbol path when the node spelled
    /// a nominal or alias path; `None` for structural type syntax.
    named: Option<(radix_types::DefId, Vec<Symbol>)>,
    /// The authored path of an imported alias with no definition of its own;
    /// `None` when this special alias witness was not encountered.
    imported_alias: Option<Vec<Symbol>>,
}

/// Enclosing control-flow frame tracked while lowering statement bodies.
///
/// Decides how `redde`, `siste`, `rumpe`, and `perge` lower inside carried-state
/// reductions without letting nested closures, term bodies, or loops steal or
/// hide each other's control boundaries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BodyFrame {
    /// Inner body of a carried-state `reduce ... with ... as ... { ... }`.
    Carried,
    /// Closure body: owns its own `redde` and forbids `siste`.
    Closure,
    /// `for ... thread` lane loop: forbids `siste` and owns loop exits.
    Thread,
    /// Ordinary loop (`for`, `while`, `do ... while`): owns `rumpe`/`perge`, transparent to `siste`/`redde`.
    Loop,
    /// Plain breakable `do { ... }` block: owns `rumpe`, transparent to `perge`/`siste`/`redde`.
    Breakable,
    /// Term/key body of `reduce via` or `scan via`: owns its own `redde` and forbids `siste`.
    TermBody,
    /// Key body of `sort via`: owns its own `redde`, forbids `siste`, and marks
    /// a bracketed return value as a lexicographic tuple key.
    SortKey,
}

/// Nominal fields used while synthesizing a destructured remainder.
///
/// Names and types belong to this lowering run. The parameter row preserves
/// declaration order so an applied generic class can substitute its type args.
#[derive(Clone)]
struct DestructureStructShape {
    fields: Vec<(Symbol, TypeId)>,
    type_params: Vec<(Symbol, GenericParamKind)>,
}

use crate::cli::{CliOperand, CliOption, CliProgram, CliType};
use crate::locale::LocalePack;
use crate::{
    AnnotationContractMetadata, Primitive, Resolver, SemanticErrorKind, SemanticParamMode, Type,
    TypeId, TypeTable,
};
use handroll::{FxHashMap, FxHashSet};
use radix_diagnostics::{DiagnosticArg, DiagnosticId};
use radix_hir::{
    HirAnnotation, HirBlock, HirBlockEnd, HirExpression, HirId, HirItem, HirModule, HirModuleEnd,
    HirOwnerRef, HirParamMode, HirPresentation, HirRegion, HirSourceAnchorId, HirStatement,
    HirStatementKind, HirTestBodyBoundary, HirTestHook, HirTestHookKind, HirTestMetadata,
    HirTestModifier, HirTrivia, HirTriviaAttachment, HirTriviaOwner, HirTriviaOwnerKind,
    HirTypeFormArg, HirVariantPath,
};
use radix_lexer::{Interner, Span, Symbol};
use radix_syntax::{
    BlockStmt, DescribeDecl, EntryStmt, GenericParamKind, Program, Stmt, StmtKind, TestCase,
    TestHookBlock, TestHookKind, TestModifier, Trivia, TypeMode,
};

/// Map a type-position access marker onto the HIR parameter-mode fact.
///
/// The type-position marker set (de/in/own/copy) is the source of truth for
/// parameter mode. `own`/`copy` are value-transfer markers whose fine
/// distinction lives on the marked type; the HIR param mode collapses both
/// to `Owned` (owned-by-callee), the same mode an unmarked parameter takes.
pub(super) fn type_mode_hir_param_mode(mode: TypeMode) -> HirParamMode {
    match mode {
        TypeMode::Ref => HirParamMode::Ref,
        TypeMode::Mut => HirParamMode::Mut,
        TypeMode::Own | TypeMode::Copy => HirParamMode::Owned,
    }
}

/// Map a type-position access marker onto the semantic parameter mode.
///
/// This is the fn-type/closure counterpart to `type_mode_hir_param_mode`:
/// `de` becomes a shared reference, `in` a mutable reference, and `own`/`copy`
/// value ownership. No type is interned by either mapping helper.
pub(super) fn type_mode_semantic_param_mode(mode: TypeMode) -> SemanticParamMode {
    match mode {
        TypeMode::Ref => SemanticParamMode::Ref,
        TypeMode::Mut => SemanticParamMode::MutRef,
        TypeMode::Own | TypeMode::Copy => SemanticParamMode::Owned,
    }
}

/// Stateful coordinator borrowing one module's resolver, type table, and interner.
///
/// Item-level lookup uses the prepared resolver; local scopes and synthetic IDs
/// are owned here. The context also accumulates presentation and diagnostics and
/// borrows optional metadata used to shape types and annotations. All supplied
/// handles must belong to the same front-end run; no compatibility check is made.
///
/// Prefer `lower` to obtain HIR, presentation, and diagnostics together. Direct
/// users must call `take_errors` after `lower_program` and must not treat the
/// returned HIR as analyzed. Use a fresh context for each program: lowering does
/// not reset counters, presentation, or auxiliary maps between calls.
pub struct Lowerer<'a> {
    /// Resolver produced by the previous compiler pass.
    resolver: &'a mut Resolver,

    /// Unbound namespace for synthesized Faber 1.x console operations.
    deprecated_io_console: Option<radix_hir::DefId>,

    /// Shared semantic type table used when lowering type syntax and CLI records.
    types: &'a mut TypeTable,

    /// Symbol interner used for annotation and diagnostic-sensitive spelling.
    interner: &'a mut Interner,

    /// Next per-HIR-node id assigned during this lowering run.
    next_id: u32,

    /// Next presentation source-anchor id assigned during this lowering run.
    ///
    /// A dedicated namespace, never overloaded with `HirId`: anchors identify
    /// legal trivia attachment boundaries, not semantic nodes.
    next_anchor_id: u32,

    /// Presentation sidecar accumulated while lowering: typed owners, ordered
    /// attachments, structural block ends, the program end, and the explicit
    /// entry-start anchor. Drained into `LoweredProgram` at the end of the run.
    presentation: HirPresentation,

    /// Outermost loop IDs of comma-separated `itera` heads that carry `apud`
    /// coordinates, paired with their splitting metadata for typecheck.
    comma_head_coords: FxHashMap<radix_hir::HirId, CommaHeadCoordMeta>,

    /// Source spans of authored member/method identifiers keyed by HIR expression ID.
    member_name_spans: FxHashMap<radix_hir::HirId, Span>,

    /// Indices into `presentation.variant_paths` of local parent-qualified
    /// spellings (`Color.rubrum`). Pruned per variant at the end of lowering
    /// when the same variant is also referenced bare by
    /// `prune_mixed_local_variant_paths`. Indices stay valid until that final prune.
    local_variant_path_indices: Vec<usize>,

    /// Owner context for authored-type capture inside annotation lowering.
    /// Set while lowering a carrying item's annotations; `None` leaves
    /// annotation type fields presentation-free.
    annotation_capture: Option<HirOwnerRef>,
    /// Current annotation's zero-based list position; `None` before any annotation
    /// has been lowered. The value remains after capture, so the owner also gates use.
    annotation_ordinal: Option<u32>,
    /// Next type-valued field position within the current annotation, reset for
    /// each annotation; this does not count ordinary scalar annotation fields.
    annotation_field_ordinal: u32,

    /// Authored type-form capture stack. Empty when no authored site is being
    /// lowered; every node inside a capture pushes one frame and completes it
    /// into a `radix_hir::HirTypeForm` when its lowering ends.
    form_frames: Vec<TypeFormFrame>,

    /// Next synthetic definition id for bindings that did not exist in resolver output.
    next_def_id: u32,

    /// Next lane-domain id for `thread lane` directives. One id per authored
    /// clause group, shared across its comma-head nests; meaningful only
    /// within this lowering run.
    next_lane_domain: u32,

    /// Recoverable lowering diagnostics collected instead of aborting the pass.
    errors: Vec<LowerError>,

    /// Best source span for diagnostics emitted by helpers without a narrower span.
    current_span: Span,

    /// Stack of function/block-local bindings visible only during lowering.
    local_scopes: Vec<FxHashMap<Symbol, radix_hir::DefId>>,

    /// Explicit local and parameter types, keyed by unique definition identity.
    local_types: FxHashMap<radix_hir::DefId, TypeId>,

    /// Local nominal field schemas retained for destructuring-rest records.
    /// Imported schemas remain available through the resolver's file metadata.
    destructure_struct_shapes: FxHashMap<radix_hir::DefId, DestructureStructShape>,

    /// Declared free-function return types for extracting known call subjects.
    destructure_callable_returns: FxHashMap<radix_hir::DefId, TypeId>,

    /// Pre-scanned generic parameter sorts and policy domains for local functions.
    callable_generic_params: FxHashMap<radix_hir::DefId, Vec<CallableGenericParamMeta>>,

    /// Pre-scanned generic parameter sorts and policy domains for local class methods.
    method_generic_params: FxHashMap<(radix_hir::DefId, Symbol), Vec<CallableGenericParamMeta>>,

    /// Current function's scalar/value parameter ordinals, used to keep
    /// runtime Figura references portable across file interfaces.
    parameter_ordinals: FxHashMap<radix_hir::DefId, u32>,

    /// Locals whose names stay admissible in extent positions: declared-size
    /// bindings (`let size R ← r` and static `const size N = 3`) are size terms,
    /// and integer-list bindings (locals and value parameters) keep the
    /// whole-shape value reading. Every other value binding is refused there:
    /// a bare `tf32[2, n]` annotation is an invisible int-to-size crossing,
    /// and refusing it keeps a store and its size witness on the same page.
    figura_extent_admissible_locals: FxHashSet<radix_hir::DefId>,

    /// Module-level `const size` declarations and their natural literals. They
    /// are pre-scanned so signatures can use them regardless of declaration order.
    module_static_sizes: FxHashMap<Symbol, u64>,

    /// Block-local static `const size N = 3` declarations, layered alongside
    /// `local_scopes`. A name resolves here only while no outer local shadows it.
    local_static_sizes: Vec<FxHashMap<Symbol, u64>>,

    /// Declared `let size`/`const size` bindings by definition identity. These
    /// are the runtime witnesses a ranged-policy end may name; an ordinary value
    /// binding is not a size term even when it is otherwise extent-admissible.
    size_witness_locals: FxHashSet<radix_hir::DefId>,

    /// Figura recursion inside a tuple/width extent position. Bare value
    /// names are refused only at this depth; a root-position name keeps the
    /// whole-shape list reading.
    figura_extent_nesting: u32,

    /// Figura recursion under a spelled `size` lift. The lift is the spelled
    /// store the same-page test requires, so its payload is admissible.
    figura_lift_nesting: u32,

    /// Type lowering inside a callable signature (parameters, return,
    /// alternate exit). There the bare-value-name extent refusal stands down:
    /// the signature-position crossing is the signature law's diagnostic,
    /// whose did-you-mean points at the `<size N>` slot, not at a store lift.
    signature_type_nesting: u32,

    /// Lexical generic-parameter names visible while lowering signatures.
    type_param_scopes: Vec<FxHashMap<Symbol, (radix_hir::DefId, GenericParamKind)>>,

    /// Current self type for lowering `ego` inside methods; `None` outside that
    /// context makes an `ego` reference a lowering error.
    current_ego_struct: Option<radix_hir::DefId>,

    /// Allow a bare generic nominal while lowering the target of a constructor
    /// object. Type annotations still reject omitted required arguments, but
    /// `C { ... }` needs to reach typecheck so its enclosing expected type can
    /// supply the witnesses.
    allow_bare_generic_construction: bool,

    /// Synthetic module import bindings created by `importa ex "faber:*"`.
    kernel_glob_imports: FxHashMap<(Symbol, Symbol), radix_hir::DefId>,

    /// Aliases introduced by `importa ex "faber:*"`.
    kernel_glob_aliases: FxHashSet<Symbol>,

    /// Validated CLI contract, when the entry point is a runnable CLI.
    cli_program: Option<&'a CliProgram>,

    /// Active reader pack for type-position source spelling bindings.
    locale_pack: Option<&'a LocalePack>,

    /// Resolved annotation-contract applications from the semantic contract pass.
    annotation_contracts: Option<&'a AnnotationContractMetadata>,

    /// Per-position `iuncta` labels extracted from the element type of a
    /// list-annotated local (`lista<iuncta<gx: A, B>>`), keyed by the local's
    /// `DefId`. Consumed by `itera` lowering to label the synthetic element
    /// local so by-label loop patterns resolve like binding-position forms.
    list_element_labels: FxHashMap<radix_hir::DefId, Vec<Option<Symbol>>>,

    /// Nesting depth of compile-time initializer trees being lowered (a
    /// module constant, a `=` local, or a genus field default). `insere` is
    /// legal only while this is non-zero; a `praefixum` body inherits the
    /// depth of the initializer that owns it.
    compile_time_depth: u32,

    /// Active control-flow frames for lowering `redde`, `siste`, `rumpe`, and `perge`.
    body_frames: Vec<BodyFrame>,

    /// Route prefix alias table (`prefix -> "@owner/pkg[/subpath]"`) for canonicalizing
    /// authored route literals on the wire while keeping authored text for formatting.
    route_aliases: std::collections::BTreeMap<String, String>,
}

/// A diagnostic recorded during AST-to-HIR construction, without rendered prose.
///
/// The lowerer accumulates these alongside recovery HIR. The semantic coordinator
/// converts each to a `SemanticError` using `kind`, `span`, and `args`; it does not
/// continue to typecheck when any resulting diagnostic is an error. The value
/// itself has no file I/O or rendering side effects.
#[derive(Debug, Clone)]
pub struct LowerError {
    /// Semantic diagnostic family. Most helpers use `LoweringError`; contextual
    /// checks such as embed admission can select a more specific family.
    pub kind: SemanticErrorKind,

    /// Named catalog facts, normally including an `issue` discriminator. Empty
    /// facts are representable but provide no issue-specific rendering contract.
    pub args: Vec<DiagnosticArg>,

    /// Source-body byte range used for the primary diagnostic; synthesized nodes
    /// use the nearest source construct or the lowerer's current span.
    pub span: Span,

    /// Central-registry diagnostic identity attached by lowering.
    pub diagnostic_id: Option<DiagnosticId>,
}

impl LowerError {
    /// Construct a lowering error identified by a central-registry [`DiagnosticId`].
    #[must_use]
    pub fn from_id(
        id: DiagnosticId,
        kind: SemanticErrorKind,
        extra_args: Vec<DiagnosticArg>,
        span: Span,
    ) -> Self {
        Self {
            kind,
            args: extra_args,
            span,
            diagnostic_id: Some(id),
        }
    }
}

impl<'a> Lowerer<'a> {
    /// Borrow prepared front-end state and create an empty one-program context.
    ///
    /// `resolver`, `types`, and `interner` must describe the same program and use
    /// the shared definition-ID range partition. Optional metadata must reference
    /// that same context. This constructor does not run collection, resolution,
    /// or metadata validation and records no diagnostics by itself.
    ///
    /// `None` CLI metadata leaves entry argument typing at the portable text-array
    /// shape; `None` locale metadata omits reader-pack bindings; `None` annotation
    /// contracts omits normalized contract applications. Counters start at zero
    /// for nodes/anchors and at the synthetic range base for new definitions.
    /// Scope stacks, presentation lists, and diagnostic storage start empty.
    pub fn new_with_contracts(
        resolver: &'a mut Resolver,
        types: &'a mut TypeTable,
        interner: &'a mut Interner,
        cli_program: Option<&'a CliProgram>,
        locale_pack: Option<&'a LocalePack>,
        annotation_contracts: Option<&'a AnnotationContractMetadata>,
    ) -> Self {
        Self {
            resolver,
            deprecated_io_console: None,
            types,
            interner,
            next_id: 0,
            next_anchor_id: 0,
            presentation: HirPresentation::empty(),
            comma_head_coords: FxHashMap::default(),
            member_name_spans: FxHashMap::default(),
            local_variant_path_indices: Vec::new(),
            form_frames: Vec::new(),
            annotation_capture: None,
            annotation_ordinal: None,
            annotation_field_ordinal: 0,
            next_def_id: radix_types::HIR_SYNTHETIC_DEF_ID_BASE,
            next_lane_domain: 0,
            errors: Vec::new(),
            current_span: Span::default(),
            local_scopes: Vec::new(),
            local_static_sizes: Vec::new(),
            size_witness_locals: FxHashSet::default(),
            local_types: FxHashMap::default(),
            destructure_struct_shapes: FxHashMap::default(),
            destructure_callable_returns: FxHashMap::default(),
            callable_generic_params: FxHashMap::default(),
            method_generic_params: FxHashMap::default(),
            parameter_ordinals: FxHashMap::default(),
            figura_extent_admissible_locals: FxHashSet::default(),
            module_static_sizes: FxHashMap::default(),
            figura_extent_nesting: 0,
            figura_lift_nesting: 0,
            signature_type_nesting: 0,
            type_param_scopes: Vec::new(),
            current_ego_struct: None,
            allow_bare_generic_construction: false,
            kernel_glob_imports: FxHashMap::default(),
            kernel_glob_aliases: FxHashSet::default(),
            cli_program,
            locale_pack,
            annotation_contracts,
            list_element_labels: FxHashMap::default(),
            compile_time_depth: 0,
            body_frames: Vec::new(),
            route_aliases: std::collections::BTreeMap::new(),
        }
    }

    /// Expand an authored route symbol through [`Self::route_aliases`] into its canonical wire
    /// symbol, leaving built-in, already-scoped, or unaliased routes unchanged.
    pub(super) fn canonicalize_route_symbol(&mut self, authored: Symbol) -> Symbol {
        if self.route_aliases.is_empty() {
            return authored;
        }
        let expanded = {
            let route = self.interner.resolve(authored);
            match crate::passes::routes::expand_route(route, &self.route_aliases) {
                Ok(std::borrow::Cow::Owned(canonical)) => Some(canonical),
                _ => None,
            }
        };
        match expanded {
            Some(canonical) => self.interner.intern(&canonical),
            None => authored,
        }
    }

    /// Form a path to the unbound console namespace.
    fn deprecated_io_receiver(&mut self, span: Span) -> Option<radix_hir::HirExpression> {
        let def_id = match self.deprecated_io_console {
            Some(def_id) => def_id,
            None => {
                let def_id = crate::deprecated_io::register(self.resolver, self.interner)?;
                self.deprecated_io_console = Some(def_id);
                def_id
            }
        };
        Some(radix_hir::HirExpression {
            id: self.next_hir_id(),
            kind: radix_hir::HirExpressionKind::Path(def_id),
            ty: None,
            span,
        })
    }

    /// Preserve a qualified variant spelling that would otherwise disappear
    /// when lowering the reference to its resolved `DefId`: a module-qualified
    /// path (`ns.Variant`, `ns.Type.Variant`) or a local parent-qualified one
    /// (`Color.rubrum`). The formatter must re-emit the spelling that was
    /// written, so the authored form survives a lower/re-emit round trip.
    /// Paths shorter than two segments, unknown prefixes, and prefixes that are
    /// neither modules nor two-segment enum parents are ignored. Local enum
    /// records are marked for final pruning because the sidecar is per variant,
    /// not per use site. No variant membership check is performed here.
    pub(super) fn record_variant_path(&mut self, def_id: radix_hir::DefId, path: &[Symbol]) {
        if path.len() < 2 {
            return;
        }
        let Some(namespace_def) = self.lookup_name(path[0]) else {
            return;
        };
        let namespace_kind = self
            .resolver
            .get_symbol(namespace_def)
            .map(|symbol| symbol.kind);
        match namespace_kind {
            Some(crate::SymbolKind::Module) => {}
            Some(crate::SymbolKind::Enum) if path.len() == 2 => {
                self.local_variant_path_indices
                    .push(self.presentation.decls.variant_paths.len());
            }
            _ => return,
        }
        self.presentation.decls.variant_paths.push(HirVariantPath {
            def_id,
            path: path.to_vec(),
        });
    }

    /// Enter a lexical scope of generic-parameter names for signature lowering.
    ///
    /// Later entries with the same name replace earlier ones in this layer;
    /// innermost layers shadow outer layers. Pair with `pop_type_params`.
    pub(super) fn push_type_params(
        &mut self,
        params: impl IntoIterator<Item = (radix_hir::DefId, Symbol, GenericParamKind)>,
    ) {
        let mut layer = FxHashMap::default();
        for (def_id, name, kind) in params {
            layer.insert(name, (def_id, kind));
        }
        self.type_param_scopes.push(layer);
    }

    /// Leave the innermost type-parameter scope; an empty stack is a no-op.
    pub(super) fn pop_type_params(&mut self) {
        self.type_param_scopes.pop();
    }

    /// True when `name` is a body-visible `typus` (type) generic parameter.
    pub(super) fn is_lexical_type_param(&self, name: Symbol) -> bool {
        self.lexical_generic_param_kind(name)
            .is_some_and(|kind| kind == GenericParamKind::Type)
    }

    /// The declared kind (`typus` or `magnitudo`) of a body-visible generic
    /// parameter name, or `None` when the name is not a lexical generic.
    pub(super) fn lexical_generic_param_kind(&self, name: Symbol) -> Option<GenericParamKind> {
        self.lexical_type_param(name).map(|(_, kind)| kind)
    }

    /// True when `name` denotes an active, unshadowed compile-time policy
    /// parameter (`via P`) in the enclosing declaration's generic scope.
    pub(super) fn is_policy_param(&self, name: Symbol) -> bool {
        if self
            .local_scopes
            .iter()
            .rev()
            .any(|scope| scope.contains_key(&name))
        {
            return false;
        }
        if matches!(
            self.lexical_generic_param_kind(name),
            Some(GenericParamKind::Policy)
        ) {
            return true;
        }
        self.resolver
            .lookup(name)
            .and_then(|def_id| self.resolver.get_symbol(def_id))
            .is_some_and(|symbol| symbol.kind == crate::SymbolKind::PolicyParam)
    }

    /// The HIR type-parameter entry (its `HirTypeParam` def and kind) for a
    /// body-visible generic parameter name, innermost scope first. `None` means
    /// no lexical layer has that name; it says nothing about resolver types.
    fn lexical_type_param(&self, name: Symbol) -> Option<(radix_hir::DefId, GenericParamKind)> {
        self.type_param_scopes
            .iter()
            .rev()
            .find_map(|layer| layer.get(&name).copied())
    }

    /// Lower the context's one prepared syntax program into a module, not analyzed HIR.
    ///
    /// Call once on a fresh context with the program matching its resolver and
    /// arenas. Declarations become items in source order, except for declaration
    /// expansions and injected builtin items. Executable top-level statements
    /// become an implicit entry; an explicit `incipit` supplies its own block and
    /// entry metadata instead. An empty source can yield no items and no entry.
    /// Entry annotations, argument name, and async posture are empty/absent/false
    /// for implicit entries. Expression types may still be `None`.
    ///
    /// This mutates the borrowed front-end state and accumulates presentation and
    /// diagnostics without returning them. Prefer `lower` for the complete result.
    ///
    /// # Errors
    ///
    /// Records structural and delegated lowering failures for `take_errors` while
    /// retaining recovery HIR. Executable statements beside an explicit entry
    /// record `top_level_statement_beside_entry` and are not merged into its body.
    /// This method does not validate multiple explicit entries itself: later
    /// entries replace earlier ones, so callers must enforce any uniqueness rule.
    pub fn lower_program(&mut self, program: &Program) -> HirModule {
        // A static size at module scope is a constant item, not an implicit-entry
        // local. Its value is needed while earlier or later callable signatures lower.
        self.module_static_sizes = crate::passes::resolve::collect_module_static_sizes(program);
        // Import items and uses must share IDs regardless of their textual order.
        self.collect_kernel_glob_imports(program);
        self.collect_callable_generic_params(program);
        self.lower_region(program);

        let mut items = Vec::new();
        let mut entry = None;
        let mut entry_annotations = Vec::new();
        let mut entry_args_name = None;
        let mut entry_is_async = false;
        let mut implicit_entry_stmts = Vec::new();
        let mut implicit_entry_scope = false;
        let mut beside_entry_spans = Vec::new();

        for stmt in &program.statements {
            self.current_span = stmt.span;

            if let StmtKind::Entry(entry_stmt) = &stmt.kind {
                let (block, annotations, args_name, is_async) =
                    self.lower_incipit_entry(stmt, entry_stmt);
                entry_annotations = annotations;
                entry_args_name = args_name;
                entry_is_async = is_async;
                entry = Some(block);
            } else {
                let lowered_items = self.lower_stmt_items(stmt);
                // A suite holding no case lowers to no item; it is still a
                // declaration, never an executable statement for the entry.
                let is_suite = matches!(&stmt.kind, StmtKind::Describe(_));
                if lowered_items.is_empty() && !is_suite {
                    // Keep one scope across all implicit-entry statements so a local
                    // introduced by an earlier statement resolves in later ones.
                    if !implicit_entry_scope {
                        self.push_scope();
                        implicit_entry_scope = true;
                    }
                    // Declarations whose lowering failed already carry their own
                    // error; only executable statement kinds can sit beside `incipit`.
                    if !matches!(
                        &stmt.kind,
                        StmtKind::Var(_)
                            | StmtKind::Func(_)
                            | StmtKind::Class(_)
                            | StmtKind::Enum(_)
                            | StmtKind::Union(_)
                            | StmtKind::Interface(_)
                            | StmtKind::TypeAlias(_)
                            | StmtKind::Schema(_)
                            | StmtKind::Space(_)
                            | StmtKind::Import(_)
                            | StmtKind::Test(_)
                            | StmtKind::Describe(_)
                            | StmtKind::Entry(_)
                    ) {
                        beside_entry_spans.push(stmt.span);
                    }
                    if matches!(&stmt.kind, StmtKind::YieldAwait(_)) {
                        let lowered = stmt::lower_stmt_expanded(self, stmt);
                        self.attach_stmt_trivia(stmt, &lowered);
                        implicit_entry_stmts.extend(lowered);
                    } else {
                        let lowered = stmt::lower_stmt(self, stmt);
                        self.attach_stmt_trivia(stmt, std::slice::from_ref(&lowered));
                        implicit_entry_stmts.push(lowered);
                    }
                } else {
                    self.attach_item_trivia(stmt, &lowered_items);
                    items.extend(lowered_items);
                }
            }
        }

        if implicit_entry_scope {
            self.pop_scope();
        }

        // Retain presentation/diagnostics from rejected beside-entry statements,
        // but do not silently append their execution to an explicit entry.
        if entry.is_some() {
            for span in beside_entry_spans {
                self.error_with_args_at(
                    DiagnosticId::TopLevelStatementBesideEntry,
                    Vec::new(),
                    span,
                );
            }
        }

        if entry.is_none() && !implicit_entry_stmts.is_empty() {
            let span = implicit_entry_stmts
                .first()
                .map_or_else(Span::default, |stmt| stmt.span);
            entry = Some(HirBlock::simple(implicit_entry_stmts, None, span));
        }

        self.attach_program_end(program);

        crate::builtins::inject_hir_items(
            &mut items,
            program,
            self.resolver,
            self.types,
            self.interner,
            self.locale_pack,
        );

        HirModule {
            items,
            entry,
            entry_annotations,
            entry_args_name,
            entry_is_async,
        }
    }

    /// Lower one explicit `incipit` entry into its block and entry metadata.
    ///
    /// Explicit entry (`incipit`) leading trivia renders at the entry-start
    /// owner; the entry block itself has no semantic node id, so the owner
    /// carries no back-reference. Without leading trivia the start anchor is
    /// absent, but `entry_explicit` still records the authored entry form.
    /// A named argument creates a runtime-provided, immutable local with no
    /// initializer before the body; `exitus`, when present, becomes the tail.
    fn lower_incipit_entry(
        &mut self,
        stmt: &Stmt,
        entry_stmt: &EntryStmt,
    ) -> (HirBlock, Vec<HirAnnotation>, Option<Symbol>, bool) {
        let entry_trivia = Self::hir_trivia(&stmt.leading_trivia);
        let start_anchor = self.register_attachment(HirTriviaOwnerKind::Entry, None, entry_trivia);
        self.presentation.trivia.entry = radix_hir::HirEntryPresentation::Explicit { start_anchor };
        let entry_annotations = self.lower_annotations(&stmt.annotations);
        let entry_args_name = entry_stmt.args.as_ref().map(|ident| ident.name);
        let entry_is_async = entry_stmt.is_async;
        // `incipit` introduces an entry-local scope and may synthesize a CLI
        // args local before the user-authored body statements.
        self.push_scope();
        let mut args_binding = None;
        if let Some(args) = &entry_stmt.args {
            let def_id = self.next_def_id();
            self.bind_local(args.name, def_id);
            args_binding = Some((args.name, args.span, def_id));
        }
        let mut block = self.lower_ergo_body(&entry_stmt.body);
        if let Some((name, span, def_id)) = args_binding {
            block.statements.insert(
                0,
                HirStatement {
                    id: self.next_hir_id(),
                    kind: HirStatementKind::Local(radix_hir::HirLocal {
                        def_id,
                        name,
                        ty: Some(self.incipit_args_type()),
                        init: None,
                        mutable: false,
                        is_await: false,
                        runtime_provided: true,
                        await_store: None,
                        size: radix_hir::HirLocalSize::None,
                    }),
                    span,
                },
            );
        }
        // Preserve exitus as the tail expression of the entry block.
        if let Some(exitus) = &entry_stmt.exitus {
            let exitus_expr = self.lower_expr(exitus);
            block.expr = Some(Box::new(exitus_expr));
        }
        self.pop_scope();
        (block, entry_annotations, entry_args_name, entry_is_async)
    }

    /// Attach the program-end trivia owner (trivia before EOF, including a
    /// comment-only file) and record it in the presentation.
    fn attach_program_end(&mut self, program: &Program) {
        let program_end_id = self.next_anchor();
        self.presentation.trivia.program_end = HirModuleEnd {
            id: program_end_id.clone(),
            span: program.span,
        };
        let end_trivia = Self::hir_trivia(&program.end_trivia);
        self.register_attachment_at(
            program_end_id,
            HirTriviaOwnerKind::ProgramEnd,
            None,
            end_trivia,
        );
    }

    /// Drain diagnostics in insertion order, leaving an empty error buffer.
    ///
    /// An empty result means no diagnostics remain buffered, not that typecheck
    /// succeeded or that no earlier call already drained errors. Counters,
    /// borrowed arenas, presentation, and scopes are unchanged.
    pub fn take_errors(&mut self) -> Vec<LowerError> {
        std::mem::take(&mut self.errors)
    }

    /// Allocate a run-local node ID, independent of resolver and anchor IDs.
    /// Allocation order is traversal order, not a persistent source identity;
    /// this counter uses ordinary `u32` arithmetic, without overflow diagnostics.
    fn next_hir_id(&mut self) -> HirId {
        let id = self.next_id;
        self.next_id += 1;
        HirId(id)
    }

    /// Allocate an unregistered definition ID in the lowering synthetic range.
    /// Callers separately bind the ID locally or register any resolver metadata.
    /// Uses ordinary `u32` arithmetic; no range-exhaustion diagnostic is emitted.
    pub(super) fn next_def_id(&mut self) -> radix_hir::DefId {
        let id = self.next_def_id;
        self.next_def_id += 1;
        radix_hir::DefId(id)
    }

    /// Allocate the next lane-domain id for a `thread lane` clause group.
    ///
    /// The directive binds no name, so no definition is registered: the id
    /// only lets re-emission tell one authored clause group's comma head
    /// apart from two nested `thread lane` loops.
    pub(super) fn next_lane_domain(&mut self) -> u32 {
        let id = self.next_lane_domain;
        self.next_lane_domain += 1;
        id
    }

    /// Allocate the next presentation source-anchor id.
    ///
    /// Anchors live in a dedicated namespace (never `HirId`) local to this run.
    /// Each call reserves one attachment boundary with ordinary `u32` arithmetic;
    /// the anchor can exist without an owner record when no trivia is attached.
    fn next_anchor(&mut self) -> HirSourceAnchorId {
        let id = self.next_anchor_id;
        self.next_anchor_id += 1;
        HirSourceAnchorId(id)
    }

    /// Record the file's `regio` declaration and its module doc.
    ///
    /// The declaration's leading trivia is registered like any other owner so
    /// re-emission keeps every comment; the doc is only the comment block
    /// directly above the declaration — a block separated from it by a blank
    /// line is a note, not documentation.
    fn lower_region(&mut self, program: &Program) {
        let Some(region) = &program.region else {
            return;
        };
        let trivia = Self::hir_trivia(&region.leading_trivia);
        let anchor = self.register_attachment(HirTriviaOwnerKind::Region, None, trivia);
        self.presentation.trivia.region = Some(HirRegion {
            name: region.name.name,
            span: region.span,
            anchor,
            doc: attached_doc_lines(&region.leading_trivia),
        });
    }

    /// Convert syntax trivia into HIR presentation trivia, preserving order.
    fn hir_trivia(trivia: &[Trivia]) -> Vec<HirTrivia> {
        trivia
            .iter()
            .map(|item| match item {
                Trivia::CommentLine(comment) => HirTrivia::CommentLine {
                    text: comment.text,
                    span: comment.span,
                },
                Trivia::Newline(newline) => HirTrivia::Newline { span: newline.span },
            })
            .collect()
    }

    /// Register a typed owner plus its ordered attachment at a fresh anchor.
    ///
    /// No owner record is created for an empty trivia list: the sidecar stays
    /// small and only real attachment boundaries appear in it.
    fn register_attachment(
        &mut self,
        kind: HirTriviaOwnerKind,
        semantic: Option<HirOwnerRef>,
        trivia: Vec<HirTrivia>,
    ) -> Option<HirSourceAnchorId> {
        if trivia.is_empty() {
            return None;
        }
        let id = self.next_anchor();
        self.presentation.trivia.owners.push(HirTriviaOwner {
            id: id.clone(),
            kind,
            semantic,
        });
        self.presentation
            .trivia
            .attachments
            .push(HirTriviaAttachment {
                anchor: id.clone(),
                leading: trivia,
            });
        Some(id)
    }

    /// Register a typed owner plus its ordered attachment at an existing anchor.
    ///
    /// Structural ends reserve anchors even without trivia. Empty trivia is a
    /// no-op here; otherwise the caller must supply an anchor not already used
    /// for another owner, since this helper does not deduplicate attachments.
    fn register_attachment_at(
        &mut self,
        id: HirSourceAnchorId,
        kind: HirTriviaOwnerKind,
        semantic: Option<HirOwnerRef>,
        trivia: Vec<HirTrivia>,
    ) {
        if trivia.is_empty() {
            return;
        }
        self.presentation.trivia.owners.push(HirTriviaOwner {
            id: id.clone(),
            kind,
            semantic,
        });
        self.presentation
            .trivia
            .attachments
            .push(HirTriviaAttachment {
                anchor: id,
                leading: trivia,
            });
    }

    /// Attach one source statement's leading trivia to its first rendered HIR
    /// node (the expansion-first-node rule).
    ///
    /// A one-to-many statement attaches exactly once, to the first rendered
    /// statement. When the statement renders zero nodes and still carries a
    /// comment, the comment has no owner: lowering diagnoses rather than
    /// silently dropping or guessing a fallback.
    fn attach_stmt_trivia(&mut self, stmt: &Stmt, lowered: &[HirStatement]) {
        let trivia = Self::hir_trivia(&stmt.leading_trivia);
        if trivia.is_empty() {
            return;
        }
        let Some(first) = lowered.first() else {
            self.error_with_args_at(DiagnosticId::CommentWithoutOwner, Vec::new(), stmt.span);
            return;
        };
        self.register_attachment(
            HirTriviaOwnerKind::Statement,
            Some(HirOwnerRef::Hir(first.id)),
            trivia,
        );
    }

    /// Attach one top-level item statement's leading trivia to its first
    /// rendered item (the expansion-first-node rule for items).
    ///
    /// `FuncDecl` carries its own (parser-empty today) leading-trivia carrier;
    /// when present it merges after the statement carrier in source order so no
    /// claimed comment is dropped by lowering.
    fn attach_item_trivia(&mut self, stmt: &Stmt, items: &[HirItem]) {
        let mut trivia = Self::hir_trivia(&stmt.leading_trivia);
        if let StmtKind::Func(decl) = &stmt.kind {
            trivia.extend(Self::hir_trivia(&decl.leading_trivia));
        }
        if trivia.is_empty() {
            return;
        }
        let Some(first) = items.first() else {
            self.error_with_args_at(DiagnosticId::CommentWithoutOwner, Vec::new(), stmt.span);
            return;
        };
        self.register_attachment(
            HirTriviaOwnerKind::Item,
            Some(HirOwnerRef::Hir(first.id)),
            trivia,
        );
    }

    /// Allocate the structural end of one authored executable block.
    ///
    /// Each call allocates an end and appends it to `presentation.block_ends`,
    /// even when end trivia is empty. A caller retaining the block must carry the
    /// returned end into `HirBlock::end`; flattening statements alone loses that
    /// tree-side boundary without removing its sidecar record.
    fn block_end_for(&mut self, block: &BlockStmt) -> HirBlockEnd {
        let id = self.next_anchor();
        let end = HirBlockEnd {
            id: id.clone(),
            span: block.span,
        };
        self.presentation.trivia.block_ends.push(end.clone());
        let end_trivia = Self::hir_trivia(&block.end_trivia);
        self.register_attachment_at(id, HirTriviaOwnerKind::BlockEnd, None, end_trivia);
        end
    }

    /// Resolve an item-level name, falling back to a synthetic id for recovery.
    ///
    /// A fallback here keeps malformed or partially resolved programs lowering
    /// far enough for later passes to attach more diagnostics to the same HIR.
    pub(super) fn def_id_for(&mut self, name: Symbol) -> radix_hir::DefId {
        self.resolver
            .lookup(name)
            .unwrap_or_else(|| self.next_def_id())
    }

    /// Enter a new function/block-local scope; names bound until the matching
    /// `pop_scope` shadow the same names in outer scopes.
    pub(super) fn push_scope(&mut self) {
        self.local_scopes.push(FxHashMap::default());
        self.local_static_sizes.push(FxHashMap::default());
    }

    /// Leave the innermost local scope; an empty stack is a no-op. Per-definition
    /// type and label maps are not pruned here because IDs remain unique per run.
    pub(super) fn pop_scope(&mut self) {
        self.local_scopes.pop();
        self.local_static_sizes.pop();
    }

    /// Record a block-local size declaration's literal snapshot in the innermost
    /// scope, so a later ranged-policy end can resolve it. Both `const size N = 3`
    /// and the write-once `let size N ← 3` fix the value. No scope is a no-op.
    pub(super) fn record_local_static_size(&mut self, name: Symbol, value: u64) {
        if let Some(scope) = self.local_static_sizes.last_mut() {
            scope.insert(name, value);
        }
    }

    /// Bind `name` to `def_id` in the innermost open scope. Binding with no
    /// scope open is a no-op; callers push a scope first. Rebinding the same
    /// name replaces that layer's prior identity without a duplicate diagnostic.
    pub(super) fn bind_local(&mut self, name: Symbol, def_id: radix_hir::DefId) {
        if let Some(scope) = self.local_scopes.last_mut() {
            scope.insert(name, def_id);
        }
    }

    /// Resolve a name innermost local scope first, then through the resolver.
    /// `None` when neither knows the name.
    pub(super) fn lookup_name(&self, name: Symbol) -> Option<radix_hir::DefId> {
        for scope in self.local_scopes.iter().rev() {
            if let Some(def_id) = scope.get(&name) {
                return Some(*def_id);
            }
        }
        self.resolver.lookup(name)
    }

    /// Pre-resolve kernel glob imports (`importa ex "faber:*" ...`).
    ///
    /// Every module of the compiled-in kernel manifest receives one stable
    /// synthetic `DefId` per (alias, module) pair before any statement
    /// lowers, so the synthesized import items and later
    /// `alias.modulum.member` references share one identity. Only named
    /// imports qualify; the alias is recorded separately so a reference
    /// through it to a module the manifest does not carry can fail closed
    /// with a precise unknown-module diagnostic.
    fn collect_kernel_glob_imports(&mut self, program: &Program) {
        for stmt in &program.statements {
            let StmtKind::Import(decl) = &stmt.kind else {
                continue;
            };
            if decl.target.is_some() {
                continue;
            }
            if self.interner.resolve(decl.path) != crate::kernel::KERNEL_GLOB_IMPORT {
                continue;
            }
            let radix_syntax::ImportKind::Named { name, alias, .. } = &decl.kind else {
                continue;
            };
            let alias = alias.as_ref().map_or(name.name, |ident| ident.name);
            self.kernel_glob_aliases.insert(alias);
            for entry in crate::kernel::kernel_manifest_entries() {
                let module = self.interner.intern(entry.module.name());
                if !self.kernel_glob_imports.contains_key(&(alias, module)) {
                    let def_id = self.next_def_id();
                    self.kernel_glob_imports.insert((alias, module), def_id);
                }
            }
        }
    }

    /// Pre-scan local functions and class methods for their generic parameter
    /// sorts and scoped policy domains so call-site generic argument lowering
    /// can diagnose omitted `via` markers regardless of declaration order.
    fn collect_callable_generic_params(&mut self, program: &Program) {
        for stmt in &program.statements {
            match &stmt.kind {
                StmtKind::Func(decl) => {
                    if let Some(def_id) = self.resolver.lookup(decl.name.name) {
                        let params = self.prescan_callable_generic_params(&decl.type_params);
                        if !params.is_empty() {
                            self.callable_generic_params.insert(def_id, params);
                        }
                    }
                }
                StmtKind::Class(decl) => {
                    if let Some(class_def_id) = self.resolver.lookup(decl.name.name) {
                        for member in &decl.members {
                            let radix_syntax::ClassMemberKind::Method(method) = &member.kind else {
                                continue;
                            };
                            let params = self.prescan_callable_generic_params(&method.type_params);
                            if !params.is_empty() {
                                self.method_generic_params
                                    .insert((class_def_id, method.name.name), params);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    fn prescan_callable_generic_params(
        &self,
        type_params: &[radix_syntax::TypeParam],
    ) -> Vec<CallableGenericParamMeta> {
        type_params
            .iter()
            .map(|param| {
                let policy_domain = if param.kind == GenericParamKind::Policy {
                    param.domain.as_ref().and_then(|written| {
                        let mut ignored_errors = Vec::new();
                        policy_domain::resolve_policy_domain(
                            written,
                            None,
                            self.resolver,
                            &mut ignored_errors,
                        )
                    })
                } else {
                    None
                };
                CallableGenericParamMeta {
                    kind: param.kind,
                    policy_domain,
                }
            })
            .collect()
    }

    /// The type of the entry's synthesized argument local.
    ///
    /// A mounted CLI contract yields its validated surface record; without
    /// one the entry receives the portable `textus[]` argv shape.
    pub(super) fn incipit_args_type(&mut self) -> TypeId {
        if let Some(cli) = self.cli_program {
            return self.cli_surface_record(
                cli.global_options.iter().chain(cli.options.iter()),
                cli.global_operands.iter().chain(cli.operands.iter()),
            );
        }

        let text = self.types.primitive(Primitive::String);
        self.types.array(text)
    }

    /// Build the synthetic argument record type for a mounted CLI command.
    ///
    /// A command function receives already-parsed CLI data as a record. Missing
    /// CLI metadata falls back to `ignotum` so ordinary compilation does not
    /// need a second lowering path.
    pub(super) fn command_args_type(&mut self, function: Symbol) -> TypeId {
        if let Some(cli) = self.cli_program
            && let Some(command) = cli.commands.iter().find(|command| {
                command.module_path.is_none() && command.function_symbol == function
            })
        {
            return self.cli_surface_record(
                cli.global_options.iter().chain(command.options.iter()),
                cli.global_operands.iter().chain(command.operands.iter()),
            );
        }

        self.types.primitive(Primitive::Unknown)
    }

    /// Build the interned record type of one CLI surface's bindings.
    ///
    /// Options without defaults are optional unless they are flags; operands
    /// are required, with rest operands represented as lists. Keys are binding
    /// symbols rather than option spellings. Later duplicate keys replace earlier
    /// entries (operands follow options); validation is the CLI producer's job.
    fn cli_surface_record(
        &mut self,
        options: impl Iterator<Item = &'a CliOption>,
        operands: impl Iterator<Item = &'a CliOperand>,
    ) -> TypeId {
        let mut fields = FxHashMap::default();
        for option in options {
            let ty =
                self.cli_value_type(&option.ty, option.default.is_none() && !option.flag, false);
            fields.insert(option.binding_symbol, ty);
        }
        for operand in operands {
            let ty = self.cli_value_type(&operand.ty, false, operand.rest);
            fields.insert(operand.binding_symbol, ty);
        }
        self.types.intern(Type::Record(fields))
    }

    /// Translate validated CLI value metadata into a HIR-visible semantic type.
    ///
    /// Optionality here means "the parser may omit this value", not nullable
    /// source syntax. Rest operands become arrays unless the CLI type is already
    /// list-shaped. `CliType::Unknown` intentionally uses the text type here;
    /// this metadata describes parsed command-line values, not general inference.
    fn cli_value_type(&mut self, ty: &CliType, optional: bool, rest: bool) -> TypeId {
        let base = match ty {
            CliType::Text | CliType::Unknown => self.types.primitive(Primitive::String),
            CliType::Int => self.types.primitive(Primitive::Int),
            CliType::Float => self.types.primitive(Primitive::Float),
            CliType::Bool => self.types.primitive(Primitive::Bool),
            CliType::Bytes => self.types.octeti_list(),
            CliType::TextList => {
                let text = self.types.primitive(Primitive::String);
                self.types.array(text)
            }
            CliType::IntList => {
                let number = self.types.primitive(Primitive::Int);
                self.types.array(number)
            }
        };
        let value = if rest && !matches!(ty, CliType::TextList | CliType::IntList) {
            self.types.array(base)
        } else {
            base
        };
        if optional {
            self.types.option(value)
        } else {
            value
        }
    }

    /// Translate the collective directive without resolving it as a name.
    pub(super) fn collective_directive(
        &mut self,
        word: &radix_syntax::Ident,
    ) -> radix_hir::HirFilumDirective {
        use radix_hir::HirFilumDirective;
        match self.interner.resolve(word.name) {
            "ordered" => HirFilumDirective::Ordered,
            "group" => {
                self.error_with_args_at(
                    DiagnosticId::LaneGroupReductionMode,
                    Vec::new(),
                    word.span,
                );
                HirFilumDirective::Lane
            }
            _ => HirFilumDirective::Lane,
        }
    }

    /// Record a recoverable lowering diagnostic at the current source span.
    pub(super) fn error(&mut self, id: DiagnosticId) {
        self.error_with_args(id, Vec::new());
    }

    /// Record a recoverable lowering diagnostic with explicit named facts at
    /// the current lowering span.
    fn error_with_args(&mut self, id: DiagnosticId, args: Vec<DiagnosticArg>) {
        self.errors.push(LowerError::from_id(
            id,
            SemanticErrorKind::LoweringError,
            args,
            self.current_span,
        ));
    }

    /// Record a recoverable diagnostic of a specific semantic family.
    pub(super) fn push_error(
        &mut self,
        id: DiagnosticId,
        kind: SemanticErrorKind,
        args: Vec<DiagnosticArg>,
        span: Span,
    ) {
        self.errors.push(LowerError::from_id(id, kind, args, span));
    }

    /// Forward an already-constructed semantic error while retaining its typed `diagnostic_id`.
    pub(super) fn push_semantic_error(&mut self, error: crate::SemanticError) {
        self.errors.push(LowerError {
            kind: error.kind,
            args: error.args,
            span: error.span,
            diagnostic_id: error.diagnostic_id,
        });
    }

    /// Record a recoverable lowering diagnostic with explicit named facts at a known span.
    pub(super) fn error_with_args_at(
        &mut self,
        id: DiagnosticId,
        args: Vec<DiagnosticArg>,
        span: Span,
    ) {
        self.errors.push(LowerError::from_id(
            id,
            SemanticErrorKind::LoweringError,
            args,
            span,
        ));
    }

    /// Convert legacy shared-helper messages to central-registry lowering diagnostics.
    ///
    /// Some semantic helpers still report their contract with message strings.
    /// HIR lowering must not forward that prose across phase boundaries.
    fn error_from_message(&mut self, message: &str) {
        let (id, args) = lowering_issue_from_message(message);
        self.error_with_args(id, args);
    }

    /// Lower a top-level syntax statement when it represents one or more items.
    ///
    /// Empty results can mean a non-item statement, a diagnosed declaration
    /// failure, or an empty test suite. `lower_program` distinguishes suites from
    /// executable statements and does not splice statements into explicit entries.
    fn lower_stmt_items(&mut self, stmt: &Stmt) -> Vec<HirItem> {
        match &stmt.kind {
            StmtKind::Var(decl) => self.lower_varia(stmt, decl).into_iter().collect(),
            StmtKind::SizeDecl(decl) if decl.is_static => {
                self.lower_module_size(stmt, decl).into_iter().collect()
            }
            StmtKind::Func(decl) => self.lower_functio(stmt, decl).into_iter().collect(),
            StmtKind::Class(decl) => self.lower_gens(stmt, decl).into_iter().collect(),
            StmtKind::Enum(decl) => self.lower_ordo(stmt, decl).into_iter().collect(),
            StmtKind::Union(decl) => self.lower_discretio_items(stmt, decl),
            StmtKind::Interface(decl) => self.lower_implendum(stmt, decl).into_iter().collect(),
            StmtKind::TypeAlias(decl) => self.lower_typus(stmt, decl).into_iter().collect(),
            StmtKind::Schema(decl) => self.lower_schema(stmt, decl).into_iter().collect(),
            StmtKind::Space(decl) => self.lower_space(stmt, decl).into_iter().collect(),
            StmtKind::Import(decl) => self.lower_importa(stmt, decl).into_iter().collect(),
            StmtKind::Test(case) => vec![self.lower_proba_item(case, &[], &[], &[])],
            StmtKind::Describe(suite) => {
                let mut items = Vec::new();
                self.lower_probandum_items(suite, &[], &[], &[], &mut items);
                items
            }
            _ => Vec::new(),
        }
    }

    /// Flatten one `probandum` suite and its nested suites into test items.
    ///
    /// Hook declarations are retained once as suite-level presentation facts;
    /// the original setup blocks still lower independently into each case for
    /// semantic analysis. Only `omnia` hooks flow into nested suites.
    fn lower_probandum_items(
        &mut self,
        suite: &DescribeDecl,
        inherited_setup: &[&TestHookBlock],
        inherited_modifiers: &[TestModifier],
        suite_path: &[Symbol],
        out: &mut Vec<HirItem>,
    ) {
        let mut combined_suite_path = suite_path.to_vec();
        combined_suite_path.push(suite.name);

        // Keep one presentation copy of each authored hook at suite scope. Test
        // functions still lower their own hook statements independently below,
        // so local definitions keep function-local identities in semantic HIR.
        let suite_hooks: Vec<_> = suite
            .body
            .setup
            .iter()
            .map(|setup| HirTestHook {
                suite_path: combined_suite_path.clone(),
                kind: match setup.kind {
                    TestHookKind::Setup => HirTestHookKind::Setup,
                    TestHookKind::SetupAsync => HirTestHookKind::SetupAsync,
                    TestHookKind::Teardown => HirTestHookKind::Teardown,
                    TestHookKind::TeardownAsync => HirTestHookKind::TeardownAsync,
                },
                all: setup.all,
                body: self.lower_block(&setup.body),
                span: setup.span,
            })
            .collect();
        self.presentation
            .test_hooks
            .extend(suite_hooks.iter().cloned());

        // Semantic hook expansion remains per-test so locals in different
        // test functions retain independent definition identities.
        let mut case_setup = inherited_setup.to_vec();
        let mut nested_setup = inherited_setup.to_vec();
        for setup in &suite.body.setup {
            case_setup.push(setup);
            if setup.all {
                nested_setup.push(setup);
            }
        }

        let mut combined_modifiers = inherited_modifiers.to_vec();
        combined_modifiers.extend(suite.modifiers.iter().cloned());

        for case in &suite.body.tests {
            out.push(self.lower_proba_item(
                case,
                &case_setup,
                &combined_modifiers,
                &combined_suite_path,
            ));
        }

        for nested in &suite.body.nested {
            self.lower_probandum_items(
                nested,
                &nested_setup,
                &combined_modifiers,
                &combined_suite_path,
                out,
            );
        }
    }

    /// Lower one test case into a zero-argument HIR function.
    ///
    /// Hook statements are spliced around the case body so typecheck and codegen
    /// see an ordinary function. The metadata boundary lets source emission keep
    /// only the authored case body in `proba` and render suite hooks once at
    /// their declarations. Teardown is ordinary trailing code, not a finally
    /// construct; cleanup is not arranged on early returns or alternate exits.
    fn lower_proba_item(
        &mut self,
        case: &TestCase,
        inherited_setup: &[&TestHookBlock],
        inherited_modifiers: &[TestModifier],
        suite_path: &[Symbol],
    ) -> HirItem {
        let def_id = self.next_def_id();
        self.push_scope();

        // Test cases become ordinary zero-argument HIR functions with metadata.
        // Setup and teardown blocks are spliced into the function body here so
        // typecheck and codegen can use the normal function path.
        let mut stmts = Vec::new();
        let mut hook_bodies = Vec::new();
        for setup in inherited_setup {
            if matches!(setup.kind, TestHookKind::Setup | TestHookKind::SetupAsync) {
                let start = u32::try_from(stmts.len()).unwrap_or(u32::MAX);
                stmts.extend(self.lower_block(&setup.body).statements);
                let end = u32::try_from(stmts.len()).unwrap_or(u32::MAX);
                hook_bodies.push((
                    HirTestBodyBoundary { start, end },
                    matches!(setup.kind, TestHookKind::SetupAsync),
                ));
            }
        }
        let case_body_start =
            u32::try_from(stmts.len()).expect("test hook expansion exceeds u32 statement indices");
        let case_block = self.lower_block(&case.body);
        let case_end = case_block.end;
        stmts.extend(case_block.statements);
        let case_body_end =
            u32::try_from(stmts.len()).expect("test body exceeds u32 statement indices");
        for setup in inherited_setup {
            if matches!(
                setup.kind,
                TestHookKind::Teardown | TestHookKind::TeardownAsync
            ) {
                let start = u32::try_from(stmts.len()).unwrap_or(u32::MAX);
                stmts.extend(self.lower_block(&setup.body).statements);
                let end = u32::try_from(stmts.len()).unwrap_or(u32::MAX);
                hook_bodies.push((
                    HirTestBodyBoundary { start, end },
                    matches!(setup.kind, TestHookKind::TeardownAsync),
                ));
            }
        }

        self.pop_scope();

        let mut modifiers = inherited_modifiers.to_vec();
        modifiers.extend(case.modifiers.iter().cloned());

        let mut body = HirBlock::simple(stmts, None, case.span);
        body.end = case_end;

        let is_async = case.is_async || hook_bodies.iter().any(|(_, async_)| *async_);
        HirItem {
            annotations: Vec::new(),
            id: self.next_hir_id(),
            def_id,
            kind: radix_hir::HirItemKind::Function(Box::new(radix_hir::HirFunction {
                name: case.name,
                type_params: Vec::new(),
                params: Vec::new(),
                cli_args: None,
                ret_ty: Some(self.types.primitive(crate::Primitive::Void)),
                err_ty: None,
                body: Some(body),
                posture: if is_async {
                    radix_syntax::CallablePosture::AsyncFinite
                } else {
                    radix_syntax::CallablePosture::SyncFinite
                },
                is_async,
                is_generator: false,
                is_kernel: false,
                test: Some(HirTestMetadata {
                    is_async: case.is_async,
                    hook_bodies,
                    name: case.name,
                    suite_path: suite_path.to_vec(),
                    modifiers: Self::lower_test_modifiers(&modifiers),
                    case_body: Some(HirTestBodyBoundary {
                        start: case_body_start,
                        end: case_body_end,
                    }),
                    span: case.span,
                }),
                field_walk_template: false,
                field_walk_instance: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                is_arena: false,
            })),
            span: case.span,
        }
    }

    /// Map every test modifier onto its HIR twin, one for one.
    fn lower_test_modifiers(modifiers: &[TestModifier]) -> Vec<HirTestModifier> {
        modifiers.iter().map(Self::lower_test_modifier).collect()
    }

    /// Preserve test-selection metadata without interpreting harness policy.
    fn lower_test_modifier(modifier: &TestModifier) -> HirTestModifier {
        match modifier {
            TestModifier::ExpectedFailure => HirTestModifier::ExpectedFailure,
            TestModifier::Skip(reason) => HirTestModifier::Skip(*reason),
            TestModifier::Future(reason) => HirTestModifier::Future(*reason),
            TestModifier::Only => HirTestModifier::Only,
            TestModifier::Tag(tag) => HirTestModifier::Tag(*tag),
            TestModifier::Timeout(n) => HirTestModifier::Timeout(*n),
            TestModifier::Measure => HirTestModifier::Measure,
            TestModifier::Repeat(n) => HirTestModifier::Repeat(*n),
            TestModifier::Flaky(n) => HirTestModifier::Flaky(*n),
            TestModifier::OnlyIn(env) => HirTestModifier::OnlyIn(*env),
        }
    }

    /// Lower either a brace block or single-statement `ergo` body to a block.
    ///
    /// Control-flow consumers see one HIR block shape regardless of braces or
    /// a single-statement body. Only authored brace blocks get a structural end
    /// from `lower_block`; the synthetic single-statement block has `end: None`.
    /// This branch does not push a scope itself, so its caller supplies any
    /// isolation required around the single statement.
    fn lower_ergo_body(&mut self, body: &radix_syntax::IfBody) -> HirBlock {
        match body {
            radix_syntax::IfBody::Block(block) => self.lower_block(block),
            radix_syntax::IfBody::Then(stmt) => {
                let stmts = stmt::lower_stmt_expanded(self, stmt);
                self.attach_stmt_trivia(stmt, &stmts);
                HirBlock::simple(stmts, None, self.current_span)
            }
        }
    }

    /// Lower a lexical block with its own local scope.
    ///
    /// This is the authored-executable-block entry: each call returns one end
    /// in `HirBlock::end`, and statements attach leading trivia to the first node
    /// of any expansion. `expr: None` means no tail has been extracted here, not
    /// that the final statement cannot be value-producing; expression lowering
    /// can subsequently move a trailing expression into the tail slot.
    fn lower_block(&mut self, block: &radix_syntax::BlockStmt) -> HirBlock {
        self.current_span = block.span;
        let mut stmts = Vec::new();
        self.push_scope();

        let last = block.statements.len().saturating_sub(1);
        for (index, stmt) in block.statements.iter().enumerate() {
            if index < last {
                self.warn_discarded_pure_expression(stmt);
            }
            let lowered = stmt::lower_stmt_expanded(self, stmt);
            self.attach_stmt_trivia(stmt, &lowered);
            stmts.extend(lowered);
        }
        self.pop_scope();

        let end = Some(self.block_end_for(block));
        HirBlock {
            discipline: Default::default(),
            statements: stmts,
            expr: None,
            span: block.span,
            breakable: None,
            end,
        }
    }

    /// Warn when a non-final block statement is a literal or a plain member
    /// path (`console.out`): evaluating it has no effect and its value is
    /// dropped. Block statements need no separator, so `console.out "hi"`
    /// parses as two such statements and would otherwise check clean and do
    /// nothing. The final statement is skipped because expression
    /// lowering may still take it as the block's tail value; bare names are
    /// skipped as well.
    fn warn_discarded_pure_expression(&mut self, stmt: &radix_syntax::Stmt) {
        let radix_syntax::StmtKind::Expr(expr_stmt) = &stmt.kind else {
            return;
        };
        if !is_pure_discarded_expr(&expr_stmt.expr) {
            return;
        }
        self.push_error(
            DiagnosticId::DiscardedPureExpression,
            SemanticErrorKind::Warning(crate::WarningKind::DiscardedPureExpression),
            Vec::new(),
            expr_stmt.expr.span,
        );
    }

    /// Forwarder for sibling modules: expression lowering lives in `expr`.
    fn lower_expr(&mut self, expr: &radix_syntax::Expr) -> HirExpression {
        expr::lower_expr(self, expr)
    }
}

/// A literal, or a member path rooted at a name (`a.b`, `a.b.c`), whose
/// evaluation as a statement has no effect. Calls, operators, assignments and
/// every other form may act, so they never qualify.
fn is_pure_discarded_expr(expr: &radix_syntax::Expr) -> bool {
    match &expr.kind {
        radix_syntax::ExprKind::Literal(_) => true,
        radix_syntax::ExprKind::Member(member) => is_member_path(&member.object),
        _ => false,
    }
}

fn is_member_path(expr: &radix_syntax::Expr) -> bool {
    match &expr.kind {
        radix_syntax::ExprKind::Ident(_) => true,
        radix_syntax::ExprKind::Member(member) => is_member_path(&member.object),
        _ => false,
    }
}

/// Coherent front-end state and optional metadata for lowering one source module.
///
/// Collection/resolution must have prepared `resolver` and `types` for `program`;
/// every symbol must belong to `interner`. Imported and optional metadata must
/// use those same identities. `lower` does not verify arena provenance or rerun
/// prerequisite passes. It may extend all three mutable inputs, including on
/// diagnostic recovery; no rollback is promised.
pub struct LowerRequest<'a> {
    /// Parsed syntax whose definition identities were prepared by collection and
    /// resolution. Remaining use-site misses can still produce lowering errors.
    pub program: &'a Program,
    /// Resolver state from the collect/resolve passes; the authority for
    /// item-level names and variant facts.
    pub resolver: &'a mut Resolver,
    /// Type arena matching the resolver's handles; lowering interns additional
    /// types here, so the returned HIR must retain this arena.
    pub types: &'a mut TypeTable,
    /// Front-end symbol arena for the program and metadata. Lowering can intern
    /// synthetic names; symbol-bearing HIR and presentation retain its handles.
    pub interner: &'a mut Interner,
    /// Validated CLI metadata for record-shaped entry/command arguments.
    /// `None` keeps entry arguments as a text array and command arguments unknown.
    pub cli_program: Option<&'a CliProgram>,
    /// Active reader pack used for type-position spelling bindings and builtin
    /// injection. `None` supplies no reader-pack-specific bindings here.
    pub locale_pack: Option<&'a LocalePack>,
    /// Normalized annotation-contract applications for this program.
    /// `None` means no such metadata was supplied, not an unresolved application.
    pub annotation_contracts: Option<&'a AnnotationContractMetadata>,
}

/// Lower one prepared program into pre-typecheck HIR and its presentation sidecar.
///
/// `request` must satisfy the shared-arena and prerequisite contracts of
/// `LowerRequest`. The mutable resolver, type arena, and interner remain the
/// companions of the returned handles. A fresh context constructs the module,
/// drains diagnostics, and prunes local variant spellings that cannot be kept
/// faithfully by a per-definition presentation record. No source is executed.
///
/// # Errors
///
/// The second tuple element contains accumulated `LowerError`s in emission order;
/// an empty list means no lowering diagnostics, not full semantic success.
/// Structural or unsupported forms retain recovery HIR rather than returning a
/// `Result::Err`. Callers must gate further analysis on diagnostics; the semantic
/// coordinator converts the full list and stops before typecheck on any error.
#[must_use]
pub fn lower(request: LowerRequest<'_>) -> (LoweredProgram, Vec<LowerError>) {
    lower_with_route_aliases(request, &std::collections::BTreeMap::new())
}

/// Lower a parsed program with the active `[routes]` alias table so route annotations and
/// route expressions carry canonical `@owner/pkg:...` symbols in HIR while recording authored
/// aliases in presentation metadata for formatting.
pub fn lower_with_route_aliases(
    request: LowerRequest<'_>,
    route_aliases: &std::collections::BTreeMap<String, String>,
) -> (LoweredProgram, Vec<LowerError>) {
    let LowerRequest {
        program,
        resolver,
        types,
        interner,
        cli_program,
        locale_pack,
        annotation_contracts,
    } = request;
    let mut lowerer = Lowerer::new_with_contracts(
        resolver,
        types,
        interner,
        cli_program,
        locale_pack,
        annotation_contracts,
    );
    lowerer.route_aliases = route_aliases.clone();
    let hir = lowerer.lower_program(program);
    let errors = lowerer.take_errors();
    let mut presentation = lowerer.presentation;
    let comma_head_coords = lowerer.comma_head_coords;
    let member_name_spans = lowerer.member_name_spans;
    prune_mixed_local_variant_paths(
        &hir,
        &mut presentation,
        &lowerer.local_variant_path_indices,
        lowerer.types,
    );
    (
        LoweredProgram {
            hir,
            presentation,
            comma_head_coords,
            member_name_spans,
        },
        errors,
    )
}

/// Keep a local parent-qualified variant spelling only when every HIR
/// reference to that variant was authored qualified.
///
/// The spelling sidecar is keyed by variant `DefId`, not by site, so the
/// re-emitter writes one spelling for all of a variant's references. When a
/// source mixes `Color.rubrum` and bare `rubrum`, dropping the qualified
/// records re-emits every site bare — the same variant, so the same program
/// — instead of qualifying sites that were written bare. `local_indices` must
/// name records inserted by `record_variant_path` in this presentation, before
/// any removal or reordering. Module-qualified records are not pruned here.
fn prune_mixed_local_variant_paths(
    hir: &radix_hir::HirModule,
    presentation: &mut HirPresentation,
    local_indices: &[usize],
    types: &radix_types::TypeTable,
) {
    use radix_hir::visit::{HirVisitor, walk_expr, walk_pattern};
    use radix_hir::{HirExpressionKind, HirPattern};

    /// Counts HIR references to the tracked variant set: path expressions,
    /// variant patterns, and type-test candidates.
    struct VariantReferenceCounter<'a> {
        tracked: &'a FxHashSet<radix_hir::DefId>,
        types: &'a radix_types::TypeTable,
        counts: FxHashMap<radix_hir::DefId, usize>,
    }

    impl VariantReferenceCounter<'_> {
        /// Restrict counts to variants with local qualified-spelling records.
        fn count(&mut self, def_id: radix_hir::DefId) {
            if self.tracked.contains(&def_id) {
                *self.counts.entry(def_id).or_default() += 1;
            }
        }
    }

    impl HirVisitor for VariantReferenceCounter<'_> {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            match &expr.kind {
                HirExpressionKind::Path(def_id) => self.count(*def_id),
                HirExpressionKind::TypeCheck { ty, .. }
                    if let radix_types::Type::Struct(def_id) = self.types.get(*ty) =>
                {
                    self.count(*def_id);
                }
                _ => {}
            }
            walk_expr(self, expr);
        }

        fn visit_pattern(&mut self, pattern: &HirPattern) {
            match pattern {
                HirPattern::Variant(def_id, _)
                | HirPattern::TypeTest {
                    candidate: Some(def_id),
                    ..
                } => self.count(*def_id),
                _ => {}
            }
            walk_pattern(self, pattern);
        }
    }

    if local_indices.is_empty() {
        return;
    }
    // A per-definition spelling is safe only when its qualified-record count
    // matches every HIR use. Counting also covers type-test candidates because
    // those can become variant references after scrutinee-dependent typing.
    let mut qualified: FxHashMap<radix_hir::DefId, usize> = FxHashMap::default();
    for &index in local_indices {
        *qualified
            .entry(presentation.decls.variant_paths[index].def_id)
            .or_default() += 1;
    }
    let tracked: FxHashSet<radix_hir::DefId> = qualified.keys().copied().collect();
    let mut counter = VariantReferenceCounter {
        tracked: &tracked,
        types,
        counts: FxHashMap::default(),
    };
    counter.visit_program(hir);
    let local: FxHashSet<usize> = local_indices.iter().copied().collect();
    let mut index = 0;
    presentation.decls.variant_paths.retain(|path| {
        let keep = !local.contains(&index)
            || counter.counts.get(&path.def_id).copied().unwrap_or(0) == qualified[&path.def_id];
        index += 1;
        keep
    });
}

/// Convert residual shared-helper messages to stable lowering issue facts.
///
/// Width-family helpers report typed `WidthLowerIssue` values, so this
/// handles only collection arity, figura/vector/matrix/atomic, instans
/// precision, and forma messages that still cross the boundary as strings.
/// Unknown messages intentionally collapse to `unknown_lowering_error`; their
/// original prose is not retained. In particular, the literal mapper's
/// `"malformed integer literal"` message has no dedicated arm here.
fn lowering_issue_from_message(message: &str) -> (DiagnosticId, Vec<DiagnosticArg>) {
    if let Some(reason) = crate::shape::figura_arithmetic_reason(message) {
        return (
            DiagnosticId::ShapeArithmeticInvalid,
            vec![DiagnosticArg::new("reason", reason)],
        );
    }
    let id = match message {
        "instans accepts only ms, us, or ns as a precision marker" => {
            DiagnosticId::SemanticInvalidPrecisionMarker008
        }
        "instans accepts at most one precision marker" => DiagnosticId::InstansPrecisionParams,
        crate::FIGURA_UNKNOWN_INDEX_MSG => DiagnosticId::SemanticShapeUnknownIndex008,
        crate::FIGURA_TYPE_PARAM_IN_INDEX_MSG => DiagnosticId::ShapeTypeParamInIndex,
        crate::FIGURA_NOT_INDEX_PARAM_MSG => DiagnosticId::SemanticShapeNotIndexParam,
        crate::numeric_width::WidthLowerIssue::RANGED_LIST_BOUND_NOT_CONSTANT => {
            DiagnosticId::RangedListBoundNotConstant
        }
        crate::numeric_width::WidthLowerIssue::RANGED_LIST_EMPTY => {
            DiagnosticId::RangedListRangeEmpty
        }
        crate::numeric_width::WidthLowerIssue::RANGED_LIST_BOUND_NEGATIVE => {
            DiagnosticId::RangedListBoundNegative
        }
        crate::shape::FIGURA_LIFT_SHAPE_MSG => DiagnosticId::SizeShapeOutsideCallArgs,
        crate::VECTOR_WIDTH_SINGLE_DIM_MSG => DiagnosticId::VectorWidthSingleDim,
        crate::MATRIX_SHAPE_TWO_DIM_MSG => DiagnosticId::SemanticMatrixShapeTwoDim,
        crate::ATOMIC_ELEMENT_MSG => DiagnosticId::SemanticAtomicElement,
        "forma template literals must lower through forma capture" => {
            DiagnosticId::ShapeLiteralLoweringPath
        }
        _ => DiagnosticId::UnknownLoweringError,
    };
    (id, Vec::new())
}

/// The comment block directly above an anchor: trailing `#` lines of
/// `trivia` with no blank line between them and the anchor, in source order.
///
/// Each comment line ends with its own newline token, so two newlines in a
/// row (read backwards) are a blank line and end the block.
fn attached_doc_lines(trivia: &[Trivia]) -> Vec<Symbol> {
    let mut lines = Vec::new();
    let mut line_ended = false;
    for item in trivia.iter().rev() {
        match item {
            Trivia::Newline(_) if line_ended => break,
            Trivia::Newline(_) => line_ended = true,
            Trivia::CommentLine(comment) => {
                lines.push(comment.text);
                line_ended = false;
            }
        }
    }
    lines.reverse();
    lines
}

#[cfg(test)]
#[path = "ascribed_literal_test.rs"]
mod ascribed_literal_test;
#[cfg(test)]
#[path = "authored_form_test.rs"]
mod authored_form_test;
#[cfg(test)]
#[path = "construct_test.rs"]
mod construct_test;
#[cfg(test)]
#[path = "destructure_test.rs"]
mod destructure_test;
#[cfg(test)]
#[path = "empty_suite_test.rs"]
mod empty_suite_test;
#[cfg(test)]
#[path = "generic_alias_test.rs"]
mod generic_alias_test;
#[cfg(test)]
#[path = "generic_float_param_test.rs"]
mod generic_float_param_test;
#[cfg(test)]
#[path = "policy_word_list_test.rs"]
mod policy_word_list_test;
#[cfg(test)]
#[path = "ranged_size_bound_test.rs"]
mod ranged_size_bound_test;
#[cfg(test)]
#[path = "regex_literal_test.rs"]
mod regex_literal_test;
#[cfg(test)]
#[path = "size_decl_test.rs"]
mod size_decl_test;
#[cfg(test)]
#[path = "template_holes_test.rs"]
mod template_holes_test;
#[cfg(test)]
#[path = "type_algebra_test.rs"]
mod type_algebra_test;

#[cfg(test)]
#[path = "signed_pattern_test.rs"]
mod signed_pattern_test;

#[cfg(test)]
#[path = "pattern_import_test.rs"]
mod pattern_import_test;

#[cfg(test)]
#[path = "discarded_pure_expression_test.rs"]
mod discarded_pure_expression_test;
#[cfg(test)]
#[path = "import_clause_retired_test.rs"]
mod import_clause_retired_test;
#[cfg(test)]
#[path = "io_form_console_stand_in_test.rs"]
mod io_form_console_stand_in_test;
#[cfg(test)]
#[path = "io_form_deprecated_test.rs"]
mod io_form_deprecated_test;

#[cfg(test)]
#[path = "dotted_receiver_test.rs"]
mod dotted_receiver_test;
#[cfg(test)]
#[path = "for_conversion_test.rs"]
mod for_conversion_test;
#[cfg(test)]
#[path = "implied_range_test.rs"]
mod implied_range_test;
#[cfg(test)]
#[path = "radical_glyph_test.rs"]
mod radical_glyph_test;

#[cfg(test)]
mod policy_slot_choices_test;

#[cfg(test)]
#[path = "sort_key_tuple_test.rs"]
mod sort_key_tuple_test;

#[cfg(test)]
mod hoisted_callable_param_test;
