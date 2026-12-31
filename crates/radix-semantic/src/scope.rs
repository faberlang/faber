//! Lexical name binding and semantic definition metadata for one module analysis.
//!
//! [`crate::passes::collect`] reserves declarations; [`crate::passes::resolve`] uses these
//! frames while walking syntax. [`crate::lower`] then builds HIR with its own local environments,
//! retaining this resolver for module definitions and side tables. An AST-local definition here
//! is not necessarily the corresponding HIR-local identity. This module owns binding indexes,
//! variant membership, conversion rows, and consumer-local import metadata, not syntax traversal,
//! expression typing, or the decision to admit analysis results to a backend.
//!
//! Callers supply names from one interner, types from its companion type table, and explicit
//! namespace visibility/package metadata. Keep those tables together: [`ScopeId`] indexes this
//! resolver's arena, [`DefId`] identifies an analysis-local definition, and [`TypeId`] is not a
//! portable type number. Import installation creates all nominal shells before remapping payloads
//! across namespaces. Portable type remapping belongs to [`crate::file_interface`], spelling
//! projection to [`crate::locale`], and visibility policy to [`crate::passes::import_seam`].
//!
//! Resolver-created frames form an append-only tree rooted at index zero. Enter/exit calls must
//! balance: exit restores the nearest-name index, retaining frames and metadata for later queries.
//! Type lookup walks frames independently of that index; variant lookup has a separate namespace.
//! Function boundaries stop loop/breakable searches, not lexical name lookup. Binding and symbol
//! metadata can be registered separately, so callers must keep IDs and cached kinds coherent.
//! Neither successful lookup nor stored metadata certifies that typechecking has completed.
//!
//! Mutations affect only in-memory state and the supplied interner/type table. Duplicate bindings
//! and conversion conflicts return data for caller-owned diagnostics. Interface installation
//! retains usable siblings when a member cannot be remapped; skipped records are not a complete
//! inventory of omissions. Allocation limits and partial-import behavior are documented below.
//! There is no filesystem access, process launch, diagnostic emission, or transactional rollback.
//!
//! With `hir-fhir`, snapshots preserve an emission-facing subset, not a resumable resolution walk.
//! Imported device and eligibility contracts survive, including opaque body bytes and their
//! compilation mode; lexical frames, canonical nominal indexes, and enum payload tables do not.
//! Restored resolvers require the artifact's matching arenas and cannot safely allocate new source
//! identities or resolve new imports. [`crate::analyze_with_cli`] owns phase sequencing; callers
//! must check [`crate::SemanticResult::success`] before treating returned HIR and companion facts
//! as successfully analyzed input.

mod artifact_sizes;
mod interface;
#[cfg(feature = "hir-fhir")]
mod interface_wire;
mod state;
#[cfg(feature = "hir-fhir")]
use interface_wire::{
    interface_const_value_from_wire, interface_const_value_to_wire, interface_device_from_wire,
    interface_device_to_wire, interface_eligibility_from_wire, interface_eligibility_to_wire,
    interface_nominal_kind_from_wire, interface_nominal_kind_to_wire,
    interface_unavailable_from_wire, interface_unavailable_to_wire, nominal_kind_wire_sort_key,
};
#[cfg(feature = "hir-fhir")]
use state::LegacyNominalEntry;
use state::{
    AnalysisSideTables, BuiltinRegistry, DeclarationMetadata, DefIdAllocator,
    ImportedInterfaceTables, ImportedNominalIndex, LexicalScopes, LocaleWordTables,
    NamespacePolicy, SelectiveImportIndex, VariantRegistry,
};

use super::types::{FuncSig, Type, TypeId, TypeTable};
use crate::file_interface::{
    FileExportKind, FileInterface, FileInterfaceError, InterfaceBodyChannel,
    InterfaceBuiltinNominal, InterfaceConstValue, InterfaceDeviceContract,
    InterfaceEligibilityContract, InterfaceGenericParam, InterfaceLibraryIdentity,
    InterfaceMemberKind, InterfaceMethodExport, InterfaceNominalExport, InterfaceNominalKind,
    InterfaceStructExport, InterfaceUnavailable,
};
use crate::locale::LocalePack;
use crate::passes::visibility_annotation::VisibilityTier;
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{DefId, HirExpression, TensorEdgePolicyRequirement};
use radix_lexer::{Interner, Span, Symbol as LexSymbol};
use std::cell::RefCell;
use std::collections::BTreeMap;

/// Diagnostic context for an export or nested member omitted during interface installation.
///
/// The installer returns these records instead of emitting diagnostics itself. An empty identity
/// component means the portable interface did not supply it, not that it names the current module.
/// `export`/`canonical_name` and `reason`/`remap_reason` are duplicate diagnostic argument pairs.
/// Records cover top-level admission/remapping and struct-field/method omissions. Enum payload
/// failures instead set `ImportedEnumVariant::payload_unresolved`; routes, shared fields, and
/// implemented contracts can be omitted without a record. See
/// [`Resolver::set_file_interfaces_from_snapshots_with_locale`] for the installation boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FileInterfaceSkippedExport {
    /// Import binding name retained for the existing WARN014 surface.
    pub namespace: String,
    /// Canonical member name retained for the existing WARN014 surface.
    pub export: String,
    /// Omission reason retained for the existing WARN014 diagnostic argument.
    pub reason: String,
    /// Provider identifier, or an empty string when no library identity was supplied.
    pub provider: String,
    /// Provider package name, or an empty string when absent.
    pub package: String,
    /// Provider module path joined with `::`, or an empty string when absent.
    pub module: String,
    /// Enclosing nominal name for a field or method; empty for a top-level export.
    pub owner: String,
    /// Member category as a lowercase diagnostic label, such as `function` or `field`.
    pub kind: String,
    /// Unprojected member name; top-level re-exports may retain a dotted export path.
    pub canonical_name: String,
    /// Authorized consumer spellings; empty when a strict locale pack lists none.
    pub projected_surfaces: Vec<String>,
    /// Omission reason: a fixed policy label or the debug spelling of a remapping error.
    pub remap_reason: String,
}

impl FileInterfaceSkippedExport {
    /// Normalize optional provenance without inventing a missing identity.
    fn new(
        namespace: &str,
        identity: Option<&InterfaceLibraryIdentity>,
        owner: Option<&str>,
        kind: InterfaceMemberKind,
        canonical_name: &str,
        projected_surfaces: Vec<String>,
        reason: impl Into<String>,
    ) -> Self {
        let remap_reason = reason.into();
        let (provider, package, module) = identity.map_or_else(
            || (String::new(), String::new(), String::new()),
            |identity| {
                (
                    identity.provider.clone(),
                    identity.package.clone().unwrap_or_default(),
                    identity.module_path.join("::"),
                )
            },
        );
        Self {
            namespace: namespace.to_owned(),
            export: canonical_name.to_owned(),
            reason: remap_reason.clone(),
            provider,
            package,
            module,
            owner: owner.unwrap_or_default().to_owned(),
            kind: interface_member_kind_name(kind).to_owned(),
            canonical_name: canonical_name.to_owned(),
            projected_surfaces,
            remap_reason,
        }
    }

    /// Retain remapper failure detail for the caller-owned diagnostic.
    fn from_error(
        namespace: &str,
        identity: Option<&InterfaceLibraryIdentity>,
        owner: Option<&str>,
        kind: InterfaceMemberKind,
        canonical_name: &str,
        projected_surfaces: Vec<String>,
        err: &FileInterfaceError,
    ) -> Self {
        Self::new(
            namespace,
            identity,
            owner,
            kind,
            canonical_name,
            projected_surfaces,
            format!("{err:?}"),
        )
    }
}

/// Stable category labels shared by policy omissions and remapping failures.
fn interface_member_kind_name(kind: InterfaceMemberKind) -> &'static str {
    match kind {
        InterfaceMemberKind::Function => "function",
        InterfaceMemberKind::Type => "type",
        InterfaceMemberKind::Const => "const",
        InterfaceMemberKind::Method => "method",
        InterfaceMemberKind::Field => "field",
        InterfaceMemberKind::Variant => "variant",
    }
}

/// Intern imported constant payloads in their raw form so MIR can represent interface text
/// values using the same consumer interner as source literals.
fn intern_interface_const_texts(value: &InterfaceConstValue, interner: &mut Interner) {
    match value {
        InterfaceConstValue::Text(text) => {
            interner.intern_raw(text);
        }
        InterfaceConstValue::List(items) => {
            for item in items {
                intern_interface_const_texts(item, interner);
            }
        }
        InterfaceConstValue::Int(_)
        | InterfaceConstValue::Float(_)
        | InterfaceConstValue::Bool(_) => {}
    }
}

/// Index into one resolver's append-only scope arena, not a persistent source identity.
///
/// The public tuple field `0` is the zero-based index; zero denotes the global frame. Constructing
/// a value does not validate it. Only indices allocated by that resolver may be used with its
/// scope-dependent state; indices from independent analyses are not interchangeable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScopeId(pub u32);

/// Semantic role for a lexical scope.
///
/// The role records declaration/control context, not an enforced nesting grammar. The resolver
/// accepts any role on entry; the syntax walker chooses the appropriate role and uses context
/// queries to validate control flow. Ordinary name lookup does not stop at a function boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScopeKind {
    /// Root scope for declarations visible at compilation-unit level.
    Global,

    /// Declaration container used for nominal members and module-like resolution contexts.
    Module,

    /// Function or closure body boundary; loop and breakable checks do not search past it.
    Function,

    /// Ordinary lexical block for local bindings.
    Block,

    /// Loop body where `break` and `continue` are valid.
    Loop,

    /// Block that permits `rumpe` but does not itself permit `perge` (plain `fac`).
    Breakable,

    /// Pattern-match context or isolated alternative-pattern frame; arms may use child blocks.
    Match,

    /// Carried-state reduction body; `redde`/`rumpe`/`perge` legality is resolved in HIR lowering.
    CarriedReduce,
}

/// One name binding inside a lexical frame.
///
/// `kind` is stored at binding time so type lookup can classify a candidate without probing
/// the heavier symbol-metadata map. Saved reader-pack aliases use a separate per-frame map.
/// Binding alone does not create a symbol record: until the caller supplies one, name lookup can
/// return this identity while `Resolver::get_symbol` returns `None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScopeEntry {
    /// Definition whose metadata is held separately in the resolver's symbol table.
    pub def_id: DefId,
    /// Cached declaration category; must agree with the associated symbol's kind.
    pub kind: SymbolKind,
}

/// One lexical lookup frame.
///
/// `symbols` maps source-level interned names to definition identities. The
/// heavier symbol metadata lives in [`Resolver`] so callers can retain a
/// `DefId` after leaving the scope where it was declared. Exited frames retain their local maps,
/// but their undo logs are consumed; they are historical records, not reusable stack frames.
#[derive(Clone, Debug)]
pub struct Scope {
    /// This frame's index in its owning resolver; standalone construction does not reserve it.
    pub id: ScopeId,
    /// Enclosing frame, or `None` for the root. Resolver-created parents have smaller indices.
    pub parent: Option<ScopeId>,
    /// Control-flow context marker; it does not change ordinary lexical lookup rules.
    pub kind: ScopeKind,
    /// Current bindings in this frame only, keyed by names from the analysis interner.
    pub symbols: FxHashMap<LexSymbol, ScopeEntry>,
    /// Reader-pack type spellings displaced from `symbols` by a value binding of
    /// the same name in this frame. They stay reachable from type syntax.
    pub shadowed_types: FxHashMap<LexSymbol, ScopeEntry>,
    /// Undo log for the resolver's nearest-name index, in binding order.
    ///
    /// Each `None` means the name was previously absent. Exiting replays this list backwards
    /// and empties it, so repeated bindings in one frame restore the original outer state.
    pub shadow_deltas: Vec<(LexSymbol, Option<DefId>)>,
    /// Undo log for active enclosing `apud` coordinate spellings introduced in this frame.
    pub apud_deltas: Vec<(LexSymbol, Option<ScopeId>)>,
}

impl Scope {
    /// Construct an empty, detached frame with caller-supplied identity and parent.
    ///
    /// Does not insert it into a resolver or check index validity, parent ordering, or root kind.
    /// All maps and the undo log start empty; use the resolver's scope APIs for an active walk.
    #[must_use]
    pub fn new(id: ScopeId, parent: Option<ScopeId>, kind: ScopeKind) -> Self {
        Self {
            id,
            parent,
            kind,
            symbols: FxHashMap::default(),
            shadowed_types: FxHashMap::default(),
            shadow_deltas: Vec::new(),
            apud_deltas: Vec::new(),
        }
    }
}

/// Metadata attached to one definition identity.
///
/// Symbols are the resolver's long-lived contract with HIR lowering and later
/// semantic passes: once a source name has been resolved to a `DefId`, this
/// record carries the declaration kind, optional type, mutability, and source
/// span needed for diagnostics.
#[derive(Clone, Debug)]
pub struct Symbol {
    /// Identity allocated for this declaration in the current analysis.
    pub def_id: DefId,
    /// Declaration spelling in the accompanying interner, not necessarily an import alias.
    pub name: LexSymbol,
    /// Semantic category used by lookup and downstream checks.
    pub kind: SymbolKind,
    /// Type in the accompanying table, or `None` when no type has been attached.
    /// Absence alone does not distinguish pending inference from unavailable type information.
    pub ty: Option<TypeId>,
    /// Whether this binding permits mutation; not a substitute for access/borrow checking.
    pub mutable: bool,
    /// Declaration's source byte range; injected and imported symbols may use a default span.
    pub span: Span,
}

/// Qualified source spellings for imported nominal exports, keyed by type id
/// (type positions) and by definition id (struct-literal expressions).
///
/// Missing keys have no spelling supplied by this resolver. Several aliases can denote one
/// identity; this carrier does not promise which alias wins when maps are built from exports.
#[derive(Debug, Clone, Default)]
pub struct ImportedSpellings {
    /// `TypeId` → `base.Vector3` for nominal type references.
    pub by_type: FxHashMap<TypeId, String>,
    /// `DefId` → qualified nominal construction or two-part variant expression spelling.
    pub by_def: FxHashMap<DefId, String>,
    /// `DefId` → `base.Kind.VARIANT` for `casu` pattern arms. Pattern
    /// position accepts (and ambiguity requires) the union-qualified
    /// three-part spelling; expression/call position does not, so it cannot
    /// ride `by_def`.
    pub by_def_pattern: FxHashMap<DefId, String>,
}

/// Identity-aware provenance for one top-level exported library member.
///
/// Consumed by the Faber source emitter to project canonical HIR/resolver
/// identities onto a target locale pack's `[[library_members]]` surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedLibraryMemberRef {
    /// Stable provider/package/module identity owning this export.
    pub identity: InterfaceLibraryIdentity,
    /// Public member category (`Function`, `Type`, `Const`).
    pub kind: InterfaceMemberKind,
    /// Canonical export name within `identity`.
    pub canonical: String,
}

/// Identity-aware provenance for imported library modules, top-level exports,
/// and imported nominal types in one analyzed module.
#[derive(Debug, Clone, Default)]
pub struct ImportedLibraryMembers {
    /// Lexical module bindings (`SymbolKind::Module`) mapped to their namespace
    /// symbol, distinguishing imported namespaces from same-named locals.
    pub module_bindings: FxHashMap<DefId, LexSymbol>,
    /// `(namespace_or_import_path, canonical_or_surface_member)` → top-level
    /// library export provenance.
    pub namespace_members: FxHashMap<(LexSymbol, LexSymbol), ImportedLibraryMemberRef>,
    /// Imported nominal `DefId` (struct, enum, interface) → `(identity, canonical_name)`.
    pub nominal_owners: FxHashMap<DefId, (InterfaceLibraryIdentity, String)>,
}

/// Imported `field_walk_template` HIR remapped into the consumer's symbol and type arenas.
#[derive(Debug, Clone)]
pub struct ImportedFieldWalkTemplate {
    /// Cloned HIR function with consumer-local symbols and types.
    pub function: radix_hir::HirFunction,
    /// Cloned item annotations with consumer-local symbols and types.
    pub annotations: Vec<radix_hir::HirAnnotation>,
}

/// One imported file namespace after its portable interface has been remapped
/// into this analysis unit's symbol and type tables.
///
/// This is an opaque metadata carrier: use `Resolver::namespace_file_*` queries to distinguish
/// source-surface admission from post-HIR canonical lookup. Presence does not imply a lexical
/// module binding, a complete import, target availability, or completed typechecking.
/// Deprecation metadata for a deprecated library-member surface installed from a [`LocalePack`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeprecatedSurfaceInfo {
    /// Deprecated surface spelling written by consumers.
    pub alias: String,
    /// Active localized replacement spelling in the consumer's active [`LocalePack`].
    pub replacement: String,
    /// Edition at which this deprecated surface becomes a hard error, or `None` for warn-only.
    pub retired: Option<radix_diagnostics::Edition>,
}

#[derive(Debug, Clone)]
pub struct ImportedFileInterface {
    /// Consumer surface keys, including locale aliases. Multiple keys may share a nominal ID.
    exports: FxHashMap<LexSymbol, ImportedFileExport>,
    /// Deprecated consumer surface → `(canonical_symbol, DeprecatedSurfaceInfo)`.
    deprecated_exports: FxHashMap<LexSymbol, (LexSymbol, DeprecatedSurfaceInfo)>,
    /// Generic edge-policy contracts exported with callables, keyed by their
    /// consumer-visible member spelling. The synthetic `DefId` is local to this
    /// resolver and exists only to key semantic call obligations.
    tensor_edge_policy_requirements:
        FxHashMap<LexSymbol, (DefId, Vec<TensorEdgePolicyRequirement>)>,
    /// Canonical name → primary consumer surface for names changed by projection.
    /// Source lookup accepts this fallback only outside strict packs; post-HIR lookup uses it
    /// unconditionally because source spelling admission has already happened.
    canonical_exports: FxHashMap<LexSymbol, LexSymbol>,
    /// Non-`la` pack declared rows for this identity: only pack surfaces
    /// resolve. Canonical names are not aliases unless listed as identity rows.
    strict_members: bool,
    /// Provider identity when supplied; absent identities cannot support alias unification.
    identity: Option<InterfaceLibraryIdentity>,
    /// Const data-member export names. Distinct from type exports: only
    /// consts are first-class value references (`module.CONST`), resolved by
    /// [`Resolver::namespace_file_const`].
    const_members: FxHashSet<LexSymbol>,
    /// Folded values of const members whose exporter folded them,
    /// keyed like `const_members`. A const without an entry is not constant
    /// in a consumer's `=` initializer.
    const_values: FxHashMap<LexSymbol, InterfaceConstValue>,
    /// `@ nondum` gates of exported functions, keyed like `exports` (the
    /// consumer-visible member spelling).
    unavailable: FxHashMap<LexSymbol, Vec<InterfaceUnavailable>>,
    /// Device (`@ nucleum`) contracts of exported functions, keyed like
    /// `exports`. Persisted by resolver snapshots with compiled-body policy.
    device_contracts: FxHashMap<LexSymbol, InterfaceDeviceContract>,
    /// Exported functions flagged `field_walk_template`, with optional imported HIR body.
    field_walk_templates: FxHashMap<LexSymbol, Option<ImportedFieldWalkTemplate>>,
    /// Exported functions assigned to `RadixLane::Air`.
    air_callables: FxHashSet<LexSymbol>,
    /// Ordinary-callable eligibility assertions, keyed by the same consumer surfaces as exports.
    /// Kept separate from device roles: an eligible helper is not thereby a kernel or fragment.
    eligibility_contracts: FxHashMap<LexSymbol, InterfaceEligibilityContract>,
    /// Live source-provider evidence, never restored from interface snapshots.
    source_helpers: FxHashMap<LexSymbol, crate::file_interface::DeviceSourceHelper>,
    source_kernels: FxHashSet<LexSymbol>,
    /// Precomputed `comparable` typus-parameter flags for exported generic functions.
    comparable_functions: FxHashMap<LexSymbol, Vec<bool>>,
    /// Declared parameter names for exported functions.
    function_param_names: FxHashMap<LexSymbol, Vec<LexSymbol>>,
    /// Precomputed TypeScript runtime size parameters for exported generic functions.
    unbound_size_params: FxHashMap<LexSymbol, Vec<(usize, LexSymbol, bool)>>,
    word_policy_params: FxHashMap<LexSymbol, Vec<(usize, LexSymbol, radix_hir::WordPolicySlot)>>,
    /// `@ shader_contract "<role>"` roles of exported functions, keyed by consumer-visible
    /// member spelling (or its canonical projection).
    shader_contract_roles: FxHashMap<LexSymbol, String>,
    /// Module-level `@ faber deprecated` attached to the imported module's `regio`, if any.
    module_deprecation: Option<crate::file_interface::InterfaceDeprecation>,
    /// Exported top-level declarations marked `@ faber deprecated`, keyed by consumer-visible symbol.
    api_deprecated_exports: FxHashMap<LexSymbol, crate::file_interface::InterfaceDeprecation>,
    /// Exported type members (fields, methods, variants) marked `@ faber deprecated`,
    /// keyed by `(owner_type_symbol, member_symbol)`.
    api_deprecated_members:
        FxHashMap<(LexSymbol, LexSymbol), crate::file_interface::InterfaceDeprecation>,
}

impl ImportedFileInterface {
    /// Construct an imported namespace shell with phase-1 exports and empty side tables.
    fn new(
        exports: FxHashMap<LexSymbol, ImportedFileExport>,
        canonical_exports: FxHashMap<LexSymbol, LexSymbol>,
        strict_members: bool,
        identity: Option<InterfaceLibraryIdentity>,
    ) -> Self {
        Self {
            exports,
            deprecated_exports: FxHashMap::default(),
            tensor_edge_policy_requirements: FxHashMap::default(),
            canonical_exports,
            strict_members,
            identity,
            const_members: FxHashSet::default(),
            const_values: FxHashMap::default(),
            unavailable: FxHashMap::default(),
            device_contracts: FxHashMap::default(),
            eligibility_contracts: FxHashMap::default(),
            source_helpers: FxHashMap::default(),
            source_kernels: FxHashSet::default(),
            field_walk_templates: FxHashMap::default(),
            air_callables: FxHashSet::default(),
            comparable_functions: FxHashMap::default(),
            function_param_names: FxHashMap::default(),
            unbound_size_params: FxHashMap::default(),
            word_policy_params: FxHashMap::default(),
            shader_contract_roles: FxHashMap::default(),
            module_deprecation: None,
            api_deprecated_exports: FxHashMap::default(),
            api_deprecated_members: FxHashMap::default(),
        }
    }
}

/// Remapped contract for a single imported file export.
#[derive(Debug, Clone)]
enum ImportedFileExport {
    /// Imported function: remapped signature plus the declared `axis`
    /// markers in parameter order. A [`FuncSig`] collapses `axis` into
    /// `SemanticParamMode::Owned`, so the flags travel beside it rather
    /// than being lost at the import boundary.
    Function(FuncSig, Vec<bool>),
    /// Type payload for aliases, nominal enums/interfaces, and const members.
    Type(ImportedFileType),
    /// Struct identity plus its successfully remapped construction/member contract.
    Struct(ImportedFileStruct),
}

/// Shared type payload; `def_id` is absent for aliases and consts installed from live interfaces.
#[derive(Debug, Clone)]
struct ImportedFileType {
    /// Consumer type payload, also used for consts whose membership is tracked separately.
    ty: TypeId,
    /// Nominal definition when present; live aliases and consts have no independent nominal ID.
    def_id: Option<DefId>,
    /// Remapped interface methods; enum/alias/const rows normally leave this empty.
    methods: Vec<ImportedFileInterfaceMethod>,
    /// Ordered declaration parameter kinds for the exported alias/nominal.
    /// Drives kind-directed application checking on `namespace.Type<…>` uses;
    /// empty for const exports and legacy artifact-restored interfaces.
    decl_param_kinds: Vec<radix_syntax::GenericParamKind>,
}

/// One `@ ad` route served by an imported file, with its conversation
/// types materialized into this file's type table.
#[derive(Debug, Clone, Copy)]
pub struct ImportedAdRoute {
    /// Route spelling in the consumer interner; no namespace qualification is added here.
    pub route: LexSymbol,
    /// Handler parameter type, or `nihil`.
    pub opener: TypeId,
    /// Item type, or `vacuum`.
    pub reply: TypeId,
    /// Declared failure payload, when present.
    pub error: Option<TypeId>,
    /// Synchronous/asynchronous and single-item/cursor delivery posture.
    pub kind: crate::file_interface::RouteHandlerKind,
    /// Whether the imported route is an unoverridden `answer ... external` host contract.
    pub external: bool,
}

/// Callable member remapped into consumer arenas, retaining native and source-facing names.
///
/// Live installation allocates a callback identity without adding a lexical binding. Snapshot
/// restoration preserves that identity but does not rebuild all analysis-time metadata.
#[derive(Debug, Clone)]
pub struct ImportedFileInterfaceMethod {
    /// Consumer-local definition identity for this imported callback. It is
    /// allocated while the imported method descriptor is installed so later
    /// semantic sidecars can retain a checked callback identity without
    /// borrowing a producer arena's `DefId`.
    pub def_id: DefId,
    /// Canonical library method identity.
    pub name: LexSymbol,
    /// First projected method spelling in the consumer interner; additional locale aliases are
    /// not retained in this descriptor.
    pub surface_name: LexSymbol,
    /// Deprecated consumer surface spellings accepted for this method alongside its deprecation info.
    pub deprecated_surfaces: Vec<(LexSymbol, DeprecatedSurfaceInfo)>,
    /// Remapped parameter/result contract in the consumer type table.
    pub sig: FuncSig,
    /// Declared `axis` markers in parameter order. Live imports include one flag per parameter;
    /// artifact restoration supplies an empty vector because the wire representation lacks it.
    pub axis: Vec<bool>,
    /// Receiver-write summary; `None` when unknown or not preserved by an artifact.
    pub mutates_receiver: Option<bool>,
    /// Member visibility for `genus` methods; public elsewhere.
    pub visibility: radix_syntax::MemberVisibility,
    /// `@ nondum` gates of a `genus` method; the checker refuses a call when a gate applies
    /// to the selected target. An empty list imposes no availability restriction.
    pub unavailable: Vec<InterfaceUnavailable>,
}

/// Struct shell filled after all imported nominal identities have been installed.
#[derive(Debug, Clone)]
struct ImportedFileStruct {
    /// Exporter's opt-in to JSON construction, independent of ordinary struct construction.
    is_json: bool,
    /// Contracts the exporting genus names in `implet`, remapped into this
    /// file's type table. Phase 2 of file import fills it (every nominal is
    /// installed by then); typecheck reads it as the declared conformance.
    implements: Vec<radix_types::ContractRef>,
    /// Consumer nominal identity, shared by identity-bearing duplicate imports.
    def_id: DefId,
    /// `Type::Struct(def_id)` interned in the consumer table.
    ty: TypeId,
    /// Successfully remapped members in declaration order, not a complete producer inventory.
    fields: Vec<ImportedFileStructField>,
    /// Installed method descriptors; their callback IDs need no lexical binding.
    methods: Vec<ImportedFileInterfaceMethod>,
    /// Ordered generic-declaration parameter names, interned at import so the
    /// MIR lowering context can register `struct_type_params` for imported
    /// generic structs (field projection through an applied nominal).
    type_params: Vec<LexSymbol>,
}

/// Successfully remapped struct or variant field, preserving exporter declaration order.
///
/// Omitted fields are not represented by placeholder types. Defaults, when present, are imported
/// HIR expressions that must be interpreted with the same consumer arenas.
#[derive(Debug, Clone)]
pub struct ImportedFileStructField {
    /// Canonical field spelling in the consumer interner; not a projected locale alias.
    pub name: LexSymbol,
    /// Field type in the consumer table.
    pub ty: TypeId,
    /// Whether the declaration marked the field optional.
    pub optional: bool,
    /// Whether construction requires the field, as recorded by the exporter.
    pub required: bool,
    /// Authored genus field modifier; `None` for an unmarked or variant payload field.
    pub modifier: Option<radix_syntax::FieldModifier>,
    /// Member visibility, carried across the interface.
    pub visibility: radix_syntax::MemberVisibility,
    /// Remapped initializer, or `None` when no portable default was exported.
    pub init: Option<HirExpression>,
}

/// Owned struct metadata tuple: consumer definition, ordered fields, ordered methods, and
/// ordered generic parameter names. Empty lists represent no successfully imported members or
/// no declaration parameters; they do not prove that the exporter declared none.
pub type ImportedFileStructEntry = (
    DefId,
    Vec<ImportedFileStructField>,
    Vec<ImportedFileInterfaceMethod>,
    Vec<LexSymbol>,
);

/// One installed type export with a consumer-local nominal definition.
#[derive(Debug, Clone, Copy)]
pub struct ImportedFileTypeExport {
    /// Consumer-visible export key in the analysis interner.
    pub member: LexSymbol,
    /// Nominal definition; live type aliases and consts without a definition are excluded.
    pub def_id: DefId,
}

/// Nominal kind, optional home-module identity (provider/package/module path), and export name.
/// Identity-bearing imports with the same key reuse one semantic type, even under different
/// namespace aliases; different module identities remain distinct despite equal short names.
/// Without provenance, installers allocate independent shells rather than treating equal names as
/// proof of shared ownership. The `None` key is retained for lookup, not duplicate reuse.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct ImportedNominalKey {
    kind: InterfaceNominalKind,
    identity: Option<InterfaceLibraryIdentity>,
    name: LexSymbol,
}

/// Consumer-side enum variant metadata.
#[derive(Debug, Clone)]
pub struct ImportedEnumVariant {
    /// Consumer-local variant definition, distinct from its parent enum's definition.
    pub def_id: DefId,
    /// Canonical variant spelling in the consumer interner.
    pub name: LexSymbol,
    /// Variant-specific payload fields in declaration order, using consumer types. Shared
    /// `commune` fields live separately. Empty means a unit payload or that all fields were
    /// omitted; inspect `payload_unresolved` before treating it as a constructible unit variant.
    pub fields: Vec<ImportedFileStructField>,
    /// True when at least one payload field's type or default failed consumer-side remap and
    /// that field is omitted from `fields`. The row stays visible so the commune projection
    /// can arm the variant (its pattern binds only the shared field), but
    /// [`Resolver::variant_child`] excludes the row so the package-MIR merge
    /// still fails closed on the unknown payload identity.
    pub payload_unresolved: bool,
}

/// One `@ commune` field on a union, local or imported.
///
/// Construction and matching concatenate these in front of each variant's own
/// payload. Member access on the union type looks them up here.
#[derive(Debug, Clone, Copy)]
pub struct CommuneField {
    /// Shared field spelling in the analysis interner.
    pub name: LexSymbol,
    /// Shared payload type in the accompanying type table.
    pub ty: TypeId,
    /// Declaration byte range, or a default span for imported metadata.
    pub span: Span,
}

/// Ordered concrete conversion-pair identity: exactly `(source → destination)`.
///
/// `(A, B)` and `(B, A)` are distinct rows. Generic helpers cannot key rows;
/// both ends must be concrete `TypeId`s by the time a row is enrolled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ConversionPair {
    /// Input type in the registry's accompanying type table.
    pub source: TypeId,
    /// Result type in the same table; reversing the pair selects a different conversion.
    pub destination: TypeId,
}

impl ConversionPair {
    /// Form a directional lookup key without validating concreteness or normalizing types.
    ///
    /// Callers must establish that both IDs belong to the same table and satisfy conversion
    /// admission rules. Equal source and destination IDs are representable by this constructor.
    #[must_use]
    pub fn new(source: TypeId, destination: TypeId) -> Self {
        Self {
            source,
            destination,
        }
    }
}

/// One row of the conversion coherence registry.
///
/// Builtin and user rows share this shape and the same ordered-pair identity. A builtin row carries
/// no user `fn_def_id` and enrolls in the global scope. Seeded before user enrollment, it is
/// visible everywhere and rejects later user rows for its pair. Public fields are descriptive data;
/// constructing a row does not validate these relationships.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConversionRow {
    /// Concrete directional type key; both IDs belong to the accompanying type table.
    pub pair: ConversionPair,
    /// Owning callable; `None` marks a compiler-shipped builtin row.
    pub fn_def_id: Option<DefId>,
    /// Declaration span; builtin rows seeded without a source location use
    /// [`Span::default`].
    pub span: Span,
    /// Scope the row was enrolled in.
    pub scope: ScopeId,
    /// Whether the row is compiler-shipped. Builtin rows reject user rows for
    /// the same pair at enrollment time (non-shadowing).
    pub builtin: bool,
}

/// Why a conversion row could not be enrolled.
///
/// Both variants carry the two source spans of the conflicting rows so
/// diagnostics can report both declarations, mirroring the union duplicate-arm
/// check's `first_span` / `second_span` shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConversionRowConflict {
    /// The ordered pair is already enrolled in the same scope (or is a second builtin row).
    /// `first_span` identifies the installed row; `second_span` identifies the rejected row.
    Duplicate { first_span: Span, second_span: Span },
    /// The ordered pair is owned by a compiler-shipped builtin row; a user row
    /// may not shadow it in any scope. `builtin_span` locates the installed builtin and
    /// `user_span` locates the rejected declaration.
    BuiltinShadow { builtin_span: Span, user_span: Span },
}

/// Classify a portable export for locale projection; nominal declarations use type rows.
fn exported_member_kind(export: &FileExportKind) -> InterfaceMemberKind {
    match export {
        FileExportKind::Function(_) => InterfaceMemberKind::Function,
        FileExportKind::TypeAlias(_)
        | FileExportKind::Struct(_)
        | FileExportKind::Enum(_)
        | FileExportKind::Interface(_)
        | FileExportKind::Space(_) => InterfaceMemberKind::Type,
        FileExportKind::Const(..) => InterfaceMemberKind::Const,
    }
}

/// Whether an installed file export carries the given consumer `DefId`.
fn export_contains_def_id(export: &ImportedFileExport, def_id: DefId) -> bool {
    match export {
        ImportedFileExport::Function(..) => false,
        ImportedFileExport::Type(ty) => ty.def_id == Some(def_id),
        ImportedFileExport::Struct(strukt) => strukt.def_id == def_id,
    }
}

/// Choose listed locale surfaces, falling back to the canonical name outside admission checks.
///
/// Pack surfaces retain declaration order. Installers use the first entry for their projection
/// index; this need not be the pack's preferred emission spelling from `library_member_surface`.
fn projected_member_names(
    locale_pack: Option<&LocalePack>,
    identity: Option<&InterfaceLibraryIdentity>,
    owner: Option<&str>,
    kind: InterfaceMemberKind,
    canonical: &str,
) -> Vec<String> {
    let Some(pack) = locale_pack else {
        return vec![canonical.to_owned()];
    };
    let Some(identity) = identity else {
        return vec![canonical.to_owned()];
    };
    let surfaces = pack.library_member_surfaces(identity, owner, kind, canonical);
    if surfaces.is_empty() {
        vec![canonical.to_owned()]
    } else {
        surfaces.into_iter().map(str::to_owned).collect()
    }
}

/// Resolve the source identity and canonical member name of a re-export.
///
/// Library interfaces retain child exports under names such as
/// `data.BufferGeometry`. The nested nominal still belongs to the child
/// module (`geometry/data`), not the parent facade (`geometry`). Importing the
/// re-export under the parent identity therefore makes a same-module nominal
/// in a callable signature look unknown. Carry the re-export path back into
/// the identity and project locale rows against the child member.
fn reexport_context(
    identity: Option<&InterfaceLibraryIdentity>,
    member: &str,
) -> (Option<InterfaceLibraryIdentity>, String) {
    let Some((prefix, canonical)) = member.rsplit_once('.') else {
        return (identity.cloned(), member.to_owned());
    };
    let Some(identity) = identity else {
        return (None, canonical.to_owned());
    };
    let mut child_identity = identity.clone();
    child_identity.module_path.extend(
        prefix
            .split('.')
            .filter(|segment| !segment.is_empty())
            .map(str::to_owned),
    );
    (Some(child_identity), canonical.to_owned())
}

/// Treat no pack, English, and the Latin pack as identity-spelling modes.
///
/// English is the canonical source surface: its library member rows are
/// identity rows, so a canonical name is always authorized there even when an
/// English fragment lists only part of a module.
fn is_identity_locale_pack(locale_pack: Option<&LocalePack>) -> bool {
    locale_pack.is_none_or(|pack| matches!(pack.metadata.id.as_str(), "en" | "la"))
}

/// Require explicit pack ownership before applying a total member-spelling boundary.
fn pack_defines_library_identity(
    locale_pack: Option<&LocalePack>,
    identity: Option<&InterfaceLibraryIdentity>,
) -> bool {
    match (locale_pack, identity) {
        (Some(pack), Some(identity)) => pack.defines_library_identity(identity),
        _ => false,
    }
}

/// Install a member under a non-`la` pack only when the pack lists it.
/// `la` / no pack, and libraries the pack does not define, stay identity-surface.
fn install_localized_member(
    locale_pack: Option<&LocalePack>,
    identity: Option<&InterfaceLibraryIdentity>,
    owner: Option<&str>,
    kind: Option<InterfaceMemberKind>,
    canonical: &str,
) -> bool {
    if is_identity_locale_pack(locale_pack) || !pack_defines_library_identity(locale_pack, identity)
    {
        return true;
    }
    let (Some(pack), Some(identity), Some(kind)) = (locale_pack, identity, kind) else {
        return true;
    };
    pack.library_member_surface(identity, owner, kind, canonical)
        .is_some()
}

/// A non-Latin pack is strict only for library identities it explicitly defines.
fn strict_library_members(
    locale_pack: Option<&LocalePack>,
    identity: Option<&InterfaceLibraryIdentity>,
) -> bool {
    !is_identity_locale_pack(locale_pack) && pack_defines_library_identity(locale_pack, identity)
}

/// Return the surfaces that a skipped member was authorized to use.
///
/// A strict pack with no row intentionally returns an empty list. Falling back
/// to the canonical spelling here would make the diagnostic look as though the
/// omitted member remained available, which is precisely the boundary this
/// record exists to make visible.
fn skipped_member_surfaces(
    locale_pack: Option<&LocalePack>,
    identity: Option<&InterfaceLibraryIdentity>,
    owner: Option<&str>,
    kind: InterfaceMemberKind,
    canonical: &str,
) -> Vec<String> {
    if strict_library_members(locale_pack, identity) {
        return locale_pack
            .and_then(|pack| {
                identity
                    .map(|identity| pack.library_member_surfaces(identity, owner, kind, canonical))
            })
            .unwrap_or_default()
            .into_iter()
            .map(str::to_owned)
            .collect();
    }
    projected_member_names(locale_pack, identity, owner, kind, canonical)
}

/// Declaration category for a resolved definition.
///
/// These categories are semantic rather than syntactic; for example, methods
/// and free functions share callable behavior later, but keeping distinct
/// symbol kinds preserves enough provenance for member lookup and diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolKind {
    /// Local or module-level value binding.
    Local,
    /// Compiler-injected `@ nucleum lane "name"` binding.
    Lane,
    /// Runtime function or method parameter binding.
    Param,
    /// Free callable declaration, including injected callable bindings.
    Function,
    /// Callable member declaration retained separately from free functions.
    Method,
    /// Nominal struct (`genus`) declaration usable in type syntax.
    Struct,
    /// Nominal enum or union (`discretio`) declaration usable in type syntax.
    Enum,
    /// Enum/union constructor identity, indexed separately by parent and name.
    Variant,
    /// Named data member of a nominal declaration.
    Field,
    /// Nominal interface (`implendum`) declaration usable in type syntax.
    Interface,
    /// Alias declaration or reader-pack spelling for a semantic type.
    TypeAlias,
    /// Generic type parameter binding, not a runtime value.
    TypeParam,
    /// Compile-time size/index parameter (`magnitudo N`).
    IndexParam,
    /// Compile-time policy parameter (`via V`).
    PolicyParam,
    /// Relational-view schema declaration (`schema`). A type-namespace
    /// identity per the `typus`/`genus` declared-type precedent, distinct from
    /// a genus: the schema carries ordered relational column metadata, never a
    /// field list, and is never a runtime value.
    Schema,
    /// Computational space declaration (`spatium`).
    Space,
    /// Coordinate axis member declared inside a `spatium`.
    SpaceAxis,
    /// Import namespace binding used to route qualified member lookup.
    Module,
}

impl SymbolKind {
    /// Return whether this category participates in lexical type lookup.
    ///
    /// Index parameters are not types. This classification alone does not ensure a type has
    /// been attached to the symbol or that a particular type application is valid.
    #[must_use]
    pub fn is_type(self) -> bool {
        matches!(
            self,
            SymbolKind::Struct
                | SymbolKind::Enum
                | SymbolKind::Interface
                | SymbolKind::TypeAlias
                | SymbolKind::TypeParam
                | SymbolKind::Schema
                | SymbolKind::Space
        )
    }

    /// Return whether this category can contribute a value-name diagnostic suggestion.
    ///
    /// This is a suggestion filter, not proof that a definition is a callable or readable value;
    /// modules and member categories also pass the filter.
    #[must_use]
    pub fn is_value_name(self) -> bool {
        !matches!(
            self,
            SymbolKind::Struct
                | SymbolKind::Enum
                | SymbolKind::Interface
                | SymbolKind::TypeAlias
                | SymbolKind::TypeParam
                | SymbolKind::IndexParam
                | SymbolKind::PolicyParam
                | SymbolKind::Schema
                | SymbolKind::Space
        )
    }
}

/// Result of a bare-name variant lookup through the per-union namespace.
///
/// Ordinary lexical bindings are not considered here. Local and builtin parents take precedence
/// over imported parents; ambiguity counts registered candidates, not active lexical frames.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BareVariantLookup {
    /// No registered candidate defines this variant name.
    None,
    /// One candidate remains after local precedence; the payload is its variant definition.
    Single(DefId),
    /// Two or more candidate unions define it — bare use is an ambiguity.
    /// `defining_unions` counts candidates after preferring local declarations.
    Ambiguous { defining_unions: usize },
}

impl BareVariantLookup {
    /// Return the sole candidate identity, or `None` for both a miss and ambiguity.
    /// Inspect the enum itself when diagnostics must distinguish those two failures.
    #[must_use]
    pub fn def_id(self) -> Option<DefId> {
        match self {
            BareVariantLookup::Single(def_id) => Some(def_id),
            BareVariantLookup::None | BareVariantLookup::Ambiguous { .. } => None,
        }
    }
}

/// Result of resolving a variant path's qualified imported parent (`a.A.X`).
///
/// Qualification binds the imported parent identity before any bare-variant
/// fallback: two imported unions may share a terminal variant
/// name, and a miss against an identified variant-bearing parent is a hard
/// error — it never falls through to the bare table and binds through another
/// union.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QualifiedVariantPathLookup {
    /// Not a qualified imported variant path: too few segments, no module namespace prefix, the
    /// penultimate segment names no type export, or the type export carries
    /// no variants. Callers keep the legacy bare fallback.
    NotQualified,
    /// The terminal segment is one of the imported type's declared variants.
    Variant(DefId),
    /// The penultimate names a variant-bearing type export of the namespace
    /// but the terminal is not among its declared variants — fail closed.
    UnknownVariant,
}

/// Imported `spatium` surface row exposed for post-reload domain reconstruction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImportedSpaceImportSurface {
    /// Namespace binding key in `file_interfaces`.
    pub namespace: LexSymbol,
    /// Producer module identity, when available.
    pub identity: Option<InterfaceLibraryIdentity>,
    /// Consumer-local `DefId` of the imported space.
    pub space_def_id: DefId,
    /// Canonical space declaration name in its home module.
    pub canonical_name: LexSymbol,
    /// Exported surface spellings in `namespace` for fallback provider matching.
    pub export_surfaces: Vec<LexSymbol>,
}

/// Start of resolver-allocated declaration IDs; owned by `radix_types` alongside `DefId` ranges.
pub use radix_types::USER_DEF_ID_BASE;
/// Zero is not allocated: builtin registration begins at the first nonzero identity.
const BUILTIN_DEF_ID_BASE: u32 = 0x0000_0001;

/// Mutable name-resolution state shared by collection, resolution, and HIR lowering.
///
/// The resolver behaves like a stack while walking syntax, but stores scopes in
/// an arena so `ScopeId` and `DefId` values remain stable after traversal moves
/// elsewhere. Independent counters start in builtin and user ID ranges, so adding builtins
/// does not shift user IDs. Range exhaustion is not checked here: callers must not allocate
/// across the bands defined by `radix_types::DefId`.
///
/// A resolver is meaningful only with its analysis interner and type table. Binding APIs trust
/// caller-provided IDs and cached kinds; they do not validate symbol-table coherence. Public
/// import queries distinguish source surfaces from post-HIR canonical names. Enumeration APIs
/// over hash maps have unspecified order and may repeat identities installed under aliases
/// unless their own contract says otherwise. No query emits diagnostics or performs I/O.
///
/// Choose a query for the fact required, rather than treating all lookups as name resolution:
///
/// | Query family | Fact established |
/// | --- | --- |
/// | `lookup` / `lookup_type` | A binding in the active lexical chain; no type validity proof. |
/// | `get_symbol` | Stored metadata by identity, independent of lexical visibility. |
/// | `variant_child` / `lookup_variant_bare` | Parent-qualified membership or bare candidates. |
/// | `namespace_file_*` | Installed import payload, with policy varying by accessor. |
/// | `imported_nominal_*` | Imported identity in consumer arenas, not a source name binding. |
///
/// Source-facing import queries take admitted surface spellings; `_canonical` queries are for
/// names already normalized in HIR. Neither family alone proves target availability. Declaration
/// visibility, source spelling, export membership, and availability are separate checks.
/// Authored callable qualifiers on a closure expression.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CallableQualifiers {
    /// Capturing modifier (`captura` / `capture`).
    pub is_capturing: bool,
    /// Effect-free modifier (`purus` / `pure`).
    pub is_pure: bool,
    /// Explicit read-only modifier (`immutata` / `readonly`).
    pub is_readonly: bool,
    /// Allocation-free modifier (`generis` / `static`).
    pub is_static: bool,
}

/// A checked source-level associated-size supply.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AssocSizeSupply {
    Literal(u64),
    ParamRef(LexSymbol),
}

/// A supply and its source location, retained independently of ordinary fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct AssocSizeSupplyRow {
    pub(crate) name: LexSymbol,
    pub(crate) supply: AssocSizeSupply,
    pub(crate) span: Span,
}

#[derive(Clone)]
pub struct Resolver {
    /// Active Faber language edition for edition-gated semantic resolution diagnostics.
    edition: radix_diagnostics::Edition,
    /// Append-only lexical scope stack and eager nearest-name lookup shadow.
    lexical: LexicalScopes,
    /// Definition metadata outlives the scope walk and need not have a lexical binding.
    symbols: FxHashMap<DefId, Symbol>,
    /// Checked supplies keyed by owner. Missing local owners are known empty; an
    /// imported owner with unavailable or conflicting metadata is stored as None.
    assoc_size_supplies: FxHashMap<DefId, Option<Vec<AssocSizeSupplyRow>>>,
    /// Interface identities named by each generic type parameter's bounds.
    projection_contracts: FxHashMap<DefId, Vec<DefId>>,
    /// Local requirement rows; a conflicting declaration leaves the row unavailable.
    local_contract_sizes: FxHashMap<DefId, Option<Vec<LexSymbol>>>,
    /// Disjoint user and builtin definition ID counters.
    ids: DefIdAllocator,
    /// Registered compiler-owned builtins (`forma`, frame nominals, `trapped`, GPU intrinsics).
    builtins: BuiltinRegistry,
    /// Enum/union variant parent links and name/bare-lookup indexes.
    variants: VariantRegistry,
    /// Package-supplied namespace visibility tiers, seam flags, self-test import key, and usage.
    namespaces: NamespacePolicy,
    /// Ownership, legacy short-name ambiguity state, and canonical identity unification index.
    imported_nominals: ImportedNominalIndex,
    /// Installed portable file interfaces, `@ ad` routes, and imported nominal metadata.
    imported_interfaces: ImportedInterfaceTables,
    /// Selective-import routing and availability gates keyed by caller-owned binding `DefId`.
    selective_imports: SelectiveImportIndex,
    /// Reader-locale pack word surfaces and builtin keyword spelling tables.
    locale_words: LocaleWordTables,
    /// Declaration-level semantic metadata (generics, commune fields, schemas, conversions).
    declarations: DeclarationMetadata,
    /// Runtime-only resolve/lowering/checker side tables excluded from snapshots.
    side_tables: AnalysisSideTables,
    /// Cache of `name_suggestion_key` folds per interned symbol.
    ///
    /// The folded key is a pure function of the interned string, so entries
    /// never go stale across scope push/pop (a per-snapshot candidate-set
    /// cache would be unsound — visible names are scope-position-dependent).
    /// Lazily populated by the semantic name-suggestion path; derived runtime
    /// state, excluded from snapshots.
    pub(crate) name_suggestion_folds: RefCell<FxHashMap<LexSymbol, String>>,
}

impl Resolver {
    #[cfg(test)]
    pub(crate) fn projection_param_for_test(&self, span: Span) -> Option<DefId> {
        self.symbols
            .values()
            .find(|s| s.kind == SymbolKind::TypeParam && s.span == span)
            .map(|s| s.def_id)
    }

    /// Register size requirements of a local interface before resolving signatures.
    pub(crate) fn register_projection_interface(&mut self, id: DefId, sizes: Vec<LexSymbol>) {
        match self.local_contract_sizes.entry(id) {
            std::collections::hash_map::Entry::Vacant(entry) => {
                entry.insert(Some(sizes));
            }
            std::collections::hash_map::Entry::Occupied(mut entry) => {
                entry.insert(None);
            }
        }
    }

    /// Record one resolved interface bound on a type parameter.
    pub(crate) fn record_projection_bound(&mut self, param: DefId, contract: DefId) {
        let bounds = self.projection_contracts.entry(param).or_default();
        if !bounds.contains(&contract) {
            bounds.push(contract);
        }
    }

    /// Return the interface identities with available metadata that declare `member`.
    /// `None` means there is no usable bound; `Some(empty)` means usable bounds
    /// exist but none declare the member. The parameter must still be in scope.
    #[must_use]
    pub fn assoc_size_projection(&self, param: DefId, member: LexSymbol) -> Option<Vec<DefId>> {
        let symbol = self.get_symbol(param)?;
        if symbol.kind != SymbolKind::TypeParam || self.lookup_type(symbol.name) != Some(param) {
            return None;
        }
        let mut usable = false;
        let mut matches = Vec::new();
        for &contract in self.projection_contracts.get(&param).into_iter().flatten() {
            let sizes = match self.local_contract_sizes.get(&contract) {
                Some(row) => row.as_deref(),
                None => self.imported_contract_sizes(contract),
            };
            if let Some(sizes) = sizes {
                usable = true;
                if sizes.contains(&member) {
                    matches.push(contract);
                }
            }
        }
        usable.then_some(matches)
    }

    /// Resolve a checked associated size on a concrete class in the same type arena.
    /// Forwarded supplies retain the exact applied witness; absent metadata or
    /// an unbound parameter cannot produce a witness.
    pub fn resolve_assoc_size(
        &self,
        concrete_ty: TypeId,
        member: LexSymbol,
        types: &mut TypeTable,
    ) -> Option<crate::index::IndexId> {
        use radix_types::{AppliedArg, GenericParamSort, IndexExpr};

        let (_, concrete_ty) = types.peel_access_marker(concrete_ty);
        let (owner, args) = match types.get(concrete_ty) {
            Type::Struct(owner) => (*owner, Vec::new()),
            Type::Applied(base, args) => match types.get(*base) {
                Type::Struct(owner) => (*owner, args.clone()),
                _ => return None,
            },
            _ => return None,
        };
        let row = self
            .assoc_size_supplies(owner)?
            .iter()
            .find(|row| row.name == member)?;
        match row.supply {
            AssocSizeSupply::Literal(value) => Some(types.intern_index(IndexExpr::Literal(value))),
            AssocSizeSupply::ParamRef(name) => {
                let position = self
                    .generic_param_descriptors(owner)?
                    .iter()
                    .position(|param| param.name == name && param.sort == GenericParamSort::Size)?;
                match args.get(position)? {
                    AppliedArg::Size(witness) => Some(*witness),
                    _ => None,
                }
            }
        }
    }

    /// Return checked supply rows, or None for unavailable imported metadata.
    pub(crate) fn assoc_size_supplies(&self, owner: DefId) -> Option<&[AssocSizeSupplyRow]> {
        match self.assoc_size_supplies.get(&owner) {
            Some(rows) => rows.as_deref(),
            None => Some(&[]),
        }
    }

    #[cfg(test)]
    pub(crate) fn forget_imported_contract_params(&mut self, owner: DefId) {
        self.imported_interfaces.contract_type_params.remove(&owner);
    }

    /// Snapshot checked rows using portable names, preserving unavailable metadata.
    pub fn snapshot_assoc_size_supplies(
        &self,
        owner: DefId,
        interner: &radix_lexer::Interner,
    ) -> Option<Vec<crate::file_interface::InterfaceAssocSizeSupplyRow>> {
        use crate::file_interface::{
            InterfaceAssocSizeSupply as Portable, InterfaceAssocSizeSupplyRow,
        };
        self.assoc_size_supplies(owner).map(|rows| {
            rows.iter()
                .map(|row| InterfaceAssocSizeSupplyRow {
                    name: interner.resolve(row.name).to_owned(),
                    supply: match row.supply {
                        AssocSizeSupply::Literal(value) => Portable::Literal(value),
                        AssocSizeSupply::ParamRef(name) => {
                            Portable::ParamRef(interner.resolve(name).to_owned())
                        }
                    },
                })
                .collect()
        })
    }

    /// Whether a field is a checked forwarded associated size.
    pub fn is_forwarded_assoc_size(&self, owner: DefId, name: LexSymbol) -> bool {
        self.assoc_size_supplies(owner).is_some_and(|rows| {
            rows.iter()
                .any(|row| row.name == name && matches!(row.supply, AssocSizeSupply::ParamRef(_)))
        })
    }

    /// Append a checked row for an owner without conflating it with fields.
    pub(crate) fn record_assoc_size_supply(&mut self, owner: DefId, row: AssocSizeSupplyRow) {
        self.assoc_size_supplies
            .entry(owner)
            .or_insert_with(|| Some(Vec::new()))
            .as_mut()
            .expect("local owner supplies available")
            .push(row);
    }

    /// Build a resolver with one empty global frame and independent definition counters.
    ///
    /// No builtin definitions, import contracts, or auxiliary analysis facts are installed.
    /// Semantic setup registers builtins before collecting user definitions; an empty resolver
    /// alone is not sufficient input to HIR lowering or typechecking. Setup normally then loads
    /// locale type aliases and namespace policy, collects declarations, installs typed interfaces,
    /// and resolves bodies. Collection and import installation share this resolver's ID counters.
    #[must_use]
    pub fn new() -> Self {
        Self {
            edition: radix_diagnostics::Edition::DEFAULT,
            lexical: LexicalScopes::new(),
            symbols: FxHashMap::default(),
            assoc_size_supplies: FxHashMap::default(),
            projection_contracts: FxHashMap::default(),
            local_contract_sizes: FxHashMap::default(),
            ids: DefIdAllocator::new(),
            builtins: BuiltinRegistry::default(),
            variants: VariantRegistry::default(),
            namespaces: NamespacePolicy::default(),
            imported_nominals: ImportedNominalIndex::default(),
            imported_interfaces: ImportedInterfaceTables::default(),
            selective_imports: SelectiveImportIndex::default(),
            locale_words: LocaleWordTables::default(),
            declarations: DeclarationMetadata::default(),
            side_tables: AnalysisSideTables::default(),
            name_suggestion_folds: RefCell::new(FxHashMap::default()),
        }
    }

    /// Configure the active Faber language edition for resolution-phase diagnostics.
    pub fn set_edition(&mut self, edition: radix_diagnostics::Edition) {
        self.edition = edition;
    }

    /// Return the active Faber language edition configured for this resolver.
    #[must_use]
    pub const fn edition(&self) -> radix_diagnostics::Edition {
        self.edition
    }

    /// Record authored payload binder modes, including conflicting or-pattern modes.
    pub(crate) fn record_payload_binding(&mut self, def_id: DefId, mutable: bool) {
        if mutable {
            self.side_tables.mutable_payload_binds.insert(def_id);
        } else {
            self.side_tables.immutable_payload_binds.insert(def_id);
        }
    }

    /// Return the runtime-only set of authored mutable payload binding identities.
    #[must_use]
    pub fn mutable_payload_binds(&self) -> &FxHashSet<DefId> {
        &self.side_tables.mutable_payload_binds
    }

    /// Return (mutable, immutable) authored payload mode evidence for a binding.
    /// Both flags can be set when or-pattern alternatives disagree.
    #[must_use]
    pub fn payload_binding_modes(&self, def_id: DefId) -> (bool, bool) {
        (
            self.side_tables.mutable_payload_binds.contains(&def_id),
            self.side_tables.immutable_payload_binds.contains(&def_id),
        )
    }

    /// Transfer payload mode evidence when or-pattern binding identities are unified.
    pub(crate) fn merge_payload_binding_modes(&mut self, from: DefId, to: DefId) {
        if self.side_tables.mutable_payload_binds.contains(&from) {
            self.side_tables.mutable_payload_binds.insert(to);
        }
        if self.side_tables.immutable_payload_binds.contains(&from) {
            self.side_tables.immutable_payload_binds.insert(to);
        }
    }

    /// Remember a declaration's explicitly authored readonly modifier for body checks.
    pub(crate) fn record_readonly_callable(&mut self, def_id: DefId) {
        self.side_tables.readonly_callables.insert(def_id);
    }

    pub(crate) fn is_readonly_callable(&self, def_id: DefId) -> bool {
        self.side_tables.readonly_callables.contains(&def_id)
    }

    /// Record authored `captura`/`purus`/`immutata`/`generis` qualifiers for a lowered closure expression.
    pub(crate) fn record_clausura_qualifiers(
        &mut self,
        hir_id: radix_hir::HirId,
        qualifiers: CallableQualifiers,
    ) {
        if qualifiers.is_capturing
            || qualifiers.is_pure
            || qualifiers.is_readonly
            || qualifiers.is_static
        {
            self.side_tables
                .clausura_qualifiers
                .insert(hir_id, qualifiers);
        }
    }

    /// Return authored `captura`/`purus`/`immutata`/`generis` qualifiers for a lowered closure expression.
    #[must_use]
    pub fn clausura_qualifiers(&self, hir_id: radix_hir::HirId) -> CallableQualifiers {
        self.side_tables
            .clausura_qualifiers
            .get(&hir_id)
            .copied()
            .unwrap_or_default()
    }

    /// Replace the module-scope static-size snapshots visible to declaration types.
    pub(crate) fn set_module_static_sizes(&mut self, sizes: FxHashMap<LexSymbol, u64>) {
        self.side_tables.module_static_sizes = sizes;
    }

    /// The snapshotted value of a module-scope static size, if one is installed.
    pub(crate) fn module_static_size(&self, symbol: LexSymbol) -> Option<u64> {
        self.side_tables.module_static_sizes.get(&symbol).copied()
    }

    /// The snapshotted value when the visible binding is the module binding.
    pub(crate) fn visible_module_static_size(&self, symbol: LexSymbol) -> Option<u64> {
        let root = self.lexical.root()?.symbols.get(&symbol)?;
        if self.lookup(symbol) != Some(root.def_id) {
            return None;
        }
        self.module_static_size(symbol)
    }

    /// Record scribe-family surfaces from the active reader pack.
    ///
    /// Replaces the previous set with canonical spellings and aliases of the closed output-word
    /// family. Without a pack, Latin keys are both the active surfaces and the fallback identity.
    pub fn load_scribe_family_surfaces(
        &mut self,
        pack: Option<&LocalePack>,
        _interner: &mut Interner,
    ) {
        self.locale_words.scribe_family_surfaces.clear();
        self.locale_words.retired_prefix_not_surfaces.clear();
        let non_key = radix_lexer::KeywordId::Non.canonical_key();
        if let Some(pack) = pack {
            if let Some(binding) = pack.keywords.get(non_key) {
                self.locale_words
                    .retired_prefix_not_surfaces
                    .insert(binding.canonical.clone());
                for alias in &binding.aliases {
                    self.locale_words
                        .retired_prefix_not_surfaces
                        .insert(alias.clone());
                }
            }
        } else {
            self.locale_words
                .retired_prefix_not_surfaces
                .insert(non_key.to_owned());
        }
        for key in radix_lexer::OUTPUT_STATEMENT_KEYS {
            let Some(pack) = pack else {
                self.locale_words
                    .scribe_family_surfaces
                    .insert(key.to_owned());
                continue;
            };
            if let Some(binding) = pack.keywords.get(key) {
                self.locale_words
                    .scribe_family_surfaces
                    .insert(binding.canonical.clone());
                for alias in &binding.aliases {
                    self.locale_words
                        .scribe_family_surfaces
                        .insert(alias.clone());
                }
            }
        }
    }

    /// Return whether `spelling` is a scribe-family surface in the loaded pack.
    ///
    /// An empty surface set falls back to the lexer's direct keyword registry. This is diagnostic
    /// hint classification, not lexical binding or permission to call a compiler builtin.
    #[must_use]
    pub(crate) fn is_scribe_family_surface(&self, spelling: &str) -> bool {
        if !self.locale_words.scribe_family_surfaces.is_empty() {
            return self.locale_words.scribe_family_surfaces.contains(spelling);
        }
        matches!(
            radix_lexer::lookup_keyword_spec(spelling).and_then(|spec| spec.token_kind.clone()),
            Some(
                radix_lexer::TokenKind::Nota
                    | radix_lexer::TokenKind::Vide
                    | radix_lexer::TokenKind::Mone
                    | radix_lexer::TokenKind::Scribe
            )
        )
    }

    /// Return whether `spelling` is the active reader pack's retired prefix-negation
    /// word (`not` / `non` / localized equivalent), used only when an identifier is
    /// unresolved so valid local/function bindings named `not` or `non` stay untouched.
    #[must_use]
    pub(crate) fn is_retired_prefix_not_surface(&self, spelling: &str) -> bool {
        if !self.locale_words.retired_prefix_not_surfaces.is_empty() {
            return self
                .locale_words
                .retired_prefix_not_surfaces
                .contains(spelling);
        }
        radix_lexer::lookup_keyword_spec(spelling)
            .is_some_and(|spec| spec.id == radix_lexer::KeywordId::Non)
    }

    /// Record the math prefix word spellings for the active reader pack.
    ///
    /// Iterates [`radix_lexer::MATH_PREFIX_KEYS`] (the closed set, never a
    /// literal list) and takes the pack's method spelling for each key; with no
    /// pack, or a pack without a row, the canonical key reads as itself,
    /// matching the scanner's default. Replaces any previous set.
    pub fn load_math_word_spellings(
        &mut self,
        pack: Option<&LocalePack>,
        interner: &mut radix_lexer::Interner,
    ) {
        self.locale_words.math_word_by_key.clear();
        for key in radix_lexer::MATH_PREFIX_KEYS {
            let spelling = pack
                .and_then(|p| radix_lexer::KeywordPack::intrinsic_spelling(p, key))
                .unwrap_or(key);
            let symbol = interner.intern(spelling);
            self.locale_words.math_word_by_key.insert(key, symbol);
        }
    }

    /// The interned reader spelling of a canonical math word key.
    #[must_use]
    pub(crate) fn math_word_symbol(&self, key: &str) -> Option<LexSymbol> {
        self.locale_words.math_word_by_key.get(key).copied()
    }

    /// Record the reader spelling(s) of the contextual `siste` (`stop`) keyword.
    ///
    /// With no pack, or when the pack lacks a `siste` row, falls back to the
    /// canonical Latin spelling `siste`. Replaces any previous set.
    pub fn load_siste_word_spelling(
        &mut self,
        pack: Option<&LocalePack>,
        interner: &mut radix_lexer::Interner,
    ) {
        self.locale_words.siste_word_symbols.clear();
        if let Some(binding) = pack.and_then(|p| p.keywords.get("siste")) {
            self.locale_words
                .siste_word_symbols
                .insert(interner.intern(&binding.canonical));
            for alias in &binding.aliases {
                self.locale_words
                    .siste_word_symbols
                    .insert(interner.intern(alias));
            }
        } else {
            self.locale_words
                .siste_word_symbols
                .insert(interner.intern("siste"));
        }
    }

    /// Whether `sym` matches the active reader pack's contextual `siste` (`stop`) word.
    #[must_use]
    pub(crate) fn is_siste_word(&self, sym: LexSymbol) -> bool {
        self.locale_words.siste_word_symbols.contains(&sym)
    }

    /// Record `@ commune` fields for a union definition.
    ///
    /// Replaces the whole row, retaining caller order. IDs and field types must use this analysis's
    /// arenas; this setter does not check parent kind, duplicate names, or field types.
    pub fn register_commune_fields(&mut self, enum_def: DefId, fields: Vec<CommuneField>) {
        self.declarations.commune_fields.insert(enum_def, fields);
    }

    /// Commune fields declared on `enum_def`, empty when the union has no region.
    ///
    /// An unknown definition also gives an empty slice; absence is not distinguished from an empty
    /// row.
    #[must_use]
    pub fn commune_fields(&self, enum_def: DefId) -> &[CommuneField] {
        self.declarations
            .commune_fields
            .get(&enum_def)
            .map_or(&[], Vec::as_slice)
    }

    /// Lookup one commune field by name.
    ///
    /// Returns a copied descriptor for the first matching name, or `None` for absent rows/members.
    /// Duplicate field names are not rejected by storage; callers validate declarations before
    /// recording.
    #[must_use]
    pub fn commune_field(&self, enum_def: DefId, name: LexSymbol) -> Option<CommuneField> {
        self.commune_fields(enum_def)
            .iter()
            .copied()
            .find(|field| field.name == name)
    }

    /// Enroll one compiler-shipped builtin row in the coherence registry.
    ///
    /// Builtin rows occupy the global scope, are visible from every scope, and
    /// reject any later user row for the same ordered pair. Registering the
    /// same builtin pair twice is a duplicate conflict carrying both spans.
    ///
    /// Seed builtins before user enrollment. This method checks only for another builtin row; it
    /// does not reject an earlier user row. Pair concreteness and arena coherence are caller
    /// duties.
    ///
    /// # Errors
    ///
    /// Returns [`ConversionRowConflict::Duplicate`] when a builtin row for the pair is already
    /// enrolled. No row is appended on conflict.
    pub fn register_builtin_conversion(
        &mut self,
        pair: ConversionPair,
        span: Span,
    ) -> Result<(), ConversionRowConflict> {
        let rows = self.declarations.conversion_rows.entry(pair).or_default();
        if let Some(previous) = rows.iter().find(|row| row.builtin) {
            return Err(ConversionRowConflict::Duplicate {
                first_span: previous.span,
                second_span: span,
            });
        }
        rows.push(ConversionRow {
            pair,
            fn_def_id: None,
            span,
            scope: ScopeId(0),
            builtin: true,
        });
        Ok(())
    }

    /// Enroll one user row in the coherence registry, in the current scope.
    ///
    /// Fails closed when the pair is already enrolled in the same scope
    /// (duplicate, both spans) or owned by a builtin row in any scope
    /// (non-shadowing, builtin + user spans). At most one row per pair per
    /// scope.
    ///
    /// Outer-scope user rows may be shadowed. This method enforces only registry conflicts: the
    /// caller validates concrete types, callable signature, purity, non-self conversion, and
    /// ownership. Successful enrollment does not create a symbol or lexical binding.
    ///
    /// # Errors
    ///
    /// Returns [`ConversionRowConflict::BuiltinShadow`] when a builtin row owns the pair, or
    /// [`ConversionRowConflict::Duplicate`] when the current scope already holds a row for it.
    /// On conflict no row is appended and no diagnostic is emitted.
    pub fn register_user_conversion(
        &mut self,
        pair: ConversionPair,
        fn_def_id: DefId,
        span: Span,
    ) -> Result<(), ConversionRowConflict> {
        let scope = self.lexical.current_scope_id();
        let rows = self.declarations.conversion_rows.entry(pair).or_default();
        if let Some(builtin) = rows.iter().find(|row| row.builtin) {
            return Err(ConversionRowConflict::BuiltinShadow {
                builtin_span: builtin.span,
                user_span: span,
            });
        }
        if let Some(previous) = rows.iter().find(|row| row.scope == scope) {
            return Err(ConversionRowConflict::Duplicate {
                first_span: previous.span,
                second_span: span,
            });
        }
        rows.push(ConversionRow {
            pair,
            fn_def_id: Some(fn_def_id),
            span,
            scope,
            builtin: false,
        });
        Ok(())
    }

    /// Direct, scope-aware row lookup for one ordered pair.
    ///
    /// Walks the current scope chain toward global and returns the first row
    /// enrolled in a visible scope. Lookup is direct only — no transitive
    /// composition; a miss is a miss.
    #[must_use]
    pub fn conversion_row_for(&self, source: TypeId, destination: TypeId) -> Option<ConversionRow> {
        let pair = ConversionPair::new(source, destination);
        let rows = self.declarations.conversion_rows.get(&pair)?;
        let mut scope = Some(self.lexical.current_scope_id());
        while let Some(scope_id) = scope {
            if let Some(row) = rows.iter().find(|row| row.scope == scope_id) {
                return Some(*row);
            }
            scope = self.lexical.parent_of(scope_id);
        }
        None
    }

    /// All enrolled rows for one ordered pair, builtin and user alike.
    ///
    /// Returns an empty slice for an absent pair, otherwise enrollment order for that pair.
    /// Includes rows from non-visible/exited scopes; no lexical selection is performed.
    #[must_use]
    pub fn conversion_rows_for(&self, pair: ConversionPair) -> &[ConversionRow] {
        self.declarations
            .conversion_rows
            .get(&pair)
            .map_or(&[], Vec::as_slice)
    }

    /// Every enrolled row, including rows in scopes that are no longer current.
    ///
    /// Order is unspecified across pairs because the registry is a hash map; rows for each pair
    /// retain enrollment order. This deliberately ignores visibility, unlike
    /// [`Self::conversion_row_for`]. Consumers that flatten the registry must establish that
    /// enrollment was global or otherwise select the appropriate scope themselves.
    pub fn conversion_rows(&self) -> impl Iterator<Item = ConversionRow> + '_ {
        self.declarations
            .conversion_rows
            .values()
            .flatten()
            .copied()
    }

    /// Record a nominal type definition as imported (foreign to this unit).
    #[cfg(test)]
    pub(crate) fn note_imported_type_def(&mut self, def_id: DefId) {
        self.imported_nominals.note_foreign_def(def_id);
    }

    /// Whether a nominal type definition arrived from an imported file
    /// interface (foreign to this compilation unit).
    #[must_use]
    pub fn type_def_is_foreign(&self, def_id: DefId) -> bool {
        self.imported_nominals.is_foreign_def(def_id)
    }

    /// Named-helper suggestion for a pair with no visible row.
    ///
    /// Direct lookup is the only selection mechanism, but a pair enrolled in a
    /// non-visible scope still names a callable the author can select
    /// explicitly. Returns the function's declared name symbol when such a
    /// row exists; the caller renders it through its interner.
    ///
    /// Does not require the row to be invisible or the pair lookup to have failed. Takes the first
    /// user callable in pair enrollment order, then looks up its symbol; if that symbol is missing,
    /// returns `None` without searching later rows. Builtin-only and absent pairs return `None`.
    #[must_use]
    pub fn conversion_name_suggestion(
        &self,
        source: TypeId,
        destination: TypeId,
    ) -> Option<LexSymbol> {
        let pair = ConversionPair::new(source, destination);
        self.declarations
            .conversion_rows
            .get(&pair)?
            .iter()
            .find_map(|row| row.fn_def_id)
            .and_then(|def_id| self.symbols.get(&def_id))
            .map(|symbol| symbol.name)
    }

    /// Consumer-side imported enum declarations with their variant metadata.
    /// Enums install as `Type` exports; the variant metadata lives in the
    /// resolver's `imported_enum_variants` table keyed by the consumer enum
    /// `DefId`.
    ///
    /// Returns owned `(enum_def, enum_type, variants)` rows in unspecified export order; aliases
    /// can repeat the same enum. Variant order is declaration order and includes unresolved payload
    /// rows. An empty result also occurs after artifact restoration, which does not restore the
    /// variant table.
    #[must_use]
    pub fn imported_file_enums(&self) -> Vec<(DefId, TypeId, Vec<ImportedEnumVariant>)> {
        self.imported_interfaces
            .file_interfaces
            .values()
            .flat_map(|interface| interface.exports.values())
            .filter_map(|export| match export {
                ImportedFileExport::Type(ty) => {
                    let def_id = ty.def_id?;
                    let variants = self.imported_interfaces.enum_variants.get(&def_id)?;
                    Some((def_id, ty.ty, variants.clone()))
                }
                ImportedFileExport::Function(..) | ImportedFileExport::Struct(_) => None,
            })
            .collect()
    }

    /// Resolve a namespace enum-variant value reference (`module.VARIANT`):
    /// returns the consumer variant `DefId` and the variant's value type
    /// (`Type::Enum(consumer enum def)`). Only variants of enums exported by
    /// the namespace resolve; consts/type exports keep their existing paths.
    ///
    /// A variant flagged `payload_unresolved` is excluded, matching
    /// [`Resolver::variant_child`]: its payload identity is unknown to this
    /// consumer, so a value-position reference must fail closed rather than
    /// name a variant the consumer cannot build.
    ///
    /// A member declared by more than one exported enum is ambiguous and
    /// resolves to `None`; the qualified form (`module.Enum.member`, see
    /// [`Resolver::namespace_file_type_variant`]) names the intended enum.
    ///
    /// Does not apply declaration-tier or source-spelling policy to enum exports. Accessibility
    /// must already be established; `None` also covers unknown namespaces or absent variant names.
    #[must_use]
    pub fn namespace_file_variant(
        &self,
        namespace: LexSymbol,
        member: LexSymbol,
    ) -> Option<(DefId, TypeId)> {
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
        let mut found: Option<(DefId, TypeId)> = None;
        for export in interface.exports.values() {
            let ImportedFileExport::Type(ty) = export else {
                continue;
            };
            // Aliases and other non-enum type exports carry no variant table;
            // they must not end the scan before the namespace's enums.
            let Some(variants) = ty
                .def_id
                .and_then(|enum_def| self.imported_interfaces.enum_variants.get(&enum_def))
            else {
                continue;
            };
            let Some(variant) = variants
                .iter()
                .find(|variant| variant.name == member && !variant.payload_unresolved)
            else {
                continue;
            };
            match found {
                // The same variant under a second export key is not a clash.
                Some((def_id, _)) if def_id == variant.def_id => {}
                // Two enums declare `member`: fail closed rather than let
                // export-table order pick one. `module.Enum.member` names it.
                Some(_) => return None,
                None => found = Some((variant.def_id, ty.ty)),
            }
        }
        found
    }

    /// Resolve a namespace type-member variant value reference
    /// (`module.Type.VARIANT`): the type named by the second segment must be
    /// a type export of the namespace and the terminal segment one of that
    /// type's declared variants. Returns the consumer variant
    /// `DefId` and the variant's value type (`Type::Enum(consumer type
    /// def)`), mirroring [`Resolver::namespace_file_variant`] for the
    /// single-segment form. Enums and unions both install as `Type` exports
    /// carrying variant metadata, so the two declarations share this path.
    /// As in [`Resolver::namespace_file_variant`], a variant flagged
    /// `payload_unresolved` is excluded.
    ///
    /// `None` covers missing namespaces/types, unaccepted source spellings, missing variant
    /// metadata, and unresolved payloads. This query does not separately enforce import-tier
    /// visibility.
    #[must_use]
    pub fn namespace_file_type_variant(
        &self,
        namespace: LexSymbol,
        type_name: LexSymbol,
        variant_name: LexSymbol,
    ) -> Option<(DefId, TypeId)> {
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
        let type_key = Self::file_interface_export_key(interface, type_name)?;
        let ImportedFileExport::Type(ty) = interface.exports.get(&type_key)? else {
            return None;
        };
        let type_def = ty.def_id?;
        let variants = self.imported_interfaces.enum_variants.get(&type_def)?;
        let variant = variants
            .iter()
            .find(|variant| variant.name == variant_name && !variant.payload_unresolved)?;
        Some((variant.def_id, ty.ty))
    }

    /// Resolve the terminal segment of a variant path against a qualified
    /// imported parent (`a.A.X`, or a deeper module-qualified path).
    ///
    /// The first segment must name an installed module namespace binding and
    /// every middle segment must be a module-kind binding; the penultimate
    /// segment must name a type export of that namespace. When that type
    /// export carries variant metadata, the terminal segment resolves against
    /// it alone: a declared variant binds directly, anything else is a hard
    /// [`QualifiedVariantPathLookup::UnknownVariant`] — never a bare-table
    /// fallback through another union. Paths that do not name a qualified
    /// imported parent at all return
    /// [`QualifiedVariantPathLookup::NotQualified`] so callers keep the
    /// legacy single-segment policy.
    ///
    /// Middle prefix segments are checked as ordinary lexical module bindings; lookup still uses
    /// the first segment's installed interface rather than descending through nested namespaces.
    /// Empty and shorter-than-three-segment paths return `NotQualified`; no diagnostic is emitted.
    #[must_use]
    pub fn qualified_variant_path(&self, path: &[LexSymbol]) -> QualifiedVariantPathLookup {
        let Some((&variant_name, init)) = path.split_last() else {
            return QualifiedVariantPathLookup::NotQualified;
        };
        let Some((&type_name, prefix)) = init.split_last() else {
            return QualifiedVariantPathLookup::NotQualified;
        };
        let Some(&namespace) = prefix.first() else {
            return QualifiedVariantPathLookup::NotQualified;
        };
        for segment in &prefix[1..] {
            let Some(def_id) = self.lookup(*segment) else {
                return QualifiedVariantPathLookup::NotQualified;
            };
            if !matches!(
                self.get_symbol(def_id).map(|symbol| symbol.kind),
                Some(SymbolKind::Module)
            ) {
                return QualifiedVariantPathLookup::NotQualified;
            }
        }
        let Some(namespace_def) = self.lookup(namespace) else {
            return QualifiedVariantPathLookup::NotQualified;
        };
        if !matches!(
            self.get_symbol(namespace_def).map(|symbol| symbol.kind),
            Some(SymbolKind::Module)
        ) {
            return QualifiedVariantPathLookup::NotQualified;
        }
        let Some(type_def) = self.namespace_file_type_def(namespace, type_name) else {
            return QualifiedVariantPathLookup::NotQualified;
        };
        if !self.imported_nominal_has_variants(type_def) {
            return QualifiedVariantPathLookup::NotQualified;
        }
        match self.namespace_file_type_variant(namespace, type_name, variant_name) {
            Some((def_id, _)) => QualifiedVariantPathLookup::Variant(def_id),
            None => QualifiedVariantPathLookup::UnknownVariant,
        }
    }

    /// Return the consumer `DefId` of an imported file namespace type member
    /// (`module.Type`). Type aliases, structs, enums, and unions all install
    /// as `Type`/`Struct` exports.
    ///
    /// Returns `None` for unknown members, functions, and live aliases/consts without a nominal
    /// identity. Interface nominals can return a definition too. Does not apply import-tier policy.
    #[must_use]
    pub fn namespace_file_type_def(
        &self,
        namespace: LexSymbol,
        type_name: LexSymbol,
    ) -> Option<DefId> {
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
        let type_key = Self::file_interface_export_key(interface, type_name)?;
        let export = interface.exports.get(&type_key)?;
        match export {
            ImportedFileExport::Type(ty) => ty.def_id,
            ImportedFileExport::Struct(strukt) => Some(strukt.def_id),
            ImportedFileExport::Function(..) => None,
        }
    }

    /// Consumer-local `DefId` of an imported struct (genus) export, `None` for
    /// every other export kind. A `module.Tab.Z` static read names the genus
    /// through this definition.
    ///
    /// Missing namespaces, unaccepted source spellings, and absent members also return `None`.
    /// This retrieves an identity without applying declaration-tier visibility checks.
    #[must_use]
    pub fn namespace_file_struct_def(
        &self,
        namespace: LexSymbol,
        type_name: LexSymbol,
    ) -> Option<DefId> {
        let interface = self.imported_interfaces.file_interfaces.get(&namespace)?;
        let type_key = Self::file_interface_export_key(interface, type_name)?;
        match interface.exports.get(&type_key)? {
            ImportedFileExport::Struct(strukt) => Some(strukt.def_id),
            ImportedFileExport::Type(_) | ImportedFileExport::Function(..) => None,
        }
    }

    /// Whether an imported nominal `DefId` carries variant metadata
    /// (enum/union exports). Struct exports and aliases return `false`.
    #[must_use]
    pub fn imported_nominal_has_variants(&self, def_id: DefId) -> bool {
        self.imported_interfaces.enum_variants.contains_key(&def_id)
    }

    /// List consumer-visible export keys that carry a nominal definition in this namespace.
    ///
    /// Includes structs and nominal type exports, but not live aliases or consts lacking a
    /// definition. An absent namespace gives an empty list; order is unspecified and aliases are
    /// not deduplicated.
    #[must_use]
    pub fn imported_file_type_exports(&self, namespace: LexSymbol) -> Vec<ImportedFileTypeExport> {
        self.imported_interfaces
            .file_interfaces
            .get(&namespace)
            .into_iter()
            .flat_map(|interface| interface.exports.iter())
            .filter_map(|(member, export)| match export {
                ImportedFileExport::Struct(strukt) => Some(ImportedFileTypeExport {
                    member: *member,
                    def_id: strukt.def_id,
                }),
                ImportedFileExport::Type(ty) => Some(ImportedFileTypeExport {
                    member: *member,
                    def_id: ty.def_id?,
                }),
                ImportedFileExport::Function(..) => None,
            })
            .collect()
    }

    /// Imported genus/contract methods that declare a `⇥` channel, each paired
    /// with the consumer `DefId` of the nominal that owns it.
    ///
    /// A call on an imported receiver resolves its channel here because the
    /// importing module's own function facts do not cover the callee. Absent
    /// namespaces or methods contribute nothing; order is unspecified.
    #[must_use]
    pub fn imported_file_failable_methods(&self) -> Vec<(DefId, LexSymbol)> {
        self.imported_interfaces
            .file_interfaces
            .values()
            .flat_map(|interface| interface.exports.values())
            .filter_map(|export| match export {
                ImportedFileExport::Struct(strukt) => {
                    Some((strukt.def_id, strukt.methods.as_slice()))
                }
                ImportedFileExport::Type(ty) => {
                    ty.def_id.map(|def_id| (def_id, ty.methods.as_slice()))
                }
                ImportedFileExport::Function(..) => None,
            })
            .flat_map(|(def_id, methods)| {
                methods
                    .iter()
                    .filter(|method| method.sig.err.is_some())
                    .map(move |method| (def_id, method.name))
            })
            .collect()
    }

    /// Interned binding for an installed file interface, looked up by name
    /// without requiring a mutable interner.
    ///
    /// Transitive library leaves are installed on the consumer during
    /// `set_file_interfaces_from_snapshots` (so signatures can name them) but
    /// have no HIR import binding. Emit walks this to register those `DefIds`.
    ///
    /// Returns `None` for no exact namespace text match. The supplied interner must be the one used
    /// at installation; finding a namespace does not prove that a lexical module binding exists.
    #[must_use]
    pub fn file_interface_namespace(
        &self,
        name: &str,
        interner: &radix_lexer::Interner,
    ) -> Option<LexSymbol> {
        self.imported_interfaces
            .file_interfaces
            .keys()
            .copied()
            .find(|sym| interner.resolve(*sym) == name)
    }

    /// Every installed file-interface namespace, including transitive library
    /// leaves that have no consumer HIR import binding.
    ///
    /// Iteration order is unspecified; each namespace key occurs once regardless of its export
    /// count.
    pub fn file_interface_namespaces(&self) -> impl Iterator<Item = LexSymbol> + '_ {
        self.imported_interfaces.file_interfaces.keys().copied()
    }

    /// Canonical `FileInterface` export name for a consumer-locale surface.
    ///
    /// Target backends write this name. The library module is emitted from
    /// native source, so `Visus` must become `View`.
    ///
    /// Returns the supplied surface unchanged when the namespace or reverse projection is absent.
    /// Only the primary projected surface is reverse-indexed; this does not validate the spelling.
    #[must_use]
    pub fn imported_export_canonical_name(
        &self,
        namespace: LexSymbol,
        surface: LexSymbol,
    ) -> LexSymbol {
        let Some(interface) = self.imported_interfaces.file_interfaces.get(&namespace) else {
            return surface;
        };
        if let Some((canonical, _)) = interface.deprecated_exports.get(&surface) {
            return *canonical;
        }
        interface
            .canonical_exports
            .iter()
            .find_map(|(canonical, projected)| (*projected == surface).then_some(*canonical))
            .unwrap_or(surface)
    }

    /// Return deprecation metadata if `surface` is a deprecated library-member spelling in `namespace`.
    #[must_use]
    pub fn imported_export_deprecation(
        &self,
        namespace: LexSymbol,
        surface: LexSymbol,
    ) -> Option<&DeprecatedSurfaceInfo> {
        self.imported_interfaces
            .file_interfaces
            .get(&namespace)?
            .deprecated_exports
            .get(&surface)
            .map(|(_, info)| info)
    }

    /// Consumer-locale surface for a canonical `FileInterface` export name.
    ///
    /// Package-MIR linking uses the library's native (canonical) name for call targets but may
    /// need the consumer interface's surface key to find the corresponding installed export.
    /// HIR member lowering normally canonicalizes the source spelling before typechecking.
    ///
    /// Returns the canonical input unchanged when the namespace/projection is absent. The result
    /// is the primary installed surface where a projection exists, not all accepted aliases.
    #[must_use]
    pub fn imported_export_surface_name(
        &self,
        namespace: LexSymbol,
        canonical: LexSymbol,
    ) -> LexSymbol {
        self.imported_interfaces
            .file_interfaces
            .get(&namespace)
            .and_then(|interface| interface.canonical_exports.get(&canonical).copied())
            .unwrap_or(canonical)
    }

    /// Recover the canonical imported method identity for a consumer-locale
    /// spelling and receiver definition.
    ///
    /// Matches either the method's primary surface or its canonical name. `None` means no installed
    /// method on this receiver matched; this performs no visibility/availability check.
    #[must_use]
    pub fn imported_method_canonical_name(
        &self,
        def_id: DefId,
        surface_name: LexSymbol,
    ) -> Option<LexSymbol> {
        self.imported_interfaces
            .file_interfaces
            .values()
            .flat_map(|interface| interface.exports.values())
            .find_map(|export| {
                let (export_def_id, methods) = match export {
                    ImportedFileExport::Type(ty) => (ty.def_id?, &ty.methods),
                    ImportedFileExport::Struct(strukt) => (strukt.def_id, &strukt.methods),
                    ImportedFileExport::Function(..) => return None,
                };
                (export_def_id == def_id)
                    .then(|| {
                        methods
                            .iter()
                            .find(|method| {
                                method.surface_name == surface_name
                                    || method.name == surface_name
                                    || method
                                        .deprecated_surfaces
                                        .iter()
                                        .any(|(sym, _)| *sym == surface_name)
                            })
                            .map(|method| method.name)
                    })
                    .flatten()
            })
    }

    /// Return deprecation metadata if `surface_name` is a deprecated method spelling on `def_id`.
    #[must_use]
    pub fn imported_method_deprecation(
        &self,
        def_id: DefId,
        surface_name: LexSymbol,
    ) -> Option<&DeprecatedSurfaceInfo> {
        self.imported_interfaces
            .file_interfaces
            .values()
            .flat_map(|interface| interface.exports.values())
            .find_map(|export| {
                let (export_def_id, methods) = match export {
                    ImportedFileExport::Type(ty) => (ty.def_id?, &ty.methods),
                    ImportedFileExport::Struct(strukt) => (strukt.def_id, &strukt.methods),
                    ImportedFileExport::Function(..) => return None,
                };
                (export_def_id == def_id)
                    .then(|| {
                        methods.iter().find_map(|method| {
                            method
                                .deprecated_surfaces
                                .iter()
                                .find_map(|(sym, info)| (*sym == surface_name).then_some(info))
                        })
                    })
                    .flatten()
            })
    }

    /// Mark a namespace binding as used from type or value namespace syntax.
    ///
    /// Idempotently records the supplied key without checking interface or lexical binding
    /// existence. Marks survive lexical scope exit and are included in snapshots.
    pub fn mark_namespace_used(&mut self, namespace: LexSymbol) {
        self.namespaces.used.insert(namespace);
    }

    /// Return whether a namespace binding was referenced outside the import declaration.
    ///
    /// False means no mark was recorded; this method does not inspect syntax or infer usage itself.
    #[must_use]
    pub fn namespace_used(&self, namespace: LexSymbol) -> bool {
        self.namespaces.used.contains(&namespace)
    }

    /// Bind an existing definition and cached category under a name in the current frame.
    ///
    /// The caller must separately register matching symbol metadata. Aliases may use a different
    /// name from that metadata; this method does not allocate an ID or update the symbol record.
    /// Success updates the nearest-name index and records enough undo state for scope exit.
    ///
    /// Functions and locals may replace a reader-pack type alias in the same frame, retaining
    /// the displaced alias for type lookup. A module binding may replace any type-kind entry in
    /// the same frame; that case does not retain the displaced type in `shadowed_types`.
    ///
    /// # Errors
    ///
    /// Returns `Err(name)` for a same-frame collision other than these exceptions, without
    /// changing the binding or nearest-name index. Shadowing an outer frame is allowed.
    pub fn bind_name_in_current_scope(
        &mut self,
        name: LexSymbol,
        def_id: DefId,
        kind: SymbolKind,
    ) -> Result<(), LexSymbol> {
        self.lexical.bind_name_in_current_scope(
            name,
            def_id,
            kind,
            &self.locale_words.pack_type_aliases,
        )
    }

    /// Return the reserved builtin `forma` genus id when registered.
    ///
    /// `None` means builtin registration has not recorded this identity.
    #[must_use]
    pub fn builtin_forma_def_id(&self) -> Option<DefId> {
        self.builtins.template().map(|entry| entry.def_id)
    }

    /// Return the builtin `forma.template` field symbol when registered.
    ///
    /// `None` means registration has not supplied the field; `Some` uses the analysis interner.
    #[must_use]
    pub fn builtin_forma_template_field(&self) -> Option<LexSymbol> {
        self.builtins.template().map(|entry| entry.template_field)
    }

    /// Return the builtin `forma.params` field symbol when registered.
    ///
    /// `None` means registration has not supplied the field; `Some` uses the analysis interner.
    #[must_use]
    pub fn builtin_forma_params_field(&self) -> Option<LexSymbol> {
        self.builtins.template().map(|entry| entry.params_field)
    }

    /// Record the builtin `forma` genus identity and field symbols during
    /// builtin registration. User code must not call this; it is owned by
    /// [`crate::builtins::template::register`].
    pub(crate) fn register_builtin_forma(
        &mut self,
        def_id: DefId,
        template_field: LexSymbol,
        params_field: LexSymbol,
    ) {
        self.builtins
            .register_template(def_id, template_field, params_field);
    }

    /// Return the registered builtin scrinium frame definition, or `None` before registration.
    #[must_use]
    pub fn builtin_scrinium_def_id(&self) -> Option<DefId> {
        self.builtins.envelope_def_id()
    }

    /// Return the registered builtin status enum definition, or `None` before registration.
    #[must_use]
    pub fn builtin_status_def_id(&self) -> Option<DefId> {
        self.builtins.status_def_id()
    }

    /// Return the registered builtin conversation definition, or `None` before registration.
    #[must_use]
    pub fn builtin_sermo_def_id(&self) -> Option<DefId> {
        self.builtins.conversation_def_id()
    }

    /// Return the registered builtin outgoing-frame definition, or `None` before registration.
    #[must_use]
    pub fn builtin_meus_def_id(&self) -> Option<DefId> {
        self.builtins.outbound_view_def_id()
    }

    /// Return the registered builtin incoming-frame definition, or `None` before registration.
    #[must_use]
    pub fn builtin_tuus_def_id(&self) -> Option<DefId> {
        self.builtins.inbound_view_def_id()
    }

    /// Whether `name` resolves to a user-declared, type-parameter, or selectively
    /// imported type binding rather than a compiler-injected builtin or locale-pack
    /// type alias.
    #[must_use]
    pub fn has_user_type_binding(&self, name: LexSymbol) -> bool {
        self.lookup_type(name)
            .is_some_and(|def_id| !def_id.is_builtin())
            || self.lookup_selective_import_type(name).is_some()
    }

    /// Map a portable builtin frame nominal to this resolver's definition id.
    ///
    /// Returns `None` when the frame types are not registered in this
    /// compilation, so a consumer that never uses frame syntax (and never
    /// imports `norma:db`) skips the export instead of binding it to an
    /// unrelated definition.
    #[must_use]
    pub fn builtin_nominal_def_id(&self, builtin: InterfaceBuiltinNominal) -> Option<DefId> {
        self.builtins.nominal_def_id(builtin)
    }

    /// Recognize a compiler-owned frame nominal by definition id when
    /// snapshotting an interface, so builtin frame declarations travel as
    /// portable builtin identities instead of carrying a provider module
    /// identity they do not have.
    ///
    /// Returns `None` if the ID is not registered as a frame nominal or the supplied nominal kind
    /// differs.
    #[must_use]
    pub fn builtin_nominal_for_def_id(
        &self,
        kind: InterfaceNominalKind,
        def_id: DefId,
    ) -> Option<InterfaceBuiltinNominal> {
        self.builtins.nominal_for_def_id(kind, def_id)
    }

    /// Builtin `trapped<R, T>` genus definition id.
    ///
    /// Returns `None` until registration; presence does not mean the program applied the genus.
    #[must_use]
    pub fn builtin_trapped_def_id(&self) -> Option<DefId> {
        self.builtins.trapped_def_id()
    }

    /// Whether the program applied the builtin `trapped<R, T>` genus: a
    /// `trapped<...>` type position, or a `capta` boundary (which applies it
    /// implicitly through its re-typed result). Drives HIR item injection.
    #[must_use]
    pub fn builtin_trapped_applied(&self) -> bool {
        self.builtins.trapped_applied()
    }

    /// Record the builtin `trapped` genus definition id at registration.
    pub(crate) fn register_builtin_trapped_def_id(&mut self, def_id: DefId) {
        self.builtins.register_trapped(def_id);
    }

    /// Record that the program applies the builtin `trapped<R, T>` genus.
    pub(crate) fn mark_builtin_trapped_applied(&mut self) {
        self.builtins.mark_trapped_applied();
    }

    /// Record the builtin scrinium identity and its declaration-ordered field symbols.
    ///
    /// Replaces any previous registration; symbols must belong to this analysis interner.
    pub(crate) fn register_builtin_scrinium(
        &mut self,
        def_id: DefId,
        field_symbols: Vec<LexSymbol>,
    ) {
        self.builtins.register_envelope(def_id, field_symbols);
    }

    /// Borrow registered scrinium field names in declaration order; empty before registration.
    pub(crate) fn builtin_scrinium_field_symbols(&self) -> &[LexSymbol] {
        self.builtins.envelope_field_symbols()
    }

    /// Record the builtin status enum identity, replacing any earlier registration.
    pub(crate) fn register_builtin_status(&mut self, def_id: DefId) {
        self.builtins.register_status(def_id);
    }

    /// Restore the validated conversation constructor from a portable HIR artifact.
    pub fn restore_artifact_conversation_constructor(&mut self, def_id: DefId) {
        self.register_builtin_sermo(def_id);
    }

    /// Record the builtin conversation nominal identity, replacing any earlier registration.
    pub(crate) fn register_builtin_sermo(&mut self, def_id: DefId) {
        self.builtins.register_conversation(def_id);
    }

    /// Record the builtin outgoing-frame nominal identity, replacing any earlier registration.
    pub(crate) fn register_builtin_meus(&mut self, def_id: DefId) {
        self.builtins.register_outbound_view(def_id);
    }

    /// Record the builtin incoming-frame nominal identity, replacing any earlier registration.
    pub(crate) fn register_builtin_tuus(&mut self, def_id: DefId) {
        self.builtins.register_inbound_view(def_id);
    }

    /// Link a registered status variant to its parent and append its name to declaration order.
    ///
    /// The symbol must already exist. Register each variant once to avoid duplicate index entries.
    pub(crate) fn register_builtin_status_variant(
        &mut self,
        enum_def_id: DefId,
        variant_def_id: DefId,
        variant_name: LexSymbol,
    ) {
        self.register_variant_parent(variant_def_id, enum_def_id);
        self.builtins
            .push_status_variant(variant_def_id, variant_name);
    }

    /// Clone ordered builtin status variants, or return an empty list for another parent.
    pub(crate) fn builtin_status_variants(&self, enum_def_id: DefId) -> Vec<(DefId, LexSymbol)> {
        self.builtins.status_variants(enum_def_id)
    }

    /// Record parent membership and index the variant name when symbol metadata already exists.
    ///
    /// Call once per variant after storing its symbol. Repeated calls append duplicate bare-name
    /// candidates; changing the parent does not remove old index entries.
    pub(crate) fn register_variant_parent(&mut self, variant_def_id: DefId, enum_def_id: DefId) {
        let symbol_name = self.symbols.get(&variant_def_id).map(|symbol| symbol.name);
        self.variants
            .register_parent(variant_def_id, enum_def_id, symbol_name);
    }

    /// Register a variant under its parent union/enum identity.
    ///
    /// Variant identity is scoped by the parent (`parent::variant`): the symbol
    /// record is stored in the resolver symbol table and linked through
    /// `Self::register_variant_parent`, but the bare name is NOT entered into
    /// any scope frame. Two unions in one module may therefore declare the same
    /// variant name without colliding. Same-parent duplicates still fail
    /// (per-union uniqueness), which keeps SEM005 at the collection site.
    ///
    /// Returns `None` when the parent already owns a variant with this name.
    ///
    /// The caller supplies an existing parent in this analysis; parent kind and existence are not
    /// validated here. A new symbol is immutable and initially untyped (`ty == None`). The returned
    /// identity comes from `fresh_def_id`, with the same allocation limits.
    pub fn define_variant(
        &mut self,
        parent_def_id: DefId,
        name: LexSymbol,
        span: Span,
    ) -> Option<DefId> {
        if self.variant_child(parent_def_id, name).is_some() {
            return None;
        }
        let def_id = self.fresh_def_id();
        self.insert_variant(def_id, parent_def_id, name, span);
        Some(def_id)
    }

    /// Register a compiler-injected builtin variant under its parent identity.
    ///
    /// Same symbol and per-union bookkeeping as [`Self::define_variant`], but
    /// the identity comes from the builtin low range
    /// ([`Self::fresh_builtin_def_id`]), so builtin registration never burns a
    /// user id and user declarations keep starting at [`USER_DEF_ID_BASE`].
    ///
    /// Returns `None` when the parent already owns a variant with this name.
    ///
    /// The caller must provide a valid parent and stay within the builtin allocation band.
    /// Successful insertion creates an immutable, initially untyped symbol without a lexical name
    /// binding.
    pub fn define_builtin_variant(
        &mut self,
        parent_def_id: DefId,
        name: LexSymbol,
        span: Span,
    ) -> Option<DefId> {
        if self.variant_child(parent_def_id, name).is_some() {
            return None;
        }
        let def_id = self.fresh_builtin_def_id();
        self.insert_variant(def_id, parent_def_id, name, span);
        Some(def_id)
    }

    /// Insert one variant row. The caller owns identity allocation so the user
    /// and builtin counters stay disjoint.
    fn insert_variant(&mut self, def_id: DefId, parent_def_id: DefId, name: LexSymbol, span: Span) {
        self.symbols.insert(
            def_id,
            Symbol {
                def_id,
                name,
                kind: SymbolKind::Variant,
                ty: None,
                mutable: false,
                span,
            },
        );
        self.variants.insert_links(def_id, parent_def_id, name);
    }

    /// Find one declared variant under a specific enum/union definition.
    ///
    /// Returns `None` for an unknown parent/name or an imported variant with unresolved payload.
    /// Imported membership comes from the remapped payload table, not just the parent-name index;
    /// local and builtin variants use the parent-name index.
    #[must_use]
    pub fn variant_child(&self, enum_def_id: DefId, variant_name: LexSymbol) -> Option<DefId> {
        // Imported enums' variant membership is the `imported_enum_variants`
        // table, not the parent link: a variant whose payload cannot be
        // remapped stays in the table (the commune projection arms it from the
        // row) but is flagged `payload_unresolved` and must not resolve as a
        // member here — the package-MIR merge depends on that exclusion to
        // fail closed on the unknown payload identity.
        if let Some(variants) = self.imported_interfaces.enum_variants.get(&enum_def_id) {
            return variants
                .iter()
                .find(|variant| variant.name == variant_name && !variant.payload_unresolved)
                .map(|variant| variant.def_id);
        }
        self.variants.child_of(enum_def_id, variant_name)
    }

    /// Prefer user declarations over compiler-installed parents, then imported ones.
    ///
    /// A parent absent from the imported-enum table counts as local, including builtin parents.
    /// Among local parents, a user (ordinary-band) union outranks a builtin-range one, so a
    /// prelude union whose variant shares a spelling with a user union never makes the user's
    /// bare use ambiguous — the same promise the import precedence makes for imports. If any
    /// user-local candidate exists, builtin-local and imported candidates do not contribute to
    /// ambiguity. Otherwise imported candidates outrank builtin-local ones: one import
    /// defines the spelling as a single identity and two imports sharing it are ambiguous
    /// among themselves, with builtin-local (prelude) parents excluded from that count, so
    /// a prelude family never rebinds an imported spelling. Builtin-local candidates are
    /// considered only when no import defines the spelling. Under the
    /// once-per-variant registration invariant, each candidate represents one defining union:
    /// zero is a miss, one is a single identity, and more than one is ambiguity.
    ///
    /// This does not filter by lexical scope or imported `payload_unresolved` flags. Callers
    /// resolve ordinary names through [`Self::lookup`] first so values and other ordinary
    /// bindings can shadow variants; qualified membership/payload admission is a separate query.
    #[must_use]
    pub fn lookup_variant_bare(&self, name: LexSymbol) -> BareVariantLookup {
        self.variants
            .lookup_bare(name, &self.symbols, &self.imported_interfaces.enum_variants)
    }

    /// Variant lists for exhaustiveness checks on imported enums and the builtin status enum.
    ///
    /// These parents have no source-local HIR enum item for the checker to inspect. Imported
    /// variants with unresolved payloads are excluded, matching [`Self::variant_child`]; this is
    /// the remapped subset, not a claim that every producer variant was imported successfully.
    /// This method only supplies membership lists and does not synthesize fallback match arms.
    ///
    /// Outer order is unspecified; each inner variant list retains declaration order and can be
    /// empty.
    #[must_use]
    pub fn non_local_enum_variants(&self) -> Vec<(DefId, Vec<DefId>)> {
        let mut lists: Vec<(DefId, Vec<DefId>)> = self
            .imported_interfaces
            .enum_variants
            .iter()
            .map(|(&enum_def, variants)| {
                let nameable = variants
                    .iter()
                    .filter(|variant| !variant.payload_unresolved)
                    .map(|variant| variant.def_id);
                (enum_def, nameable.collect())
            })
            .collect();
        if let Some(status_entry) = self.builtins.status_variant_def_ids() {
            lists.push(status_entry);
        }
        lists
    }

    /// Every variant → parent-enum definition pair known to this resolver
    /// (local enums and imported enum variants). Used by the package-MIR
    /// merge to remap a source unit's variant definitions to the consumer
    /// analysis's identities.
    ///
    /// Order is unspecified. Includes registered builtin and unresolved imported variant parent
    /// links; this enumeration does not establish that each variant is currently nameable.
    #[must_use]
    pub fn variant_parents_all(&self) -> Vec<(DefId, DefId)> {
        self.variants.all_parents()
    }

    /// Return the parent enum/union definition identity for `variant_def_id`, if registered.
    #[must_use]
    pub fn variant_parent(&self, variant_def_id: DefId) -> Option<DefId> {
        self.variants.parent_of(variant_def_id)
    }

    /// Keep the identity map and first-registration-order mirror coherent on insert or update.
    pub(crate) fn register_gpu_builtin(
        &mut self,
        def_id: DefId,
        builtin: radix_types::MirKernelBuiltin,
    ) {
        self.builtins.register_gpu(def_id, builtin);
    }

    /// Return the registered kernel intrinsic for this definition, or `None` if unregistered.
    ///
    /// This is identity lookup, not proof that the selected target can execute the intrinsic.
    #[must_use]
    pub fn gpu_builtin(&self, def_id: DefId) -> Option<radix_types::MirKernelBuiltin> {
        self.builtins.gpu(def_id)
    }

    /// Borrow all registered kernel intrinsic bindings in first-registration order.
    ///
    /// Re-registering a definition updates its existing slot; an empty slice means none were
    /// installed. The slice and the identity lookup describe the same registrations.
    #[must_use]
    pub fn gpu_builtins(&self) -> &[(DefId, radix_types::MirKernelBuiltin)] {
        self.builtins.gpu_slice()
    }

    /// Allocate a fresh definition identity for a user declaration.
    ///
    /// User ids start at [`USER_DEF_ID_BASE`] so builtin registration cannot
    /// shift them. Allocation is separate from [`Self::define`] so passes can
    /// prepare symbol records before inserting them into the current scope.
    ///
    /// Imported nominal/callback shells also use this counter. Freshness applies to normal
    /// allocation within this resolver, not to manually registered IDs or snapshot-restored state.
    /// The caller must stay below `radix_types::HIR_SYNTHETIC_DEF_ID_BASE`; the counter has no
    /// band-exhaustion check.
    ///
    /// # Panics
    ///
    /// Panics on `u32` counter overflow when overflow checks are enabled; otherwise it wraps.
    pub fn fresh_def_id(&mut self) -> DefId {
        self.ids.fresh_user()
    }

    /// Allocate a fresh definition identity for a compiler-injected builtin.
    ///
    /// Builtin ids occupy the low range below [`USER_DEF_ID_BASE`] and are
    /// assigned sequentially during builtin registration.
    ///
    /// Does not install a symbol or binding. The caller must stop before reaching
    /// `USER_DEF_ID_BASE`; there is no guard against crossing into the user band or colliding with
    /// manually installed IDs.
    ///
    /// # Panics
    ///
    /// Panics on `u32` counter overflow when overflow checks are enabled; otherwise it wraps.
    pub fn fresh_builtin_def_id(&mut self) -> DefId {
        self.ids.fresh_builtin()
    }

    /// Enter a fresh, empty child frame and make it current until [`Self::exit_scope`].
    ///
    /// Returns its stable arena index. Inherited bindings remain visible; `kind` affects control
    /// queries, not name visibility. No nesting grammar is checked. This is not a scope guard:
    /// callers must arrange a matching exit on every normal traversal path, including recovery.
    /// Exited frames are retained and never re-entered by this API.
    ///
    /// # Panics
    ///
    /// Panics if the total number of allocated frames exceeds `u32::MAX`, since the next index
    /// cannot be represented by [`ScopeId`]. Exited frames still count toward this limit.
    pub fn enter_scope(&mut self, kind: ScopeKind) -> ScopeId {
        self.lexical.enter_scope(kind)
    }

    /// Exit the current scope, staying at global if there is no parent.
    ///
    /// Replays binding undo records in reverse order and clears that frame's undo log. Frames,
    /// symbol metadata, and conversion rows remain allocated, but their bindings no longer affect
    /// the active lookup chain. Repeated exit at the global frame is a no-op.
    pub fn exit_scope(&mut self) {
        self.lexical.exit_scope();
    }

    /// Record an `apud` coordinate spelling introduced in the current lexical frame.
    pub(crate) fn record_apud_coordinate(&mut self, name: LexSymbol) {
        self.lexical.record_apud_coordinate(name);
    }

    /// Return `true` if `name` is an active `apud` coordinate owned by a strictly enclosing frame.
    #[must_use]
    pub(crate) fn is_enclosing_apud_coordinate(&self, name: LexSymbol) -> bool {
        self.lexical.is_enclosing_apud_coordinate(name)
    }

    /// Bind a symbol's name in the current frame and store its definition metadata.
    ///
    /// Uses [`Self::bind_name_in_current_scope`], including its same-frame type-spelling
    /// replacement exceptions. Outer-scope shadowing is allowed; warning policy belongs to
    /// callers. Supply a fresh or deliberately reused definition identity from this analysis:
    /// an existing metadata record with the same ID is overwritten without checking aliases.
    ///
    /// # Errors
    ///
    /// Returns `Err(symbol.name)` on a disallowed same-frame collision. Metadata is inserted
    /// only after binding succeeds, so a duplicate-name failure leaves both tables unchanged.
    pub fn define(&mut self, symbol: Symbol) -> Result<DefId, LexSymbol> {
        let def_id = symbol.def_id;
        self.bind_name_in_current_scope(symbol.name, def_id, symbol.kind)?;
        self.symbols.insert(def_id, symbol);
        Ok(def_id)
    }

    /// Register a compiler-managed symbol without binding its name in any scope.
    ///
    /// HIR lowering uses this for typed shader-stage locals whose lexical bindings live in the
    /// lowerer's own environment. Builtin status variants and snapshot-restored module symbols
    /// also use it: a metadata record alone must not claim a bare lexical name. Parent/variant
    /// indexes, when required, are installed separately by the caller.
    ///
    /// The supplied ID must belong to this analysis. An existing record with that ID is replaced;
    /// no nearest-name index, cached scope category, or allocation counter is updated. Unlike
    /// [`Self::define`], a same-name binding is never a collision. The returned ID remains
    /// queryable through `get_symbol` after the binding's original scope has been exited.
    pub fn register_unbound_symbol(&mut self, symbol: Symbol) -> DefId {
        let def_id = symbol.def_id;
        self.symbols.insert(def_id, symbol);
        def_id
    }

    /// Find the compiler-only console module, including on restored analyzed units.
    #[must_use]
    pub fn deprecated_io_console(&self, interner: &radix_lexer::Interner) -> Option<DefId> {
        let name = interner.lookup(crate::deprecated_io::CONSOLE_NAMESPACE)?;
        self.symbols.values().find_map(|symbol| {
            (symbol.name == name && symbol.kind == SymbolKind::Module).then_some(symbol.def_id)
        })
    }

    /// Find every compiler-only console module, including on restored analyzed units.
    /// The lowering may register an unbound module while an imported console interface
    /// also carries the canonical name, so callers must accept any of them.
    #[must_use]
    pub fn deprecated_io_console_defs(&self, interner: &radix_lexer::Interner) -> Vec<DefId> {
        let Some(name) = interner.lookup(crate::deprecated_io::CONSOLE_NAMESPACE) else {
            return Vec::new();
        };
        self.symbols
            .values()
            .filter(|symbol| symbol.name == name && symbol.kind == SymbolKind::Module)
            .map(|symbol| symbol.def_id)
            .collect()
    }

    /// Rename the reserved namespace in a throwaway source-emission view. This
    /// does not add a lexical binding or change the original resolver.
    pub fn rename_deprecated_io_console_for_emission(&mut self, def: DefId, alias: LexSymbol) {
        let Some(symbol) = self.symbols.get_mut(&def) else {
            return;
        };
        if let Some(interface) = self
            .imported_interfaces
            .file_interfaces
            .remove(&symbol.name)
        {
            self.imported_interfaces
                .file_interfaces
                .insert(alias, interface);
        }
        symbol.name = alias;
    }

    /// Look up the nearest visible definition for a source name.
    ///
    /// Returns `None` if no active binding has that spelling. This nearest-name query does not
    /// filter symbol kinds, inspect the variant-only namespace, or enforce declaration visibility.
    #[must_use]
    pub fn lookup(&self, name: LexSymbol) -> Option<DefId> {
        self.lexical.lookup(name)
    }

    /// Record that a builtin-claimed expression is shadowed by a value binding.
    ///
    /// Replaces any previous decision for the parsed node. Both the node and definition must belong
    /// to this analysis; scope exit does not remove the decision needed by HIR lowering.
    pub fn record_shadowed_builtin(&mut self, node: radix_syntax::NodeId, def_id: DefId) {
        self.side_tables.shadowed_builtins.insert(node, def_id);
    }

    /// Return the recorded value binding that shadows a builtin-claimed expression.
    ///
    /// `None` means no shadow decision was stored for this AST node; it does not independently
    /// establish that the node is a valid builtin use or that the recorded definition is typed.
    #[must_use]
    pub fn shadowed_builtin(&self, node: radix_syntax::NodeId) -> Option<DefId> {
        self.side_tables.shadowed_builtins.get(&node).copied()
    }

    /// Record per-position `iuncta` labels for a binding.
    ///
    /// Replaces the previous row. Vector order is tuple position; each `None` is an unlabeled slot.
    /// This metadata does not alter tuple type identity or validate vector length against a type.
    pub fn record_tuple_element_labels(&mut self, def_id: DefId, labels: Vec<Option<LexSymbol>>) {
        self.side_tables.tuple_element_labels.insert(def_id, labels);
    }

    /// Per-position `iuncta` labels for a binding, if an annotation was recorded.
    ///
    /// The outer `None` means no row was recorded; `Some(&[])` is a recorded zero-position tuple.
    /// Inner `None` entries denote unlabeled positions, not missing analysis for the whole binding.
    #[must_use]
    pub fn tuple_element_labels(&self, def_id: DefId) -> Option<&[Option<LexSymbol>]> {
        self.side_tables
            .tuple_element_labels
            .get(&def_id)
            .map(Vec::as_slice)
    }

    /// Record the closed-set member names a binding's annotation names.
    ///
    /// Replaces the row while preserving caller order and spellings. No membership validation or
    /// deduplication is performed; this is diagnostic context, not the semantic union type itself.
    pub fn record_subject_member_set(&mut self, def_id: DefId, members: Vec<String>) {
        self.side_tables.subject_member_sets.insert(def_id, members);
    }

    /// Closed-set member names recorded for a binding, if an annotation was seen.
    ///
    /// `None` means no row was recorded; an empty slice is a stored row with no member spellings.
    #[must_use]
    pub fn subject_member_set(&self, def_id: DefId) -> Option<&[String]> {
        self.side_tables
            .subject_member_sets
            .get(&def_id)
            .map(Vec::as_slice)
    }

    /// Return visible value-namespace names from the current lexical scope.
    ///
    /// Served from the nearest-name shadow: one entry per visible spelling,
    /// filtered to value kinds (type bindings that win a name are excluded). Missing symbol
    /// metadata also excludes a binding. Order is unspecified; variant-only names are not added.
    pub(crate) fn visible_value_names(&self) -> Vec<LexSymbol> {
        self.lexical.visible_value_names(&self.symbols)
    }

    /// Look up the nearest visible type-bearing definition for a source name.
    ///
    /// Type syntax is a distinct namespace from value syntax. A local value can
    /// shadow a value lookup without making `name { ... }` or `fixum name ...`
    /// stop referring to an outer genus, implendum, or alias in type position.
    ///
    /// Non-type entries do not stop the search. At each frame, a saved reader-pack alias is
    /// considered after the primary entry and before parent frames. `None` means no active frame
    /// supplies either kind of type entry; this does not consult imported selective-type or
    /// builtin fallback registries. Cached `ScopeEntry.kind` avoids fetching full symbol metadata
    /// per candidate.
    #[must_use]
    pub fn lookup_type(&self, name: LexSymbol) -> Option<DefId> {
        self.lexical.lookup_type(name)
    }

    /// Get symbol metadata by definition identity.
    ///
    /// Returns `None` if no metadata was stored, even if a caller separately bound that ID in a
    /// frame.
    #[must_use]
    pub fn get_symbol(&self, def_id: DefId) -> Option<&Symbol> {
        self.symbols.get(&def_id)
    }

    /// Get mutable symbol metadata by definition identity.
    ///
    /// Returns `None` when metadata is absent. Mutations do not synchronize cached scope kinds,
    /// nearest-name bindings, variant indexes, or allocation counters. Callers changing identity,
    /// name, or kind must preserve those relationships themselves; attaching a type does not
    /// rebind.
    pub fn get_symbol_mut(&mut self, def_id: DefId) -> Option<&mut Symbol> {
        self.symbols.get_mut(&def_id)
    }

    /// Record ordered generic parameter kinds for one declaration identity.
    ///
    /// Replaces any existing row in iterator order, including an empty nongeneric row. The identity
    /// must denote the intended declaration; no symbol existence or parameter validation is
    /// performed.
    pub fn register_generic_param_kinds(
        &mut self,
        def_id: DefId,
        kinds: impl IntoIterator<Item = radix_syntax::GenericParamKind>,
    ) {
        self.declarations
            .generic_param_kinds
            .insert(def_id, kinds.into_iter().collect());
    }

    /// Return ordered generic parameter kinds for a declaration identity.
    ///
    /// `None` means no row was registered; an empty slice is a recorded zero-parameter declaration.
    /// Order is declaration order, not sorted by parameter kind.
    #[must_use]
    pub fn generic_param_kinds(&self, def_id: DefId) -> Option<&[radix_syntax::GenericParamKind]> {
        self.declarations
            .generic_param_kinds
            .get(&def_id)
            .map(Vec::as_slice)
    }

    /// Record ordered generic descriptors, including declaration defaults, for
    /// a named type identity.
    ///
    /// Replaces any previous row in declaration order. Caller-provided defaults/types must belong
    /// to the same analysis and already satisfy generic-declaration checks; storage does not
    /// validate.
    pub fn register_generic_param_descriptors(
        &mut self,
        def_id: DefId,
        descriptors: impl IntoIterator<Item = radix_types::GenericParamDescriptor>,
    ) {
        self.declarations
            .generic_param_descriptors
            .insert(def_id, descriptors.into_iter().collect());
    }

    /// Return ordered generic descriptors for a named type identity.
    ///
    /// `None` means unregistered metadata; an empty slice records no generic parameters. Defaults
    /// remain attached to their declaration positions and are not expanded or applied by this
    /// getter.
    #[must_use]
    pub fn generic_param_descriptors(
        &self,
        def_id: DefId,
    ) -> Option<&[radix_types::GenericParamDescriptor]> {
        self.declarations
            .generic_param_descriptors
            .get(&def_id)
            .map(Vec::as_slice)
    }

    /// Canonicalize locale-spelled scoped policy words (`asc`/`desc`, `sum`/`max`,
    /// etc.) inside generic parameter descriptors to canonical Latin keys.
    pub(crate) fn canonicalize_policy_descriptors(
        &mut self,
        program: &radix_syntax::Program,
        interner: &mut radix_lexer::Interner,
        locale_pack: Option<&crate::locale::LocalePack>,
    ) {
        for stmt in &program.statements {
            let Some((name, params)) = crate::passes::resolve::named_type_decl_params(&stmt.kind)
            else {
                continue;
            };
            let Some(def_id) = self.lookup(name.name) else {
                continue;
            };
            let Some(descriptors) = self.declarations.generic_param_descriptors.get_mut(&def_id)
            else {
                continue;
            };
            for (descriptor, param) in descriptors.iter_mut().zip(params) {
                crate::lower::policy_domain::canonicalize_policy_descriptor(
                    descriptor,
                    interner,
                    locale_pack,
                    matches!(
                        param.domain,
                        Some(radix_syntax::TypeParamDomain::Members(_))
                    ),
                    matches!(param.domain, Some(radix_syntax::TypeParamDomain::Named(_))),
                );
            }
        }
    }

    /// Register the resolved relational schema metadata for a schema
    /// definition.
    ///
    /// Replaces the definition's previous schema row. The resolve pass constructs validated column
    /// metadata; this setter does not check definition kind, schema consistency, or symbol
    /// existence.
    pub fn register_schema(&mut self, def_id: DefId, schema: crate::SchemaDef) {
        self.declarations.schemas.insert(def_id, schema);
    }

    /// Return resolved relational schema metadata stored for this definition.
    ///
    /// `None` means no row was registered, including for non-schema definitions. Presence alone
    /// does not prove that resolution succeeded: callers must still honor its diagnostics.
    #[must_use]
    pub fn schema_def(&self, def_id: DefId) -> Option<&crate::SchemaDef> {
        self.declarations.schemas.get(&def_id)
    }

    /// Ensure an empty [`state::SpaceMetadata`] record exists for `space_def_id`.
    pub fn ensure_space_metadata(&mut self, space_def_id: DefId) {
        self.declarations.spaces.entry(space_def_id).or_default();
    }

    /// Define a new axis under `space_def_id`, returning `None` if an axis with `name` already exists.
    pub fn define_space_axis(
        &mut self,
        space_def_id: DefId,
        name: LexSymbol,
        span: Span,
    ) -> Option<DefId> {
        if self
            .declarations
            .spaces
            .get(&space_def_id)
            .is_some_and(|meta| meta.axis_lookup.contains_key(&name))
        {
            return None;
        }
        let mut def_id = self.fresh_def_id();
        while self.symbols.contains_key(&def_id) {
            def_id = self.fresh_def_id();
        }
        self.symbols.insert(
            def_id,
            Symbol {
                def_id,
                name,
                kind: SymbolKind::SpaceAxis,
                ty: None,
                mutable: false,
                span,
            },
        );
        let meta = self.declarations.spaces.entry(space_def_id).or_default();
        meta.axes.push((def_id, name));
        meta.axis_lookup.insert(name, def_id);
        Some(def_id)
    }

    /// Define a new method under `space_def_id`, returning `None` if a method with `name` already exists.
    pub fn define_space_method(
        &mut self,
        space_def_id: DefId,
        name: LexSymbol,
        span: Span,
    ) -> Option<DefId> {
        if self
            .declarations
            .spaces
            .get(&space_def_id)
            .is_some_and(|meta| meta.method_lookup.contains_key(&name))
        {
            return None;
        }
        let mut def_id = self.fresh_def_id();
        while self.symbols.contains_key(&def_id) {
            def_id = self.fresh_def_id();
        }
        self.symbols.insert(
            def_id,
            Symbol {
                def_id,
                name,
                kind: SymbolKind::Method,
                ty: None,
                mutable: false,
                span,
            },
        );
        let meta = self.declarations.spaces.entry(space_def_id).or_default();
        meta.methods.push((def_id, name));
        meta.method_lookup.insert(name, def_id);
        Some(def_id)
    }

    /// Mark `space_def_id` as a derived space referencing `deps`.
    pub fn register_space_derived(&mut self, space_def_id: DefId, deps: Vec<DefId>) {
        let meta = self.declarations.spaces.entry(space_def_id).or_default();
        meta.is_derived = true;
        meta.derived_deps = deps;
    }

    /// Record named space `DefId`s referenced by `space_def_id`'s axis domains.
    pub fn register_space_axis_domain_deps(&mut self, space_def_id: DefId, deps: Vec<DefId>) {
        let meta = self.declarations.spaces.entry(space_def_id).or_default();
        meta.axis_domain_deps = deps;
    }

    /// Look up the resolved `DefId` of a named axis declared on `space_def_id`.
    #[must_use]
    pub fn space_axis_def_id(&self, space_def_id: DefId, name: LexSymbol) -> Option<DefId> {
        self.declarations
            .spaces
            .get(&space_def_id)?
            .axis_lookup
            .get(&name)
            .copied()
    }

    /// Look up the resolved `DefId` of a named method declared on `space_def_id`.
    #[must_use]
    pub fn space_method_def_id(&self, space_def_id: DefId, name: LexSymbol) -> Option<DefId> {
        self.declarations
            .spaces
            .get(&space_def_id)?
            .method_lookup
            .get(&name)
            .copied()
    }

    /// Find the defining space of an axis or method declared in this resolver.
    #[must_use]
    pub fn space_member_owner(&self, member: DefId) -> Option<DefId> {
        self.declarations
            .spaces
            .iter()
            .find_map(|(&space, metadata)| {
                metadata
                    .axes
                    .iter()
                    .chain(&metadata.methods)
                    .any(|(def_id, _)| *def_id == member)
                    .then_some(space)
            })
    }

    /// Return the space metadata recorded for `space_def_id`.
    #[must_use]
    pub fn space_metadata(&self, space_def_id: DefId) -> Option<&state::SpaceMetadata> {
        self.declarations.spaces.get(&space_def_id)
    }

    /// Collect all axes reachable from `space_def_id` (including through derived dependencies),
    /// preserving declaration order and guarding against cycles.
    #[must_use]
    pub fn space_axes_for_def_id(&self, space_def_id: DefId) -> Vec<(DefId, LexSymbol)> {
        fn visit(
            resolver: &Resolver,
            def_id: DefId,
            visited: &mut FxHashSet<DefId>,
            seen_axes: &mut FxHashSet<DefId>,
            out: &mut Vec<(DefId, LexSymbol)>,
        ) {
            if !visited.insert(def_id) {
                return;
            }
            let Some(meta) = resolver.declarations.spaces.get(&def_id) else {
                return;
            };
            for &(axis_def, axis_name) in &meta.axes {
                if seen_axes.insert(axis_def) {
                    out.push((axis_def, axis_name));
                }
            }
            for &dep in &meta.derived_deps {
                visit(resolver, dep, visited, seen_axes, out);
            }
        }
        let mut out = Vec::new();
        let mut visited = FxHashSet::default();
        let mut seen_axes = FxHashSet::default();
        visit(self, space_def_id, &mut visited, &mut seen_axes, &mut out);
        out
    }

    /// Resolve a syntactic [`radix_syntax::SpaceExprKind::Named`] path (`[Name]` or `[pkg, Name]`)
    /// to a space `DefId`, without requiring a [`TypeTable`].
    #[must_use]
    pub fn resolve_space_path_def_id(&self, path: &[radix_syntax::Ident]) -> Option<DefId> {
        match path {
            [ident] => {
                if let Some(def_id) = self.lookup_type(ident.name)
                    && self
                        .get_symbol(def_id)
                        .is_some_and(|sym| sym.kind == SymbolKind::Space)
                {
                    return Some(def_id);
                }
                if let Some(binding) = self.lookup(ident.name)
                    && let Some(def_id) = self.selective_import_nominal(binding)
                    && self
                        .get_symbol(def_id)
                        .is_some_and(|sym| sym.kind == SymbolKind::Space)
                {
                    return Some(def_id);
                }
                None
            }
            [namespace, .., name] => {
                let def_id = self.namespace_file_type_def(namespace.name, name.name)?;
                self.get_symbol(def_id)
                    .is_some_and(|sym| sym.kind == SymbolKind::Space)
                    .then_some(def_id)
            }
            [] => None,
        }
    }

    /// Resolve a bare binding definition to the space it denotes, if any.
    ///
    /// A same-file space declaration binds directly (`SymbolKind::Space`). A selective
    /// import (`import … let { Grid }`) or a co-located test section's view of an
    /// `@ public` space binds through an import binding whose nominal space definition
    /// is recorded in the selective-import index; resolving through it makes the bare
    /// name denote the same domain in iteration, query, index, and relation positions
    /// as in `point<…>` type positions.
    #[must_use]
    pub fn bare_space_def_id(&self, def_id: DefId) -> Option<DefId> {
        if self
            .get_symbol(def_id)
            .is_some_and(|sym| sym.kind == SymbolKind::Space)
        {
            return Some(def_id);
        }
        self.selective_import_nominal(def_id).filter(|&nominal| {
            self.get_symbol(nominal)
                .is_some_and(|sym| sym.kind == SymbolKind::Space)
        })
    }

    /// Collect all axes reachable from a syntactic [`radix_syntax::SpaceExpr`].
    #[must_use]
    pub fn space_expr_axes(&self, expr: &radix_syntax::SpaceExpr) -> Vec<(DefId, LexSymbol)> {
        fn visit_expr(
            resolver: &Resolver,
            expr: &radix_syntax::SpaceExpr,
            seen_axes: &mut FxHashSet<DefId>,
            out: &mut Vec<(DefId, LexSymbol)>,
        ) {
            match &expr.kind {
                radix_syntax::SpaceExprKind::Named(path) => {
                    if let Some(def_id) = resolver.resolve_space_path_def_id(path) {
                        for (axis_def, axis_name) in resolver.space_axes_for_def_id(def_id) {
                            if seen_axes.insert(axis_def) {
                                out.push((axis_def, axis_name));
                            }
                        }
                    }
                }
                radix_syntax::SpaceExprKind::Paren(inner)
                | radix_syntax::SpaceExprKind::Apply { base: inner, .. }
                | radix_syntax::SpaceExprKind::Specialize { base: inner, .. }
                | radix_syntax::SpaceExprKind::Refine { base: inner, .. } => {
                    visit_expr(resolver, inner, seen_axes, out);
                }
                radix_syntax::SpaceExprKind::Mapping {
                    domain: left,
                    codomain: right,
                }
                | radix_syntax::SpaceExprKind::Binary { left, right, .. }
                | radix_syntax::SpaceExprKind::Relation { left, right } => {
                    visit_expr(resolver, left, seen_axes, out);
                    visit_expr(resolver, right, seen_axes, out);
                }
            }
        }
        let mut out = Vec::new();
        let mut seen_axes = FxHashSet::default();
        visit_expr(self, expr, &mut seen_axes, &mut out);
        out
    }

    /// Record one locale-pack `[types]` surface as a builtin `TypeAlias` def.
    ///
    /// Replaces the recorded surface for the identity. The caller must also register the type-alias
    /// symbol and binding; this side table alone neither defines a type nor checks its spelling.
    pub fn record_locale_pack_type_alias(&mut self, def_id: DefId, name: LexSymbol) {
        self.locale_words.pack_type_aliases.insert(def_id, name);
    }

    // Only locale-registered builtin identities may materialize on demand.
    pub(crate) fn record_deferred_rational(&mut self, def_id: DefId) {
        self.locale_words.deferred_rationals.insert(def_id);
    }

    // Declaration lowering has an immutable resolver; remember its uses for the
    // subsequent mutable phase so symbol metadata records the concrete type.
    pub(crate) fn resolved_builtin_alias(
        &self,
        def_id: DefId,
        types: &mut TypeTable,
    ) -> Option<TypeId> {
        let symbol = self.get_symbol(def_id)?;
        symbol.ty.or_else(|| {
            if self.locale_words.deferred_rationals.contains(&def_id) {
                self.locale_words.used_rationals.borrow_mut().insert(def_id);
                Some(types.rational())
            } else {
                None
            }
        })
    }

    pub(crate) fn finish_deferred_rationals(&mut self, types: &mut TypeTable) {
        let used = std::mem::take(self.locale_words.used_rationals.get_mut());
        for def_id in used {
            if let Some(symbol) = self.get_symbol_mut(def_id) {
                symbol.ty = Some(types.rational());
            }
        }
    }

    /// Associate a builtin type identity with its numeric width for later member resolution.
    /// This metadata does not introduce a binding or admit any expression.
    pub fn record_width_marker(
        &mut self,
        def_id: DefId,
        width: radix_types::numeric_width::NumericWidth,
    ) {
        self.locale_words.width_markers.insert(def_id, width);
    }

    /// Return the recorded numeric width, if this identity has one.
    #[must_use]
    pub fn width_marker(&self, def_id: DefId) -> Option<radix_types::numeric_width::NumericWidth> {
        self.locale_words.width_markers.get(&def_id).copied()
    }

    /// Builtin `TypeAlias` defs installed from the reader-locale pack.
    ///
    /// Order is unspecified. Each recorded definition occurs once, even if its binding was
    /// displaced.
    pub fn locale_pack_type_alias_defs(&self) -> impl Iterator<Item = DefId> + '_ {
        self.locale_words.pack_type_aliases.keys().copied()
    }

    /// Surface spellings for locale-pack `TypeAlias` defs, for emit-table names.
    ///
    /// The interner must be the analysis interner; returns owned strings without changing bindings.
    #[must_use]
    pub fn locale_pack_type_alias_names(
        &self,
        interner: &radix_lexer::Interner,
    ) -> FxHashMap<DefId, String> {
        self.locale_words
            .pack_type_aliases
            .iter()
            .map(|(&def_id, &name)| (def_id, interner.resolve(name).to_owned()))
            .collect()
    }

    /// Borrow the active lexical frame without exposing mutation of resolver-maintained indexes.
    ///
    /// The root is always present. Its local maps do not include inherited names; use `lookup`
    /// and `lookup_type` for visible bindings, rather than searching only this frame.
    #[must_use]
    pub fn current(&self) -> &Scope {
        self.lexical.current()
    }

    /// Return whether the current context is inside a loop in this function.
    ///
    /// `perge` targets the nearest loop: a plain `fac` block is
    /// [`ScopeKind::Breakable`], not a loop, so the search passes through it.
    /// A function or closure boundary stops the search.
    #[must_use]
    pub fn in_loop(&self) -> bool {
        self.lexical.in_loop()
    }

    /// Return whether `rumpe` may target an enclosing breakable scope.
    ///
    /// Loops and breakable blocks both qualify; `perge` still requires `in_loop`. The search stops
    /// at the nearest function/closure boundary so a nested callable cannot break its caller's
    /// loop. Returns false when no eligible scope occurs before that boundary or the root.
    #[must_use]
    pub fn in_breakable(&self) -> bool {
        self.lexical.in_breakable()
    }

    /// Return whether the current context is inside a function scope.
    ///
    /// True only when the current parent chain contains `ScopeKind::Function`; no syntax is
    /// inspected.
    #[must_use]
    pub fn in_function(&self) -> bool {
        self.lexical.in_function()
    }

    /// Reconstruct resolver import state from a serialized snapshot.
    ///
    /// Intended for artifact emission, not continued source resolution. IDs in the snapshot
    /// already refer to its companion HIR, interner, and type table; no remapping or validation
    /// is performed here. Other state starts as [`Self::new`]: one empty global frame, reset
    /// counters, no builtin registrations, and no ordinary symbol metadata. Only serialized
    /// module bindings receive unbound symbol records.
    ///
    /// Conversion rows are restored at global scope without checking coherence. Export tiers
    /// become public. File-interface identities, canonical/surface projections, const membership
    /// and folded values, availability gates, and device/eligibility contracts survive; canonical
    /// body digests are recomputed from their bytes, with no body decoding or mode qualification.
    ///
    /// Package seams, strict locale admission, function/method axis flags, canonical nominal
    /// indexes, enum payload tables, shared fields, routes, tensor-edge-policy requirements, and
    /// generic declaration metadata are not restored. Callers must not allocate against these
    /// reset counters or perform new import resolution with the degraded state.
    /// Duplicate snapshot map keys are collected with last-entry-wins behavior, not rejected.
    /// The artifact decoder, not this constructor, owns wire/reference integrity validation.
    #[cfg(feature = "hir-fhir")]
    #[must_use]
    pub fn from_snapshot(snapshot: radix_hir_fhir::ResolverSnapshot) -> Self {
        use radix_hir_fhir::FileExportSnapshot;

        let conversion_rows = snapshot.conversion_rows.into_iter().fold(
            FxHashMap::default(),
            |mut rows, snapshot| {
                rows.entry(ConversionPair::new(snapshot.source, snapshot.destination))
                    .or_insert_with(Vec::new)
                    .push(ConversionRow {
                        pair: ConversionPair::new(snapshot.source, snapshot.destination),
                        fn_def_id: snapshot.fn_def_id,
                        span: snapshot.span,
                        // Snapshots carry no scope walk-state; every restored
                        // row is visible from the reconstructed global scope.
                        scope: ScopeId(0),
                        builtin: snapshot.builtin,
                    });
                rows
            },
        );

        // The FHIR snapshot is the codegen-facing surface and carries export
        // names without tiers; reconstruction marks every name `@ publica`.
        // The `@ interna` fail-closed tier gate is enforced during live import
        // resolution, not on artifact round-trips (no new imports resolve
        // against a reconstructed resolver).
        let namespace_exports: FxHashMap<LexSymbol, FxHashMap<LexSymbol, VisibilityTier>> =
            snapshot
                .namespace_exports
                .into_iter()
                .map(|(ns, members)| {
                    (
                        ns,
                        members
                            .into_iter()
                            .map(|member| (member, VisibilityTier::Public))
                            .collect(),
                    )
                })
                .collect();

        let import_field = |field: radix_hir_fhir::StructFieldSnapshot| ImportedFileStructField {
            name: field.name,
            ty: field.ty,
            optional: field.optional,
            required: field.required,
            modifier: field.modifier,
            visibility: field.visibility,
            init: field.init,
        };
        let mut imported_enums = Vec::new();
        let mut imported_spaces = Vec::new();
        let file_interfaces: FxHashMap<LexSymbol, ImportedFileInterface> = snapshot
            .file_interfaces
            .into_iter()
            .map(|(ns, iface)| {
                let device_contracts = iface.device_contracts;
                let eligibility_contracts = iface.eligibility_contracts;
                let unavailable = iface.unavailable;
                let const_values = iface.const_values;
                let const_members: FxHashSet<LexSymbol> = iface.const_members.into_iter().collect();
                let shader_contract_roles: FxHashMap<LexSymbol, String> =
                    iface.shader_contract_roles.into_iter().collect();
                let module_deprecation = iface
                    .module_deprecation
                    .as_ref()
                    .map(crate::file_interface::InterfaceDeprecation::from_wire);
                let api_deprecated_exports: FxHashMap<
                    LexSymbol,
                    crate::file_interface::InterfaceDeprecation,
                > = iface
                    .deprecated
                    .into_iter()
                    .map(|(member, wire)| {
                        (
                            member,
                            crate::file_interface::InterfaceDeprecation::from_wire(&wire),
                        )
                    })
                    .collect();
                let api_deprecated_members: FxHashMap<
                    (LexSymbol, LexSymbol),
                    crate::file_interface::InterfaceDeprecation,
                > = iface
                    .deprecated_members
                    .into_iter()
                    .map(|(key, wire)| {
                        (
                            key,
                            crate::file_interface::InterfaceDeprecation::from_wire(&wire),
                        )
                    })
                    .collect();
                let canonical_exports: FxHashMap<LexSymbol, LexSymbol> =
                    iface.canonical_exports.into_iter().collect();
                let identity = iface.identity.map(|identity| {
                    crate::file_interface::InterfaceLibraryIdentity {
                        provider: identity.provider,
                        package: identity.package,
                        module_path: identity.module_path,
                    }
                });
                let exports: FxHashMap<LexSymbol, ImportedFileExport> = iface
                    .exports
                    .into_iter()
                    .map(|(member, export)| {
                        let imported = match export {
                            FileExportSnapshot::Function(sig) => {
                                // The wire carries no axis flags. Keep the vector empty so
                                // the checker uses false for each missing parameter position.
                                ImportedFileExport::Function(sig, Vec::new())
                            }
                            FileExportSnapshot::Type { ty, def_id } => {
                                ImportedFileExport::Type(ImportedFileType {
                                    ty,
                                    def_id,
                                    methods: Vec::new(),
                                    // Artifact snapshots do not carry analysis-
                                    // time declaration kinds; restored
                                    // interfaces keep the undirected fallback.
                                    decl_param_kinds: Vec::new(),
                                })
                            }
                            FileExportSnapshot::Enum {
                                def_id,
                                ty,
                                variants,
                                shared_fields,
                            } => {
                                let variants: Vec<ImportedEnumVariant> = variants
                                    .into_iter()
                                    .map(|variant| ImportedEnumVariant {
                                        def_id: variant.def_id,
                                        name: variant.name,
                                        fields: variant
                                            .fields
                                            .into_iter()
                                            .map(import_field)
                                            .collect(),
                                        payload_unresolved: variant.payload_unresolved,
                                    })
                                    .collect();
                                let shared_fields: Vec<ImportedFileStructField> =
                                    shared_fields.into_iter().map(import_field).collect();
                                imported_enums.push((def_id, ty, variants, shared_fields));
                                ImportedFileExport::Type(ImportedFileType {
                                    ty,
                                    def_id: Some(def_id),
                                    methods: Vec::new(),
                                    decl_param_kinds: Vec::new(),
                                })
                            }
                            FileExportSnapshot::Struct {
                                def_id,
                                ty,
                                type_params,
                                fields,
                                methods,
                                is_json,
                                implements,
                            } => {
                                let imported_fields: Vec<ImportedFileStructField> =
                                    fields.into_iter().map(import_field).collect();
                                let imported_methods = methods
                                    .into_iter()
                                    .map(|method| ImportedFileInterfaceMethod {
                                        def_id: method.def_id,
                                        name: method.name,
                                        surface_name: method.surface_name,
                                        deprecated_surfaces: Vec::new(),
                                        sig: method.sig,
                                        // Restored artifact route: the wire
                                        // snapshot carries no axis flag.
                                        axis: Vec::new(),
                                        mutates_receiver: None,
                                        visibility: method.visibility,
                                        unavailable: method
                                            .unavailable
                                            .into_iter()
                                            .map(interface_unavailable_from_wire)
                                            .collect(),
                                    })
                                    .collect();
                                ImportedFileExport::Struct(ImportedFileStruct {
                                    is_json,
                                    implements,
                                    def_id,
                                    ty,
                                    fields: imported_fields,
                                    methods: imported_methods,
                                    // The artifact retains declaration order so generic
                                    // applied-field projections validate after loading.
                                    type_params,
                                })
                            }
                            FileExportSnapshot::Space {
                                def_id,
                                ty,
                                axes,
                                methods,
                            } => {
                                imported_spaces.push((member, def_id, ty, axes, methods));
                                ImportedFileExport::Type(ImportedFileType {
                                    ty,
                                    def_id: Some(def_id),
                                    methods: Vec::new(),
                                    decl_param_kinds: Vec::new(),
                                })
                            }
                        };
                        (member, imported)
                    })
                    .collect();
                (
                    ns,
                    ImportedFileInterface {
                        exports,
                        deprecated_exports: FxHashMap::default(),
                        tensor_edge_policy_requirements: iface
                            .tensor_edge_policy_requirements
                            .into_iter()
                            .map(|(member, row)| {
                                let requirements = row
                                    .requirements
                                    .into_iter()
                                    .map(|wire| TensorEdgePolicyRequirement {
                                        policy_type: wire.policy_type,
                                        element_type: wire.element_type,
                                        rank: wire.rank,
                                    })
                                    .collect();
                                (member, (row.function, requirements))
                            })
                            .collect(),
                        comparable_functions: FxHashMap::default(),
                        function_param_names: FxHashMap::default(),
                        unbound_size_params: FxHashMap::default(),
                        word_policy_params: FxHashMap::default(),
                        shader_contract_roles,
                        module_deprecation,
                        api_deprecated_exports,
                        api_deprecated_members,
                        canonical_exports,
                        strict_members: false,
                        source_helpers: FxHashMap::default(),
                        source_kernels: FxHashSet::default(),
                        identity,
                        const_members,
                        const_values: const_values
                            .into_iter()
                            .map(|(member, value)| (member, interface_const_value_from_wire(value)))
                            .collect(),
                        unavailable: unavailable
                            .into_iter()
                            .map(|(member, gates)| {
                                (
                                    member,
                                    gates
                                        .into_iter()
                                        .map(interface_unavailable_from_wire)
                                        .collect(),
                                )
                            })
                            .collect(),
                        eligibility_contracts: eligibility_contracts
                            .into_iter()
                            .map(|(member, contract)| {
                                (member, interface_eligibility_from_wire(contract))
                            })
                            .collect(),
                        field_walk_templates: iface
                            .field_walk_templates
                            .into_iter()
                            .map(|sym| (sym, None))
                            .collect(),
                        air_callables: iface.air_callables.into_iter().collect(),
                        device_contracts: device_contracts
                            .into_iter()
                            .map(|(member, contract)| {
                                (member, interface_device_from_wire(contract))
                            })
                            .collect(),
                    },
                )
            })
            .collect();

        let used_namespaces: FxHashSet<LexSymbol> = snapshot.used_namespaces.into_iter().collect();

        let imported_nominals = ImportedNominalIndex::from_legacy_snapshot(
            snapshot
                .imported_nominal_types
                .into_iter()
                .map(|((kind, name), ty)| ((interface_nominal_kind_from_wire(kind), name), ty)),
            snapshot
                .ambiguous_imported_nominal_types
                .into_iter()
                .map(|(kind, name)| (interface_nominal_kind_from_wire(kind), name)),
        );

        let mut resolver = Self::new();
        resolver.namespaces.exports = namespace_exports;
        resolver.namespaces.used = used_namespaces;
        // Emission snapshots do not carry supplies. Restored imports must not
        // become authoritative empty lists when they are snapshotted again.
        for interface in file_interfaces.values() {
            for export in interface.exports.values() {
                if let ImportedFileExport::Struct(strukt) = export {
                    resolver.assoc_size_supplies.insert(strukt.def_id, None);
                }
            }
        }
        resolver.imported_interfaces.file_interfaces = file_interfaces;
        resolver.imported_nominals = imported_nominals;
        resolver.declarations.conversion_rows = conversion_rows;
        resolver.selective_imports.shader_contract_roles = snapshot
            .selective_shader_contract_roles
            .into_iter()
            .collect();
        for (enum_def, enum_ty, variants, shared_fields) in imported_enums {
            if resolver
                .imported_interfaces
                .enum_variants
                .contains_key(&enum_def)
            {
                continue;
            }
            for variant in &variants {
                resolver.insert_variant(variant.def_id, enum_def, variant.name, Span::default());
                if let Some(symbol) = resolver.symbols.get_mut(&variant.def_id) {
                    symbol.ty = Some(enum_ty);
                }
            }
            resolver
                .imported_interfaces
                .enum_variants
                .insert(enum_def, variants);
            resolver.declarations.commune_fields.insert(
                enum_def,
                shared_fields
                    .into_iter()
                    .map(|field| CommuneField {
                        name: field.name,
                        ty: field.ty,
                        span: Span::default(),
                    })
                    .collect(),
            );
        }
        for (space_name, space_def, space_ty, axes, methods) in imported_spaces {
            resolver.register_unbound_symbol(Symbol {
                def_id: space_def,
                name: space_name,
                kind: SymbolKind::Space,
                ty: Some(space_ty),
                mutable: false,
                span: Span::default(),
            });
            let meta = resolver.declarations.spaces.entry(space_def).or_default();
            if meta.axes.is_empty() && meta.methods.is_empty() {
                for (axis_name, axis_def) in axes {
                    resolver.symbols.entry(axis_def).or_insert(Symbol {
                        def_id: axis_def,
                        name: axis_name,
                        kind: SymbolKind::SpaceAxis,
                        ty: None,
                        mutable: false,
                        span: Span::default(),
                    });
                    meta.axes.push((axis_def, axis_name));
                    meta.axis_lookup.insert(axis_name, axis_def);
                }
                for (method_name, method_def) in methods {
                    resolver.symbols.entry(method_def).or_insert(Symbol {
                        def_id: method_def,
                        name: method_name,
                        kind: SymbolKind::Method,
                        ty: None,
                        mutable: false,
                        span: Span::default(),
                    });
                    meta.methods.push((method_def, method_name));
                    meta.method_lookup.insert(method_name, method_def);
                }
            }
        }
        // Module bindings are what a `module.NAME` read resolves through to
        // reach the namespace's file interface. The names are not bound in any
        // scope: no resolution runs against a restored resolver.
        for (def_id, name) in snapshot.module_bindings {
            resolver.register_unbound_symbol(Symbol {
                def_id,
                name,
                kind: SymbolKind::Module,
                ty: None,
                mutable: false,
                span: Span::default(),
            });
        }
        resolver
    }

    /// Produce a serializable snapshot of resolver import state for the HIR
    /// artifact wire format.
    ///
    /// Captures namespace export names, file-interface payloads and projections, used namespaces,
    /// name-keyed nominal types and ambiguities, conversion rows, and module binding identities.
    /// Hash-map-derived rows are sorted by numeric keys for reproducibility, not source order.
    /// Referenced IDs remain local to the matching artifact arenas.
    ///
    /// This is a lossy emission-facing snapshot: it omits lexical frames, most symbol metadata,
    /// builtin registrations, package/visibility policy, function/method axis flags, semantic side
    /// tables, and canonical nominal unification indexes. [`Self::from_snapshot`] does not rebuild
    /// those analysis facts. Conversion scope IDs are omitted, so all restored rows become global.
    /// Struct exports retain remapped fields/defaults, methods, and implemented contracts. Enum
    /// exports retain consumer-local variant identities, payload metadata, and shared fields; other
    /// type exports retain only a type and optional definition ID. Interface methods do not survive
    /// through those payloads.
    ///
    /// File-interface availability gates, const membership/folded values, library identities, and
    /// device/eligibility contracts are carried alongside exports. Canonical body bytes and their
    /// compilation mode are copied, not decoded or qualified; source availability remains only a
    /// marker. Serialization neither embeds source bodies nor verifies their reachability.
    #[cfg(feature = "hir-fhir")]
    #[must_use]
    pub fn to_snapshot(&self) -> radix_hir_fhir::ResolverSnapshot {
        use radix_hir_fhir::{
            FileExportSnapshot, FileInterfaceSnapshot, ResolverSnapshot, StructFieldSnapshot,
            StructMethodSnapshot,
        };

        let mut namespace_exports: Vec<_> = self
            .namespaces
            .exports
            .iter()
            .map(|(&ns, members)| {
                let mut members: Vec<_> = members.keys().copied().collect();
                members.sort_by_key(|member| member.0);
                (ns, members)
            })
            .collect();
        namespace_exports.sort_by_key(|(ns, _)| ns.0);

        let mut file_interfaces: Vec<_> = self
            .imported_interfaces
            .file_interfaces
            .iter()
            .map(|(&ns, imported)| {
                let mut exports: Vec<_> = imported
                    .exports
                    .iter()
                    .map(|(&member, export)| {
                        let snapshot = match export {
                            ImportedFileExport::Function(sig, _) => {
                                FileExportSnapshot::Function(sig.clone())
                            }
                            ImportedFileExport::Type(ty) => {
                                if let Some(def_id) = ty.def_id
                                    && let Some(variants) =
                                        self.imported_interfaces.enum_variants.get(&def_id)
                                {
                                    let to_wire_field =
                                        |field: &ImportedFileStructField| StructFieldSnapshot {
                                            name: field.name,
                                            ty: field.ty,
                                            optional: field.optional,
                                            required: field.required,
                                            modifier: field.modifier,
                                            visibility: field.visibility,
                                            init: field.init.clone(),
                                        };
                                    FileExportSnapshot::Enum {
                                        def_id,
                                        ty: ty.ty,
                                        variants: variants
                                            .iter()
                                            .map(|variant| radix_hir_fhir::EnumVariantSnapshot {
                                                def_id: variant.def_id,
                                                name: variant.name,
                                                fields: variant
                                                    .fields
                                                    .iter()
                                                    .map(to_wire_field)
                                                    .collect(),
                                                payload_unresolved: variant.payload_unresolved,
                                            })
                                            .collect(),
                                        shared_fields: self
                                            .declarations
                                            .commune_fields
                                            .get(&def_id)
                                            .into_iter()
                                            .flatten()
                                            .map(|field| radix_hir_fhir::StructFieldSnapshot {
                                                name: field.name,
                                                ty: field.ty,
                                                optional: false,
                                                required: true,
                                                modifier: None,
                                                visibility: radix_syntax::MemberVisibility::Public,
                                                init: None,
                                            })
                                            .collect(),
                                    }
                                } else if let Some(def_id) = ty.def_id
                                    && self
                                        .get_symbol(def_id)
                                        .is_some_and(|sym| sym.kind == SymbolKind::Space)
                                    && let Some(meta) = self.declarations.spaces.get(&def_id)
                                {
                                    FileExportSnapshot::Space {
                                        def_id,
                                        ty: ty.ty,
                                        axes: meta
                                            .axes
                                            .iter()
                                            .map(|&(axis_def, axis_name)| (axis_name, axis_def))
                                            .collect(),
                                        methods: meta
                                            .methods
                                            .iter()
                                            .map(|&(method_def, method_name)| {
                                                (method_name, method_def)
                                            })
                                            .collect(),
                                    }
                                } else {
                                    FileExportSnapshot::Type {
                                        ty: ty.ty,
                                        def_id: ty.def_id,
                                    }
                                }
                            }
                            ImportedFileExport::Struct(strukt) => FileExportSnapshot::Struct {
                                is_json: strukt.is_json,
                                implements: strukt.implements.clone(),
                                def_id: strukt.def_id,
                                ty: strukt.ty,
                                type_params: strukt.type_params.clone(),
                                fields: strukt
                                    .fields
                                    .iter()
                                    .map(|field| StructFieldSnapshot {
                                        name: field.name,
                                        ty: field.ty,
                                        optional: field.optional,
                                        required: field.required,
                                        modifier: field.modifier,
                                        visibility: field.visibility,
                                        init: field.init.clone(),
                                    })
                                    .collect(),
                                methods: strukt
                                    .methods
                                    .iter()
                                    .map(|method| StructMethodSnapshot {
                                        def_id: method.def_id,
                                        name: method.name,
                                        surface_name: method.surface_name,
                                        sig: method.sig.clone(),
                                        visibility: method.visibility,
                                        unavailable: method
                                            .unavailable
                                            .iter()
                                            .map(interface_unavailable_to_wire)
                                            .collect(),
                                    })
                                    .collect(),
                            },
                        };
                        (member, snapshot)
                    })
                    .collect();
                // The export map is a hash map; the wire order must not be.
                exports.sort_by_key(|(member, _)| member.0);
                let mut unavailable: Vec<_> = imported
                    .unavailable
                    .iter()
                    .map(|(&member, gates)| {
                        (
                            member,
                            gates
                                .iter()
                                .map(interface_unavailable_to_wire)
                                .collect::<Vec<_>>(),
                        )
                    })
                    .collect();
                unavailable.sort_by_key(|(member, _)| member.0);
                let mut const_values: Vec<_> = imported
                    .const_values
                    .iter()
                    .map(|(&member, value)| (member, interface_const_value_to_wire(value)))
                    .collect();
                const_values.sort_by_key(|(member, _)| member.0);
                let mut eligibility_contracts: Vec<_> = imported
                    .eligibility_contracts
                    .iter()
                    .map(|(&member, contract)| (member, interface_eligibility_to_wire(contract)))
                    .collect();
                eligibility_contracts.sort_by_key(|(member, _)| member.0);
                let mut device_contracts: Vec<_> = imported
                    .device_contracts
                    .iter()
                    .map(|(&member, contract)| (member, interface_device_to_wire(contract)))
                    .collect();
                device_contracts.sort_by_key(|(member, _)| member.0);
                let mut const_members: Vec<_> = imported.const_members.iter().copied().collect();
                const_members.sort_by_key(|member| member.0);
                let mut canonical_exports: Vec<_> = imported
                    .canonical_exports
                    .iter()
                    .map(|(&canonical, &projected)| (canonical, projected))
                    .collect();
                canonical_exports.sort_by_key(|(canonical, _)| canonical.0);
                let identity = imported.identity.as_ref().map(|identity| {
                    radix_hir_fhir::InterfaceLibraryIdentityWire {
                        provider: identity.provider.clone(),
                        package: identity.package.clone(),
                        module_path: identity.module_path.clone(),
                    }
                });
                let mut tensor_edge_policy_requirements: Vec<_> = imported
                    .tensor_edge_policy_requirements
                    .iter()
                    .map(|(&member, (function, requirements))| {
                        (
                            member,
                            radix_hir_fhir::TensorEdgePolicyFunctionRequirementsWire {
                                function: *function,
                                requirements: requirements
                                    .iter()
                                    .map(|req| radix_hir_fhir::TensorEdgePolicyRequirementWire {
                                        policy_type: req.policy_type,
                                        element_type: req.element_type,
                                        rank: req.rank,
                                    })
                                    .collect(),
                            },
                        )
                    })
                    .collect();
                tensor_edge_policy_requirements.sort_by_key(|(member, _)| member.0);
                let mut field_walk_templates: Vec<_> =
                    imported.field_walk_templates.keys().copied().collect();
                field_walk_templates.sort_by_key(|member| member.0);
                let mut air_callables: Vec<_> = imported.air_callables.iter().copied().collect();
                air_callables.sort_by_key(|member| member.0);
                let mut shader_contract_roles: Vec<_> = imported
                    .shader_contract_roles
                    .iter()
                    .map(|(&member, role)| (member, role.clone()))
                    .collect();
                shader_contract_roles.sort_by_key(|(member, _)| member.0);
                let module_deprecation = imported
                    .module_deprecation
                    .as_ref()
                    .map(crate::file_interface::InterfaceDeprecation::to_wire);
                let mut deprecated: Vec<_> = imported
                    .api_deprecated_exports
                    .iter()
                    .map(|(&member, dep)| (member, dep.to_wire()))
                    .collect();
                deprecated.sort_by_key(|(member, _)| member.0);
                let mut deprecated_members: Vec<_> = imported
                    .api_deprecated_members
                    .iter()
                    .map(|(&key, dep)| (key, dep.to_wire()))
                    .collect();
                deprecated_members.sort_by_key(|((owner, member), _)| (owner.0, member.0));
                (
                    ns,
                    FileInterfaceSnapshot {
                        eligibility_contracts,
                        device_contracts,
                        exports,
                        unavailable,
                        const_values,
                        const_members,
                        canonical_exports,
                        tensor_edge_policy_requirements,
                        field_walk_templates,
                        air_callables,
                        identity,
                        shader_contract_roles,
                        module_deprecation,
                        deprecated,
                        deprecated_members,
                    },
                )
            })
            .collect();
        file_interfaces.sort_by_key(|(ns, _)| ns.0);

        let mut used_namespaces: Vec<_> = self.namespaces.used.iter().copied().collect();
        used_namespaces.sort_by_key(|namespace| namespace.0);

        let mut imported_nominal_types = Vec::new();
        let mut ambiguous_imported_nominal_types = Vec::new();
        for ((kind, name), entry) in self.imported_nominals.legacy_entries() {
            let wire_kind = interface_nominal_kind_to_wire(kind);
            match entry {
                LegacyNominalEntry::Unique(ty) => {
                    imported_nominal_types.push(((wire_kind, name), ty));
                }
                LegacyNominalEntry::Ambiguous => {
                    ambiguous_imported_nominal_types.push((wire_kind, name));
                }
                LegacyNominalEntry::SnapshotAmbiguousWithType(ty) => {
                    imported_nominal_types.push(((wire_kind, name), ty));
                    ambiguous_imported_nominal_types.push((wire_kind, name));
                }
            }
        }
        imported_nominal_types
            .sort_by_key(|((kind, name), _)| (nominal_kind_wire_sort_key(*kind), name.0));
        ambiguous_imported_nominal_types
            .sort_by_key(|(kind, name)| (nominal_kind_wire_sort_key(*kind), name.0));

        let mut conversion_rows = self
            .declarations
            .conversion_rows
            .values()
            .flat_map(|rows| {
                // Preserve every enrollment, not just rows visible at the current frame. The
                // emission snapshot has no scope identity; restoring it cannot reproduce lexical
                // selection among user rows from different frames.
                rows.iter()
                    .map(|row| radix_hir_fhir::ConversionRowSnapshot {
                        source: row.pair.source,
                        destination: row.pair.destination,
                        fn_def_id: row.fn_def_id,
                        span: row.span,
                        builtin: row.builtin,
                    })
            })
            .collect::<Vec<_>>();
        // Scope is not serialized, so finish the key with the optional owner identity and span.
        conversion_rows.sort_by_key(|row| {
            (
                row.destination.0,
                row.source.0,
                row.builtin,
                row.fn_def_id.is_some(),
                row.fn_def_id.map_or(0, |def_id| def_id.0),
                row.span.start,
                row.span.end,
            )
        });

        let mut module_bindings: Vec<_> = self
            .symbols
            .values()
            .filter(|symbol| symbol.kind == SymbolKind::Module)
            .map(|symbol| (symbol.def_id, symbol.name))
            .collect();
        module_bindings.sort_by_key(|(def_id, _)| def_id.0);

        let mut selective_shader_contract_roles: Vec<_> = self
            .selective_imports
            .shader_contract_roles
            .iter()
            .map(|(id, role)| (*id, role.clone()))
            .collect();
        selective_shader_contract_roles.sort_by_key(|(id, _)| id.0);

        ResolverSnapshot {
            selective_shader_contract_roles,
            namespace_exports,
            file_interfaces,
            used_namespaces,
            imported_nominal_types,
            ambiguous_imported_nominal_types,
            conversion_rows,
            module_bindings,
        }
    }
}

impl Default for Resolver {
    /// Construct the same empty resolver as `Resolver::new`, without registering builtins.
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[path = "scope_proof_test.rs"]
mod scope_proof_test;

#[cfg(test)]
#[path = "scope/payload_binding_test.rs"]
mod payload_binding_test;
