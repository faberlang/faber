//! Portable declaration contracts for file-as-namespace imports.
//!
//! Export builders supply owned names, structural types, member contracts, and route facts in
//! `FileInterface`; this module converts between those snapshots and semantic arenas. It does not
//! discover files, analyze source, link definitions, or encode artifacts. Field-default HIR
//! transport is implemented by `InterfaceFieldDefault`; namespace installation and locale
//! projection belong to `Resolver` in `scope.rs`.
//!
//! Snapshot inputs must use finite, coherent type/index graphs and a matching interner and
//! resolver. Type snapshots replace arena-local type, index, symbol, and definition references
//! with owned data; imports rebuild them in the consumer's arenas. Nominal shells must be
//! registered before importing their payloads. A canonical nominal identity never falls back to
//! an unrelated short name. Parameter and argument order is significant; type-table constructors
//! may canonicalize other shapes. These records do not themselves validate declaration legality.
//!
//! Callable signatures cannot establish body eligibility, device roles, or body availability.
//! Declaration-aware producers attach those facts separately; import checks an attached
//! eligibility proof's signature/channel shape but does not reanalyze its body. Source channels
//! are markers, not embedded HIR, and canonical body bytes remain opaque here.
//!
//! Conversion returns `FileInterfaceError` for unsupported or unresolved facts rather than guessing
//! a type. Imports may extend the type/index arenas and interner before failing; there is no
//! rollback. No operation here emits diagnostics, reads files, or launches processes. `scope.rs`
//! decides which failed members to omit, and the semantic coordinator in `lib.rs` reports those
//! omissions before resolution, HIR lowering, and typechecking consume the installed contracts.

/// Portable field-default HIR with snapshot-local type and text slots.
pub use crate::file_interface_default::InterfaceFieldDefault;
/// Portable `field_walk_template` HIR with snapshot-local type and text slots.
pub use crate::file_interface_field_walk::InterfaceFieldWalkTemplate;
use crate::{
    FuncSig, GenericParamDescriptor, GenericParamSort, IndexExpr, IndexId, InstansPrecision,
    NumericWidth, ParamType, Primitive, Resolver, SemanticGenericParamDefault, SemanticMutability,
    SemanticParamMode, SymbolKind, Type, TypeId, TypeParamConstraint, TypeTable,
};
use radix_hir::DefId;
use radix_lexer::Interner;
use radix_syntax::GenericParamKind;
use radix_types::{
    BuiltinTensorEdgePolicy, FloatPolicy, PolicyDomain, SpaceAxisDomain, SpaceAxisValue,
    SpaceDomainSpec, SpacePredicateBinOp, SpacePredicateExpr, SpacePredicateProjectionStep,
    SpacePredicateUnOp,
};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[path = "file_interface_source.rs"]
pub mod source;
pub use source::{DeviceSourceBodies, DeviceSourceHelper};

/// Owned import surface for one file, independent of its semantic arenas.
///
/// Builders may extract this from syntax or analyzed HIR; presence alone is not proof that analysis
/// succeeded. Empty maps describe a file with no corresponding exports, gates, or served routes.
/// Public fields permit assembly by callers; they must keep map keys and contained names
/// consistent.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct FileInterface {
    /// Stable provider/package/module identity for locale projection.
    ///
    /// Import binding aliases are deliberately not part of this identity. A
    /// missing identity keeps canonical-name locale behavior and provides no module key for nominal
    /// registration. Nested nominal snapshots carry their own independent identity fields.
    pub identity: Option<InterfaceLibraryIdentity>,
    /// Live evidence supplied by the package linker from the actual producer analysis.
    /// Deliberately excluded from portable interfaces: a Source row is not a body provider.
    #[serde(skip)]
    pub device_source_bodies: Option<DeviceSourceBodies>,
    /// Canonical resolved file path for identity-less local imports, allowing
    /// multiple import bindings of the same local file (e.g. `import from "./schema" let schema`
    /// and `import from "./schema" let { Item }`) to unify their nominal shells instead of
    /// triggering false `NominalTypeAmbiguous` skips. Never serialized into portable artifacts.
    #[serde(skip)]
    pub source_alias_key: Option<std::path::PathBuf>,
    /// Public declarations keyed by their export spelling, in lexical key order.
    pub exports: BTreeMap<String, FileExport>,
    /// Exported functions marked `@ nondum`, keyed by export name.
    ///
    /// Retained for the importer's call and value-reference checks, rather than lost when the
    /// source declaration is unavailable. A missing key or empty vector supplies no gates. These
    /// are owned strings because the importer has a different interner.
    pub unavailable: BTreeMap<String, Vec<InterfaceUnavailable>>,
    /// Routes this file serves with `@ ad '<route>'` handlers, keyed by the
    /// exact route. Routes are program-wide facts independent of export
    /// visibility: a private handler still serves its route.
    pub routes: BTreeMap<String, RouteExport>,
    /// Associated-size requirements for interface exports. A missing key means
    /// metadata is unavailable; an empty row is a known-empty contract.
    pub assoc_size_requirements: BTreeMap<String, Vec<String>>,
    /// Checked associated-size supplies; a missing key denotes unavailable metadata.
    pub assoc_size_supplies: BTreeMap<String, Vec<InterfaceAssocSizeSupplyRow>>,
    /// Exported generic functions flagged `field_walk_template`, keyed by export name.
    ///
    /// `Some(template)` carries the portable HIR body for per-concrete-type instantiation at
    /// cross-package call sites; `None` marks a template whose body was not transported, which
    /// remains refused at cross-package call sites with `itera_campi_template_call_unresolved`.
    pub field_walk_templates: BTreeMap<String, Option<InterfaceFieldWalkTemplate>>,
    /// Consumer-visible and canonical names of exported functions assigned to `RadixLane::Air`.
    pub air_callables: BTreeSet<String>,
    /// Precomputed `comparable` typus-parameter flags for exported generic
    /// declarations (nominals and functions), keyed by export name.
    pub comparable_type_params: BTreeMap<String, Vec<bool>>,
    /// Declared parameter names for exported functions, keyed by export name.
    pub function_param_names: BTreeMap<String, Vec<String>>,
    /// Precomputed TypeScript runtime size parameters for exported generic
    /// functions whose bodies need an unwitnessed `size` parameter
    /// (`(index, name, whole_shape)`), keyed by export name.
    pub unbound_size_params: BTreeMap<String, Vec<(usize, String, bool)>>,
    /// Forwarded word-policy parameter positions, names, and intrinsic slots.
    pub word_policy_params: BTreeMap<String, Vec<(usize, String, radix_hir::WordPolicySlot)>>,
    /// `@ shader_contract "<role>"` roles of exported functions, keyed by export name.
    ///
    /// The role string is exporter metadata, not a validated contract signature. Consumers
    /// recognize a call by the imported function's resolved identity and read this role from it.
    pub shader_contract_roles: BTreeMap<String, String>,
    /// Module-level deprecation attached to `regio`, if any.
    pub module_deprecation: Option<InterfaceDeprecation>,
    /// Exported top-level declarations marked `@ faber deprecated`, keyed by export name.
    pub deprecated: BTreeMap<String, InterfaceDeprecation>,
    /// Exported type members (fields, methods, enum/union variants) marked `@ faber deprecated`,
    /// keyed by `(owner_type_name, member_name)`.
    pub deprecated_members: BTreeMap<(String, String), InterfaceDeprecation>,
}

/// Portable checked associated-size value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum InterfaceAssocSizeSupply {
    /// Natural literal.
    Literal(u64),
    /// Name of an owner size parameter.
    ParamRef(String),
}

/// Portable checked supply row.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InterfaceAssocSizeSupplyRow {
    /// Associated member name.
    pub name: String,
    /// Checked value.
    pub supply: InterfaceAssocSizeSupply,
}

impl FileInterface {
    /// Construct an identity-less interface with no exports, availability gates, or routes.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Insert by `export.name`, replacing any declaration with that name.
    ///
    /// Does not update availability or routes and does not validate the declaration.
    pub fn insert(&mut self, export: FileExport) {
        self.exports.insert(export.name.clone(), export);
    }

    /// Replace the module identity used by locale projection and return the interface.
    ///
    /// Existing nested nominal identities are not rewritten; builders must supply those separately.
    #[must_use]
    pub fn with_identity(mut self, identity: InterfaceLibraryIdentity) -> Self {
        self.identity = Some(identity);
        self
    }

    /// Return a copy with source byte spans and producer-local HIR IDs scrubbed
    /// so exported-interface digests ignore provider-body line shifts.
    #[must_use]
    pub fn normalized_for_digest(&self) -> Self {
        let mut copy = self.clone();
        copy.source_alias_key = None;
        for route in copy.routes.values_mut() {
            route.span = radix_lexer::Span::default();
        }
        for export in copy.exports.values_mut() {
            if let FileExportKind::Struct(structure) = &mut export.kind {
                for field in &mut structure.fields {
                    if let Some(default) = &mut field.default {
                        default.scrub_for_digest();
                    }
                }
            }
        }
        for template in copy.field_walk_templates.values_mut().flatten() {
            template.scrub_for_digest();
        }
        copy
    }
}

/// The `@ nondum [target] ["reason"]` gate of one exported function.
///
/// `target: None` means the function is unavailable on every target.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InterfaceUnavailable {
    /// Target selector text interpreted by the consumer; `None` applies to every target.
    pub target: Option<String>,
    /// Authored explanatory text; `None` means no reason was supplied.
    pub reason: Option<String>,
}

impl InterfaceUnavailable {
    /// Copy availability records in source order, resolving symbols through their owning interner.
    ///
    /// An empty input produces no gates; target spellings and reason text are not validated here.
    ///
    /// # Panics
    ///
    /// Panics if a target or reason symbol is out of range for `interner`.
    #[must_use]
    pub fn from_availability(
        availability: &[radix_hir::HirAvailability],
        interner: &Interner,
    ) -> Vec<Self> {
        availability
            .iter()
            .map(
                |radix_hir::HirAvailability::NotYet { target, reason }| Self {
                    target: target.map(|symbol| interner.resolve(symbol).to_owned()),
                    reason: reason.map(|symbol| interner.resolve(symbol).to_owned()),
                },
            )
            .collect()
    }

    /// The first gate in `gates` that applies on the target named by
    /// `matches_target`; a gate without a target applies everywhere.
    ///
    /// Returns `None` for an empty slice or no match. Slice order decides which reason wins when
    /// several gates apply; the predicate is not called for a target-less gate.
    #[must_use]
    pub fn applicable(gates: &[Self], matches_target: impl Fn(&str) -> bool) -> Option<&Self> {
        gates
            .iter()
            .find(|gate| gate.target.as_deref().is_none_or(&matches_target))
    }
}

/// The `@ faber deprecated` (`la`: `@ faber obsoletum`) metadata of one exported module, item,
/// or member, carried across package boundaries.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct InterfaceDeprecation {
    /// Optional version introduced (`since` / `ex`).
    pub since: Option<String>,
    /// Optional human explanation (`note` / `ratio`).
    pub note: Option<String>,
    /// Optional replacement hint (`replace` / `pro`).
    pub replace: Option<String>,
    /// Optional target retirement edition name (`retired` / `finis`).
    pub retired: Option<String>,
}

impl InterfaceDeprecation {
    /// Resolve a lowered [`radix_hir::HirDeprecation`] into owned strings via its interner.
    #[must_use]
    pub fn from_hir(dep: &radix_hir::HirDeprecation, interner: &Interner) -> Self {
        Self {
            since: dep.since.map(|sym| interner.resolve(sym).to_owned()),
            note: dep.note.map(|sym| interner.resolve(sym).to_owned()),
            replace: dep.replace.map(|sym| interner.resolve(sym).to_owned()),
            retired: dep.retired.map(|sym| interner.resolve(sym).to_owned()),
        }
    }
}

/// Delivery shape recorded for an `@ ad` route handler; this enum does not execute it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize)]
pub enum RouteHandlerKind {
    /// Synchronous handler: at most one normal reply item, then completion.
    Sync,
    /// `… fiet T` — as `Sync`, produced by an async task.
    Async,
    /// `… fiunt T` — one `item` per yield, then `done`.
    Cursor,
    /// `… fient T` — as `Cursor`, produced by an async task.
    AsyncCursor,
}

/// One route served by a `@ ad '<route>'` handler in an analyzed file.
///
/// `opener` is the caller-sent type `O` (`None` = `nihil`, a zero-parameter handler); `reply` comes
/// from its declared return annotation, not an inferred body result.
/// `passes::routes::route_exports` collects these after handler legality checks. The record
/// itself does not check route syntax, duplicate routes, or handler arity.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct RouteExport {
    /// Exact route spelling, also used as the key in `FileInterface::routes`.
    pub route: String,
    /// Handler function name in its defining module (no export required).
    pub handler: String,
    /// Caller-sent type; `None` means no opener parameter (the `nihil` opener).
    pub opener: Option<InterfaceTypeSnapshot>,
    /// Declared reply type; `None` means `vacuum` or no return annotation, delivering only `done`.
    pub reply: Option<InterfaceTypeSnapshot>,
    /// Declared failure payload, or `None` when omitted.
    pub error: Option<InterfaceTypeSnapshot>,
    /// Synchronous/asynchronous and single-item/generator posture of the handler.
    pub kind: RouteHandlerKind,
    /// Whether the handler declares a `⇥ E` failure channel (always `true` for `external` routes).
    pub failable: bool,
    /// Whether this declaration is a bodiless host-route contract (`answer ... external`)
    /// rather than an in-Faber handler implementation.
    pub external: bool,
    /// Source byte span of the `@ ad` annotation in the defining file, not a consumer-local span.
    pub span: radix_lexer::Span,
}

/// Portable identity for one library module's public interface.
///
pub use radix_types::{InterfaceLibraryIdentity, InterfaceMemberKind};

/// One top-level public export from a file interface.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct FileExport {
    /// Export spelling used as the key by `FileInterface::insert`.
    pub name: String,
    /// Portable declaration payload; no producer-local definition ID is retained.
    pub kind: FileExportKind,
}

/// Public declaration kinds that can appear in a file interface.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum FileExportKind {
    /// A callable signature, with declaration-only metadata when supplied by the builder.
    Function(InterfaceCallable),
    /// A transparent alias body and its ordered generic parameters.
    TypeAlias(InterfaceAliasExport),
    /// A struct's construction, conformance, and receiver-member contracts.
    Struct(InterfaceStructExport),
    /// An enum or union identity with variants and any shared fields.
    Enum(InterfaceNominalExport),
    /// A contract nominal with its method requirements.
    Interface(InterfaceNominalExport),
    /// Constant type and optional folded scalar, text, or flat-list value. `None` means no folded
    /// value was attached; a consumer cannot treat that export as a known compile-time value.
    Const(InterfaceTypeSnapshot, Option<InterfaceConstValue>),
    /// Computational space declaration (`spatium`) with ordered axes and methods.
    Space(InterfaceSpaceExport),
}

/// One exported axis of a computational space declaration.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceSpaceAxis {
    /// Coordinate name in its home module.
    pub name: String,
    /// Coordinate type.
    pub ty: InterfaceTypeSnapshot,
}

/// One exported zero-argument method of a computational space declaration.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceSpaceMethod {
    /// Method name in its home module.
    pub name: String,
    /// Result type.
    pub ret: InterfaceTypeSnapshot,
}

/// Portable reference to a unit enum variant used as a constant axis value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InterfaceSpaceEnumVariant {
    /// Enclosing enum nominal identity.
    pub enum_type: InterfaceNominalType,
    /// Variant name within the enum.
    pub variant_name: String,
}

/// Portable compile-time value in a space axis domain or predicate.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum InterfaceSpaceAxisValue {
    /// Exact integer constant.
    Int(i128),
    /// Parameter-dependent natural expression.
    SizeExpr(InterfaceIndexSnapshot),
    /// Canonicalized finite IEEE-754 float bits.
    FloatBits(u64),
    /// Boolean literal value.
    Bool(bool),
    /// String or ASCII literal text.
    Text(String),
    /// Unit enum variant value.
    EnumVariant(InterfaceSpaceEnumVariant),
    /// Explicit `nil` literal.
    Nil,
    /// Structured point coordinate belonging to a nested space domain.
    Point {
        /// Space domain identity.
        space: InterfaceSpaceRef,
        /// Inner coordinate values in declaration order.
        coordinates: Vec<InterfaceSpaceAxisValue>,
    },
}

/// Portable finite domain representation of one `spatium` axis.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum InterfaceSpaceAxisDomain {
    /// Explicit finite ordered coordinate list.
    Values(Vec<InterfaceSpaceAxisValue>),
    /// Bounded integer range (`start ‥ end [per step]` or `start … end [per step]`).
    IntRange {
        /// Lower bound expression.
        start: InterfaceSpaceAxisValue,
        /// Upper bound expression.
        end: InterfaceSpaceAxisValue,
        /// `true` for inclusive (`…`), `false` for exclusive (`‥`).
        inclusive: bool,
        /// Positive integer stride.
        step: u64,
    },
    /// Named ordinary space domain supplying finite point coordinates.
    Space(InterfaceSpaceRef),
}

/// One portable projection step along a nested point path inside an exported predicate.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum InterfaceSpacePredicateProjectionStep {
    /// Inner coordinate axis selected by zero-based declaration order.
    Axis {
        /// Zero-based declaration order inside the current inner domain.
        order: u32,
        /// Inner axis coordinate name in its home module.
        name: String,
    },
    /// Zero-argument inner point method selected by zero-based declaration order.
    Method {
        /// Zero-based declaration order inside the current inner domain.
        order: u32,
        /// Inner method name in its home module.
        name: String,
    },
}

/// Portable normalized membership predicate expression for an exported `spatium`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum InterfaceSpacePredicateExpr {
    /// Constant scalar or `size`-parameterized value.
    Value(InterfaceSpaceAxisValue),
    /// Axis coordinate reference by zero-based declaration order (`0..axes.len()`).
    Axis(u32),
    /// Typed projection path starting from an outer coordinate axis (`0..axes.len()`).
    Projection {
        /// Outer coordinate axis index (zero-based declaration order).
        axis: u32,
        /// Non-empty sequence of inner axis or zero-argument method steps.
        steps: Vec<InterfaceSpacePredicateProjectionStep>,
        /// Resolved static result type of the full projection path.
        ty: InterfaceTypeSnapshot,
    },
    /// Unary operator application.
    Unary {
        /// Unary operator.
        op: SpacePredicateUnOp,
        /// Operand expression.
        operand: Box<Self>,
    },
    /// Binary operator application.
    Binary {
        /// Binary operator.
        op: SpacePredicateBinOp,
        /// Left operand expression.
        lhs: Box<Self>,
        /// Right operand expression.
        rhs: Box<Self>,
    },
    /// Static integer range membership (`value ∈ start‥end [per step]` or `∉`).
    InRange {
        /// Candidate scalar expression.
        value: Box<Self>,
        /// Range lower bound expression.
        start: Box<Self>,
        /// Range upper bound expression.
        end: Box<Self>,
        /// `true` for inclusive (`…`), `false` for exclusive (`‥`).
        inclusive: bool,
        /// Positive integer stride.
        step: u64,
        /// `true` for `∉`, `false` for `∈`.
        negated: bool,
    },
    /// Static finite list membership (`value ∈ [e1, e2, ...]` or `∉`).
    InList {
        /// Candidate scalar expression.
        value: Box<Self>,
        /// Candidate set elements.
        elements: Vec<Self>,
        /// `true` for `∉`, `false` for `∈`.
        negated: bool,
    },
}

/// Portable checked metadata for one axis of an exported `spatium`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceSpaceDomainAxis {
    /// Coordinate name in its home module.
    pub name: String,
    /// Canonical source member identity, if the defining module is known.
    pub origin: Option<radix_types::space::SpaceMemberOrigin>,
    /// Resolved coordinate type.
    pub ty: InterfaceTypeSnapshot,
    /// Finite domain definition (values list or bounded integer range).
    pub domain: InterfaceSpaceAxisDomain,
    /// Symbolic or concrete axis cardinality.
    pub extent: InterfaceIndexSnapshot,
    /// Whether runtime duplicate checking is required for symbolic list elements.
    pub requires_runtime_uniqueness_check: bool,
}

/// Portable checked metadata for one zero-argument method of an exported `spatium`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceSpaceDomainMethod {
    /// Method name in its home module.
    pub name: String,
    /// Canonical source member identity, if the defining module is known.
    pub origin: Option<radix_types::space::SpaceMemberOrigin>,
    /// Resolved result type.
    pub return_ty: InterfaceTypeSnapshot,
    /// Axis dependencies encoded as zero-based axis ordinals (`0..axes.len()`).
    pub axis_deps: Vec<u32>,
    /// Original size parameter names and specialized index expressions.
    pub size_bindings: Vec<(String, InterfaceIndexSnapshot)>,
}

/// Portable checked domain specification for an exported `spatium` (base or derived).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceSpaceDomain {
    /// Generic parameter names in declaration order (e.g. `[Side]`).
    pub type_param_names: Vec<String>,
    /// Checked axes in declaration order.
    pub axes: Vec<InterfaceSpaceDomainAxis>,
    /// Checked zero-argument methods in declaration order with axis dependencies.
    pub methods: Vec<InterfaceSpaceDomainMethod>,
    /// Normalized static membership predicate (`Bool(true)` when unconstrained).
    pub predicate: InterfaceSpacePredicateExpr,
}

/// Portable generic/witness parameter of an exported space family.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InterfaceSpaceFamilyParam {
    /// Declared parameter spelling (used for diagnostics and display).
    pub name: String,
    /// Explicit `space`/`point` witness kind when authored.
    pub kind: Option<radix_syntax::SpaceParamKind>,
    /// Whether this parameter is a compile-time `size` witness.
    pub is_size: bool,
}

/// Portable immutable value parameter of an exported space family.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceSpaceValueParam {
    /// Declared parameter spelling (used for diagnostics and display).
    pub name: String,
    /// Declared parameter type, with generic `space T` witnesses encoded as
    /// [`InterfaceSpaceRef::Param`] rather than producer `DefId`s or nominal names.
    pub ty: InterfaceTypeSnapshot,
    /// Whether the family body references this value parameter.
    pub used: bool,
}

/// Portable binder reference inside a normalized dependent space expression.
/// Never carries a producer `DefId`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum InterfaceSpaceBoundBinder {
    /// Immutable family value parameter identified by zero-based position.
    ValueParam {
        /// Zero-based position in the enclosing family's `value_params`.
        index: u32,
    },
    /// Strictly earlier coordinate axis identified by zero-based declaration order.
    Axis {
        /// Zero-based declaration order inside the enclosing space's `axes`.
        order: u32,
    },
}

/// Portable pure, deterministic expression admitted in dependent axis domains
/// and family membership filters.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum InterfaceSpaceBoundExpr {
    /// Compile-time constant scalar or `size`-parameterized value.
    Value(InterfaceSpaceAxisValue),
    /// Reference to an immutable value parameter or strictly earlier axis.
    Binder(InterfaceSpaceBoundBinder),
    /// Typed projection path from a point-valued binder through inner axes and pure methods.
    Projection {
        /// Root binder reference.
        binder: InterfaceSpaceBoundBinder,
        /// Non-empty inner axis/method projection path.
        steps: Vec<InterfaceSpacePredicateProjectionStep>,
        /// Resolved result type of the projection.
        ty: InterfaceTypeSnapshot,
    },
    /// Unary scalar or boolean operator.
    Unary {
        /// Unary operator.
        op: SpacePredicateUnOp,
        /// Operand expression.
        operand: Box<InterfaceSpaceBoundExpr>,
    },
    /// Binary scalar or boolean operator.
    Binary {
        /// Binary operator.
        op: SpacePredicateBinOp,
        /// Left operand expression.
        lhs: Box<InterfaceSpaceBoundExpr>,
        /// Right operand expression.
        rhs: Box<InterfaceSpaceBoundExpr>,
    },
    /// Static finite integer range membership (`value ∈ start‥end [per step]` or `∉`).
    InRange {
        /// Candidate scalar expression.
        value: Box<InterfaceSpaceBoundExpr>,
        /// Lower bound expression.
        start: Box<InterfaceSpaceBoundExpr>,
        /// Upper bound expression.
        end: Box<InterfaceSpaceBoundExpr>,
        /// `true` for inclusive (`…`), `false` for exclusive (`‥`).
        inclusive: bool,
        /// Positive integer stride.
        step: u64,
        /// `true` for `∉`, `false` for `∈`.
        negated: bool,
    },
    /// Static finite list membership (`value ∈ [e1, e2, ...]` or `∉`).
    InList {
        /// Candidate scalar expression.
        value: Box<InterfaceSpaceBoundExpr>,
        /// Candidate set elements.
        elements: Vec<InterfaceSpaceBoundExpr>,
        /// `true` for `∉`, `false` for `∈`.
        negated: bool,
    },
}

/// Portable finite domain of a dependent axis.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum InterfaceDependentAxisDomain {
    /// Explicit finite ordered coordinate list.
    Values(Vec<InterfaceSpaceBoundExpr>),
    /// Bounded integer range with finite (possibly dependent) endpoints.
    IntRange {
        /// Lower bound expression.
        start: InterfaceSpaceBoundExpr,
        /// Upper bound expression.
        end: InterfaceSpaceBoundExpr,
        /// `true` for inclusive (`…`), `false` for exclusive (`‥`).
        inclusive: bool,
        /// Positive integer stride.
        step: u64,
    },
    /// Admitted finite ordinary space or mapping domain supplying point coordinates.
    Space(InterfaceSpaceRef),
}

/// Portable normalized dependent axis descriptor.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceDependentAxis {
    /// Axis coordinate name.
    pub name: String,
    /// Resolved coordinate element type.
    pub ty: InterfaceTypeSnapshot,
    /// Normalized domain definition.
    pub domain: InterfaceDependentAxisDomain,
    /// Distinct binders referenced by this axis's domain in discovery order.
    pub deps: Vec<InterfaceSpaceBoundBinder>,
}

/// Portable normalized dependent space body stored on [`InterfaceSpaceFamily`] and
/// [`InterfaceSpaceBinderFiber::Family`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceDependentSpace {
    /// Compile-time generic parameter names in declaration order.
    pub type_param_names: Vec<String>,
    /// Axes in declaration order (`0..axes.len()`).
    pub axes: Vec<InterfaceDependentAxis>,
    /// Normalized membership predicate (`Bool(true)` when unconstrained).
    pub predicate: InterfaceSpaceBoundExpr,
    /// Distinct family value-parameter positions referenced anywhere in axes or predicate.
    pub value_param_deps: Vec<u32>,
}

/// Portable body reference of a dependent sum (`∑`) or product (`∏`) binder.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum InterfaceSpaceBinderBody {
    /// Ordinary space reference (constant space, product, mapping, nested binder, etc.).
    Ref(InterfaceSpaceRef),
    /// Applied space family inside the binder body (`F(t)`).
    Apply {
        /// Base family space reference (e.g., `Roster` or `Worker<size 8>`).
        base: InterfaceSpaceRef,
        /// Source byte span `(start, end)` of the application expression.
        span: (u32, u32),
    },
}

/// Portable resolved fiber descriptor for a dependent binder body.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum InterfaceSpaceBinderFiber {
    /// Constant fiber space reference independent of the binder variable.
    Constant(InterfaceSpaceRef),
    /// Family whose definition is provably independent of its value parameter.
    ConstantDomain {
        /// Canonical root family nominal identity.
        root: InterfaceNominalType,
        /// Pre-bound generic/size arguments accumulated through partial aliases.
        generic_args: Vec<InterfaceAppliedArg>,
        /// Specialized local domain shared by all base points.
        domain: InterfaceSpaceDomain,
    },
    /// Dependent family applied directly to the binder variable (`t`).
    Family {
        /// Canonical root family nominal identity.
        root: InterfaceNominalType,
        /// Pre-bound generic/size arguments accumulated through partial aliases.
        generic_args: Vec<InterfaceAppliedArg>,
        /// Normalized dependent domain specification (already specialized for `generic_args`).
        dependent_domain: Option<InterfaceDependentSpace>,
        /// Value parameter index receiving the binder point.
        binder_param_index: usize,
        /// Value parameter type expected for the binder point.
        binder_param_ty: InterfaceTypeSnapshot,
    },
    /// Nested dependent binder body (`∑`/`∏` inside `∑`/`∏`).
    Nested,
}

/// Portable descriptor for an exported dependent sum (`∑`) or product (`∏`) binder space.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceSpaceBinder {
    /// Whether this binder is a dependent sum (`∑`) or product (`∏`).
    pub op: radix_syntax::SpaceBinderOp,
    /// Resolved base domain space reference (`B`).
    pub domain: InterfaceSpaceRef,
    /// Declared binder parameter spelling (`t`).
    pub binder_name: String,
    /// Fiber domain body (`F(t)` or constant `C`).
    pub body: InterfaceSpaceBinderBody,
    /// Resolved fiber classification.
    pub body_fiber: Option<InterfaceSpaceBinderFiber>,
    /// Source byte span `(start, end)` of the binder expression.
    pub span: (u32, u32),
}

/// Portable checked signature and partial-alias metadata for an exported space family.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceSpaceFamily {
    /// Canonical root family declaration identity (never a producer `DefId`).
    pub root: InterfaceNominalType,
    /// Pre-bound generic/size/witness arguments accumulated by partial specialization aliases.
    pub partial_args: Vec<InterfaceAppliedArg>,
    /// Remaining generic/witness parameters awaiting specialization at this family head.
    pub params: Vec<InterfaceSpaceFamilyParam>,
    /// Remaining immutable value parameters awaiting application.
    pub value_params: Vec<InterfaceSpaceValueParam>,
    /// Checked domain when independent of all value arguments (after generic specialization).
    pub constant_domain: Option<InterfaceSpaceDomain>,
    /// Normalized dependent body when the family references value parameters or earlier axes.
    pub dependent_domain: Option<InterfaceDependentSpace>,
}

/// Portable contract for an exported `spatium` declaration.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceSpaceExport {
    /// Declaration name in its home module.
    pub name: String,
    /// Ordered generic parameters (`typus`/`magnitudo`); empty when non-generic.
    pub params: Vec<InterfaceGenericParam>,
    /// Declaration-ordered `space`/`point` witness kinds parallel to `params`.
    /// Empty when no witness kinds are attached.
    pub witness_kinds: Vec<Option<radix_syntax::SpaceParamKind>>,
    /// Immutable value parameters awaiting application; empty for non-family spaces.
    pub value_params: Vec<InterfaceSpaceValueParam>,
    /// Ordered coordinate axes in declaration order; empty for derived spaces.
    pub axes: Vec<InterfaceSpaceAxis>,
    /// Zero-argument methods in declaration order; empty for derived spaces.
    pub methods: Vec<InterfaceSpaceMethod>,
    /// Whether this space is a derived domain algebra declaration (`spatium Name = ...`).
    pub is_derived: bool,
    /// Checked domain facts (finite axes, extents, method axis dependencies, predicate), when available.
    pub domain: Option<InterfaceSpaceDomain>,
    /// Portable semantic mapping identity, when this declaration denotes a function space.
    pub mapping: Option<InterfaceSpaceMapping>,
    /// Ordered descriptor for a declared relation domain.
    pub relation: Option<InterfaceSpaceRef>,
    /// Portable space-family / partial-alias contract, when this declaration is parameterized.
    pub family: Option<InterfaceSpaceFamily>,
    /// Portable dependent sum (`∑`) or product (`∏`) binder contract.
    pub binder: Option<InterfaceSpaceBinder>,
}

/// Portable mapping operands and alias identity.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceSpaceMapping {
    /// Declaration parameter names in order.
    pub type_param_names: Vec<String>,
    /// Input space.
    pub domain: InterfaceSpaceRef,
    /// Output space.
    pub codomain: InterfaceSpaceRef,
    /// Authoritative aliased reference, if any.
    pub alias: Option<InterfaceSpaceRef>,
}

/// Folded compile-time value of an exported constant: the scalar or text the
/// exporter's initializer evaluates to (the `statica` fold domain), or an
/// ordered list literal whose elements all fold to scalars or text.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum InterfaceConstValue {
    /// Folded integer value, without a target-specific representation.
    Int(i128),
    /// Folded floating-point value.
    Float(f64),
    /// Folded boolean value.
    Bool(bool),
    /// Owned text, not a producer-interner symbol.
    Text(String),
    /// A list constant's elements in source order; empty is an empty list.
    /// Export folders produce scalar/text elements only and refuse nested lists. The recursive
    /// Rust enum itself does not enforce that restriction on manually constructed values.
    List(Vec<InterfaceConstValue>),
}

/// Type-alias export: ordered declaration parameters plus the resolved body.
///
/// Parameter kinds and declaration order direct application checking without guessing from names.
/// The body is structural: snapshotting a semantic alias follows its resolved target.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceAliasExport {
    /// Declaration name in its home module.
    pub name: String,
    /// Declaration-order parameters; empty for a non-generic alias.
    pub params: Vec<InterfaceGenericParam>,
    /// Resolved alias target, retaining references to declared parameters by name.
    pub body: InterfaceTypeSnapshot,
}

/// One ordered generic-declaration parameter carried by a type export.
///
/// Carries optional default and scoped policy domain alongside name and kind so
/// importers can fill omitted trailing arguments and enforce policy domains on
/// applied nominal types.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceGenericParam {
    /// Parameter spelling used by references in the exported body.
    pub name: String,
    /// Whether application expects a type, natural-number size, or policy argument.
    pub kind: GenericParamKind,
    /// Declaration-time default, or `None` when no default was attached.
    pub default: Option<InterfaceGenericParamDefault>,
    /// Resolved scoped policy domain as bare member spellings, or `None` when
    /// the parameter's policy words are unrestricted.
    pub domain: Option<Vec<String>>,
    /// Whether `domain` holds authored enum member identities (`via P ∈ MyEnum`)
    /// rather than listed reduction identities (`via P ∈ [a, b]`); `false` when
    /// `domain` is `None`.
    pub domain_named: bool,
}

impl InterfaceGenericParam {
    /// Construct a default-free, domain-free generic parameter.
    #[must_use]
    pub fn new(name: impl Into<String>, kind: GenericParamKind) -> Self {
        Self {
            name: name.into(),
            kind,
            default: None,
            domain: None,
            domain_named: false,
        }
    }

    /// Copy kinds in declaration order; an empty declaration produces an empty list.
    #[must_use]
    pub fn kinds(params: &[Self]) -> Vec<GenericParamKind> {
        params.iter().map(|param| param.kind).collect()
    }
}

/// Struct declaration contract needed by importers to validate struct literals
/// and receiver method calls without copying source declarations into the
/// importing unit.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceStructExport {
    /// Whether the declaration opts into typed JSON conversion.
    pub is_json: bool,
    /// Contracts the genus names in its `implet` clause, each as a portable
    /// nominal (applied to its arguments when the contract is generic). The
    /// importer installs them as the struct's declared conformance; without
    /// them an imported genus has no declared conformance from this interface. Empty means none
    /// were attached; a builder may omit entries it cannot snapshot.
    pub implements: Vec<InterfaceTypeSnapshot>,
    /// Struct declaration name in its home module.
    pub name: String,
    /// Ordered generic-declaration parameters (`typus`/`magnitudo`); empty if non-generic.
    pub params: Vec<InterfaceGenericParam>,
    /// Fields in declaration order, including non-public members needed for construction checks.
    pub fields: Vec<InterfaceStructField>,
    /// Inherent methods (`genus` methods) remapped like interface methods,
    /// each with its member visibility; empty when none are exported.
    pub methods: Vec<InterfaceMethodExport>,
    /// Annotation schema, when the builder attached one for an `@ annotatio` genus.
    /// `None` supplies no annotation contract; presence is not inferred from the genus name.
    pub annotation_contract: Option<InterfaceAnnotationContract>,
}

/// Portable annotation-contract schema exported with a genus.
///
/// Importers install this into the annotation-contract registry so applications
/// can resolve without re-reading the exporter's source AST.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InterfaceAnnotationContract {
    /// Attachment target token (`functio` in v1).
    pub target: String,
    /// Schema fields in declaration order; empty for a marker annotation with no payload.
    pub fields: Vec<InterfaceAnnotationContractField>,
    /// Qualified portable identity for the contract declaration.
    ///
    /// Provider/package/module/export components allow importers and frameworks
    /// to match contracts without relying on unit-local `DefId` values.
    /// `None` means the builder supplied no qualified identity context.
    pub qualified_identity: Option<InterfaceQualifiedIdentity>,
}

/// Portable provider/package/module/export identity for cross-unit handoff.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub struct InterfaceQualifiedIdentity {
    /// Stable provider identifier, independent of a consumer's import alias.
    pub provider: String,
    /// Package component, or `None` when the provider has no package layer.
    pub package: Option<String>,
    /// Ordered module path components; empty identifies the provider/package root.
    pub module_path: Vec<String>,
    /// Public declaration spelling within the identified module.
    pub export_name: String,
}

/// One portable field in an exported annotation-contract schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InterfaceAnnotationContractField {
    /// Annotation payload field name.
    pub name: String,
    /// Scalar type spelling (`textus`, `numerus`, `fractus`, `bivalens`).
    pub ty: String,
    /// Whether an annotation application may omit this field.
    pub optional: bool,
}

/// Construction and access contract for one struct, shared, or variant-payload field.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceStructField {
    /// Field spelling in the declaration's namespace.
    pub name: String,
    /// Declared field type, remapped before the default expression is imported.
    pub ty: InterfaceTypeSnapshot,
    /// Whether the field is a `sponte` slot, rather than merely defaulted.
    pub optional: bool,
    /// Whether construction must supply this field; analyzed struct builders set this when the
    /// field is neither `sponte` nor initialized.
    pub required: bool,
    /// Portable initializer for imported construction or static-field reads.
    /// `None` means no usable initializer was attached, not necessarily that source had none.
    pub default: Option<InterfaceFieldDefault>,
    /// Authored genus field modifier; `None` for unmarked and variant/union payload fields.
    pub modifier: Option<radix_syntax::FieldModifier>,
    /// Member visibility; `Public` for unmarked and variant/union payload fields.
    /// Private fields still cross so construction and access checks can identify them by name.
    pub visibility: radix_syntax::MemberVisibility,
}

/// Enum/union or contract declaration surface, including members needed by imported uses.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceNominalExport {
    /// Nominal declaration name in its home module.
    pub name: String,
    /// Ordered generic-declaration parameters (`typus`/`magnitudo`); empty if non-generic.
    pub params: Vec<InterfaceGenericParam>,
    /// Receiver signatures or contract requirements; empty when there are none.
    pub methods: Vec<InterfaceMethodExport>,
    /// Enum variant declarations (name + optional payload fields). Carried
    /// across the import boundary so consumers can reference library enum
    /// variants as values and construct them; empty for a contract declaration.
    pub variants: Vec<InterfaceEnumVariant>,
    /// Union `@ commune` fields shared by every variant. Empty for `ordo`
    /// members and unions without a commune region. Member access on the
    /// imported union type (`e.message`) reads this table, not variant
    /// payloads.
    pub shared_fields: Vec<InterfaceStructField>,
    /// Compiler contract role an implendum carries through
    /// `@ radix contract "<role>"`: `"ordering"` marks Norma's `Orderable`.
    /// `None` when no compiler contract role was attached.
    pub radix_contract: Option<String>,
}

/// One enum variant carried by an [`InterfaceNominalExport`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceEnumVariant {
    /// Variant spelling within its owning enum or union.
    pub name: String,
    /// Payload fields in declaration order; empty for unit variants.
    pub fields: Vec<InterfaceStructField>,
}

/// Receiver-call contract and availability for one named member.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceMethodExport {
    /// Method spelling within its owning type.
    pub name: String,
    /// Signature with receiver/parameter shape supplied by the export builder.
    pub callable: InterfaceCallable,
    /// Member visibility of a `genus` method; `Public` for contract and nominal methods.
    pub visibility: radix_syntax::MemberVisibility,
    /// `@ nondum` gates of a `genus` method; empty for an available method.
    /// Carried in memory only, like [`FileInterface::unavailable`].
    pub unavailable: Vec<InterfaceUnavailable>,
}

/// Structural type tree independent of a producer's type and symbol arenas.
///
/// Tuple elements and applied arguments are positional; record keys are owned spellings in sorted
/// order. Nominal leaves need the consumer's resolver, but no variant carries a producer `DefId`.
/// This is not a lossless type codec: aliases expand, interval steps are omitted, and bounded text
/// and ASCII types have no supported snapshot. Import uses type-table constructors, which can
/// canonicalize a bounded `b8` list into a byte-buffer type, reduce a full-width integer range,
/// or sort union/intersection members by consumer-local type ID.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum InterfaceTypeSnapshot {
    /// A primitive semantic kind, with no arena references.
    Primitive(Primitive),
    /// A compiler-known tensor boundary policy selector.
    TensorEdgePolicy(BuiltinTensorEdgePolicy),
    /// Unbounded list of the child element type.
    Array(Box<InterfaceTypeSnapshot>),
    /// List element type and capacity index. A raw `b8` element imports through the type-table
    /// constructor as `BoundedOcteti`, preserving the byte-buffer carrier.
    BoundedArray(Box<InterfaceTypeSnapshot>, InterfaceIndexSnapshot),
    /// List element type and inclusive length range; `max: None` leaves the upper end unbounded.
    RangedArray {
        /// Type of each list element.
        element: Box<InterfaceTypeSnapshot>,
        /// Inclusive minimum length.
        min: u64,
        /// Inclusive maximum length, or `None` for an unbounded upper end.
        max: Option<u64>,
    },
    /// Unbounded FIFO container of the child type.
    Queue(Box<InterfaceTypeSnapshot>),
    /// FIFO element type and capacity index, in that order.
    BoundedQueue(Box<InterfaceTypeSnapshot>, InterfaceIndexSnapshot),
    /// Unbounded LIFO container of the child type.
    Stack(Box<InterfaceTypeSnapshot>),
    /// LIFO element type and capacity index, in that order.
    BoundedStack(Box<InterfaceTypeSnapshot>, InterfaceIndexSnapshot),
    /// Map key and value types, in that order.
    Map(Box<InterfaceTypeSnapshot>, Box<InterfaceTypeSnapshot>),
    /// Ledger key and value types, in that order.
    Ledger(Box<InterfaceTypeSnapshot>, Box<InterfaceTypeSnapshot>),
    /// Structural record fields keyed by owned label spelling; empty is an empty record.
    Record(BTreeMap<String, InterfaceTypeSnapshot>),
    /// Set of the child element type.
    Set(Box<InterfaceTypeSnapshot>),
    /// Asynchronous result with only a success type.
    Promissum(Box<InterfaceTypeSnapshot>),
    /// Asynchronous success and alternate-exit types, in that order.
    PromissumFailable(Box<InterfaceTypeSnapshot>, Box<InterfaceTypeSnapshot>),
    /// Synchronous cursor item type.
    Cursor(Box<InterfaceTypeSnapshot>),
    /// Asynchronous cursor item and alternate-exit types, in that order.
    AsyncCursor(Box<InterfaceTypeSnapshot>, Box<InterfaceTypeSnapshot>),
    /// Dense tensor element type and shape index.
    Tensor(Box<InterfaceTypeSnapshot>, InterfaceIndexSnapshot),
    /// Vector element type and width index.
    Vector(Box<InterfaceTypeSnapshot>, InterfaceIndexSnapshot),
    /// Matrix element type and shape index.
    Matrix(Box<InterfaceTypeSnapshot>, InterfaceIndexSnapshot),
    /// Sparse tensor element type and shape index.
    Sparsa(Box<InterfaceTypeSnapshot>, InterfaceIndexSnapshot),
    /// Atomic cell containing the child type.
    Atomic(Box<InterfaceTypeSnapshot>),
    Complex(Box<InterfaceTypeSnapshot>),
    /// Interval bound type only; import reconstructs step one, regardless of the producer step.
    Intervallum(Box<InterfaceTypeSnapshot>),
    /// Numeric primitive family and fixed width, copied without revalidating their combination.
    SizedNumeric(Primitive, NumericWidth),
    /// Raw bits at the stated width.
    Bits(radix_types::BitsWidth),
    /// 4 KiB page-aligned buffer family (`paginae[N]` / `p1`–`p32`).
    Pages(InterfaceIndexSnapshot),
    /// Wrapping integer word at the stated width.
    ModularWord(NumericWidth),
    /// Saturating integer word at the stated width.
    SaturatingWord(NumericWidth),
    /// Integer policy, width, and inclusive value bounds; legality is established upstream.
    RangedInt {
        /// Overflow policy associated with the range.
        policy: radix_types::IntPolicy,
        /// Underlying integer word width.
        width: NumericWidth,
        /// Inclusive lower value bound.
        lo: i128,
        /// Inclusive upper value bound.
        hi: i128,
    },
    /// Floating-point overflow policy and width.
    PolicyFloat(FloatPolicy, NumericWidth),
    /// Instant type at the stated precision.
    SizedInstans(InstansPrecision),
    /// Optional child type; retains the semantic wrapper rather than spelling a union.
    Option(Box<InterfaceTypeSnapshot>),
    /// Access/ownership posture and referenced type, in that order.
    Ref(SemanticMutability, Box<InterfaceTypeSnapshot>),
    /// Nested callable signature; declaration-only metadata is not inferred from a `FuncSig`.
    Func(InterfaceCallable),
    /// Declared type parameter identified by spelling, not a producer symbol.
    Param(String),
    /// Generic base and declaration-order kinded arguments; no argument-kind checking occurs here.
    Applied(Box<InterfaceTypeSnapshot>, Vec<InterfaceAppliedArg>),
    /// Union members in stored order; this transport does not normalize or validate the list.
    Union(Vec<InterfaceTypeSnapshot>),
    /// Intersection members in stored order, kept distinct from a union.
    Intersection(Vec<InterfaceTypeSnapshot>),
    /// Tuple elements in positional order; empty represents a zero-element tuple.
    Tuple(Vec<InterfaceTypeSnapshot>),
    /// Compiler-owned nominal whose declaration identity is re-established
    /// from the importing resolver.  Builtin frame declarations are injected
    /// after collection and have no module identity to carry across this
    /// boundary, so representing them as ordinary name-bearing nominals would
    /// either lose their identity or incorrectly attach the provider module.
    BuiltinNominal(InterfaceBuiltinNominal),
    /// User/library nominal reference resolved by home-module identity or legacy name lookup.
    Nominal(InterfaceNominalType),
    /// Priority queue element, optional capacity, and pop direction.
    Heap(
        Box<InterfaceTypeSnapshot>,
        Option<InterfaceIndexSnapshot>,
        radix_types::HeapDirection,
    ),
    /// Typed point in a computational space (`punctum<S>` / `point<S>`).
    Point(Box<InterfaceSpaceRef>),
    /// Domain-indexed field signature without live backing.
    Field {
        domain: Box<InterfaceSpaceRef>,
        element: Box<InterfaceTypeSnapshot>,
        layout: radix_syntax::FieldLayout,
    },
}

/// Portable representation of a computational space reference inside [`InterfaceTypeSnapshot::Point`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum InterfaceSpaceRef {
    /// Nominal space reference resolved by home-module identity or legacy name lookup.
    Named(InterfaceNominalType),
    /// Postfix generic specialization (`Patch<size 8>`).
    Specialize {
        /// Base space reference.
        base: Box<InterfaceSpaceRef>,
        /// Applied generic arguments in declaration order.
        args: Vec<InterfaceAppliedArg>,
    },
    /// Postfix inline constraint refinement (`Patches { with edge <= 4 }`).
    Refine {
        /// Base space reference.
        base: Box<InterfaceSpaceRef>,
        /// Refinement block byte range `(start, end)`.
        span: (u32, u32),
        /// Checked normalized predicate, when available in the producer.
        predicate: Option<Box<InterfaceSpacePredicateExpr>>,
    },
    /// Space of total functions from the domain to the codomain.
    Mapping {
        /// Input space.
        domain: Box<InterfaceSpaceRef>,
        /// Output space.
        codomain: Box<InterfaceSpaceRef>,
    },
    /// Binary domain algebra operation (`A × B`, `A ∩ B`, `A ∪ B`, `A ∖ B`).
    Binary {
        /// Left operand.
        left: Box<InterfaceSpaceRef>,
        /// Binary space operator.
        op: radix_syntax::SpaceBinOp,
        /// Right operand.
        right: Box<InterfaceSpaceRef>,
    },
    /// Directed relation with ordered endpoints.
    Relation {
        /// Left endpoint.
        left: Box<InterfaceSpaceRef>,
        /// Right endpoint.
        right: Box<InterfaceSpaceRef>,
    },
    /// Positional reference to an enclosing generic `space T` witness parameter.
    /// Avoids persisting producer `DefId`s or colliding with shadowed top-level names.
    Param {
        /// Zero-based index into the enclosing family's generic parameter list.
        index: u32,
    },
    /// Dependent sum (`∑`) or product (`∏`) binder with alpha-invariant scope.
    Binder {
        /// Whether this binder is a dependent sum (`∑`) or product (`∏`).
        op: radix_syntax::SpaceBinderOp,
        /// Base domain space reference (evaluated outside the binder scope).
        domain: Box<InterfaceSpaceRef>,
        /// Fiber domain space reference (evaluated inside the binder scope).
        body: Box<InterfaceSpaceRef>,
        /// Source interval `(start, end)`.
        span: (u32, u32),
    },
    /// De Bruijn reference to an enclosing [`Self::Binder`] (`0` = innermost).
    BinderVar {
        /// Zero-based binder depth relative to the enclosing `Binder` stack.
        depth: u32,
    },
}

/// Portable compile-time policy argument in an interface snapshot.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum InterfacePolicyArg {
    /// A concrete policy name.
    Policy(String),
    /// A reference to an enclosing generic policy parameter.
    Param(String),
}

/// Kinded applied argument in a portable applied-type snapshot.
///
/// Mirrors `radix_types::AppliedArg`: size arguments use index snapshots and policy arguments use
/// [`InterfacePolicyArg`], not artificial types. The enclosing application retains argument order
/// and is responsible for matching declaration kinds.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum InterfaceAppliedArg {
    /// A type argument, recursively remapped on import.
    Type(InterfaceTypeSnapshot),
    /// A natural-number dimension or shape argument, recursively remapped on import.
    Size(InterfaceIndexSnapshot),
    /// A compile-time policy argument (`via sum`, `via V`).
    Via(InterfacePolicyArg),
}

/// Portable index tree for capacities, dimensions, and tensor shapes.
///
/// Only formal-parameter runtime origins cross this boundary; local bindings, expressions, and
/// call-argument origins cannot be interpreted by another module. Parameter and axis positions are
/// zero-based and must agree with the accompanying callable. Import does not check those bounds.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum InterfaceIndexSnapshot {
    /// Compile-time natural value, including zero.
    Literal(u64),
    /// Declared size parameter spelling.
    Param(String),
    /// Bounded tensor dimension, preserving the written range operator.
    LengthRange {
        /// Inclusive lower length.
        min: u64,
        /// Inclusive upper length, or `None` for infinity.
        max: Option<u64>,
        /// Whether the authored upper endpoint was inclusive.
        inclusive: bool,
    },
    /// Scalar base plus a signed offset; known negative or overflowing results are rejected.
    Affine {
        /// Scalar dimension to which the offset applies.
        base: Box<InterfaceIndexSnapshot>,
        /// Signed constant added to the base.
        offset: i128,
    },
    /// Exact scalar division; a known numerator must divide evenly.
    Divide {
        /// Scalar dimension divided by the constant divisor.
        numerator: Box<InterfaceIndexSnapshot>,
        /// Strictly positive divisor; zero is rejected during snapshot/import arithmetic checks.
        divisor: u64,
    },
    /// Constant scalar multiplication (`32 * N` for symbolic `words[N]`).
    Scale {
        /// Scalar dimension multiplied by the constant factor.
        base: Box<InterfaceIndexSnapshot>,
        /// Multiplicative factor.
        factor: u64,
    },
    /// Symbolic or checked addition of two index expressions (`A + B`).
    Add {
        /// Left-hand summand.
        lhs: Box<InterfaceIndexSnapshot>,
        /// Right-hand summand.
        rhs: Box<InterfaceIndexSnapshot>,
    },
    /// Symbolic or checked difference of two index expressions (`A - B`).
    Subtract {
        /// Left-hand minuend.
        lhs: Box<InterfaceIndexSnapshot>,
        /// Right-hand subtrahend.
        rhs: Box<InterfaceIndexSnapshot>,
    },
    /// Dimensions in axis order; empty is the rank-zero shape, not an unspecified shape.
    Tuple(Vec<InterfaceIndexSnapshot>),
    /// Extent read from an axis of a formal tensor parameter.
    RuntimeTensorParameterAxis {
        /// Zero-based parameter position in the callable declaration.
        parameter: u32,
        /// Zero-based tensor axis.
        axis: u32,
    },
    /// Extent read from a tensor field rooted at a formal record parameter.
    RuntimeTensorParameterFieldAxis {
        /// Zero-based parameter position in the callable declaration.
        parameter: u32,
        /// Ordered field path from the parameter to the tensor; names are re-interned on import.
        fields: Vec<String>,
        /// Zero-based tensor axis.
        axis: u32,
    },
    /// Extent read from an axis of the first element of a formal `list<tensor<..>>` parameter.
    RuntimeListElementParameterAxis {
        /// Zero-based parameter position in the callable declaration.
        parameter: u32,
        /// Zero-based axis of the list's tensor element.
        axis: u32,
    },
    /// Extent supplied by the integer value of a formal scalar parameter.
    RuntimeScalarParameter {
        /// Zero-based parameter position in the callable declaration.
        parameter: u32,
    },
    /// Omitted-shape sentinel; deliberately distinct from inference and from a rank-zero tuple.
    Unspecified,
}

/// Callable contract shared by declaration exports and nested function types.
///
/// Semantic signature snapshots preserve return wrappers as stored. Syntax-built interfaces can
/// instead carry the raw return type plus async/generator flags; import supplies missing wrappers.
/// Declaration-only axis, eligibility, device, and tensor-policy facts require a producer with
/// declaration or analysis metadata: converting a `FuncSig` alone cannot establish them.
/// `import_interface_callable_with_resolver` validates an attached eligibility contract, then
/// returns only the semantic signature; `scope.rs` installs the other facts in separate tables.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceCallable {
    /// Ordered generic-declaration parameters (`typus`/`magnitudo`) with
    /// constraint and default.
    pub type_params: Vec<InterfaceCallableParam>,
    /// Generic type parameters whose value is a compile-time tensor edge policy selector in an
    /// exported body. The element type and rank keep the obligation portable without exporting
    /// producer `TypeId`s. Empty when no requirements were attached; a `FuncSig` snapshot
    /// initializes this empty even if its body has requirements.
    pub tensor_edge_policy_requirements: Vec<InterfaceTensorEdgePolicyRequirement>,
    /// Value parameters in declaration order; empty for a zero-argument callable.
    pub params: Vec<InterfaceParam>,
    /// Declared or semantic return type; import adds an async/generator wrapper if absent.
    pub ret: Box<InterfaceTypeSnapshot>,
    /// Separate alternate-exit type; `None` means no separate channel. Async import can move a
    /// channel into the return wrapper, using `numquam` for an infallible async cursor.
    pub err: Option<Box<InterfaceTypeSnapshot>>,
    /// Whether return-shape reconstruction uses an asynchronous wrapper.
    pub is_async: bool,
    /// Whether return-shape reconstruction uses a generator result.
    pub is_generator: bool,
    /// Whether the callable may capture outer bindings (`captura` / `capture`).
    pub is_capturing: bool,
    /// Whether the callable is effect-free (`purus` / `pure`).
    pub is_pure: bool,
    /// Whether the callable is author-enforced read-only (`immutata` / `readonly`).
    pub is_readonly: bool,
    /// Whether the callable is allocation-free (`generis` / `static`).
    pub is_static: bool,
    /// Receiver-write evidence: `None` means no complete summary is available.
    pub mutates_receiver: Option<bool>,
    /// Closed typed-body proof, independent of authored device roles.
    ///
    /// `None` means no proof was attached, not that the body was rejected. Function-type and
    /// syntax-only snapshots never assert this fact. A declaration-aware producer must establish
    /// the body proof before attaching it; `eligibility_contract_valid` checks only its portable
    /// signature and channel requirements.
    pub eligibility: Option<InterfaceEligibilityContract>,
    /// Authored device role, launch visibility, and body channel for an exported `@ nucleum`.
    ///
    /// `None` supplies no device contract, as for ordinary callables and function-type snapshots.
    /// The role always travels with an explicit body channel, which can still be `Missing`.
    pub device: Option<InterfaceDeviceContract>,
}

impl InterfaceCallable {
    /// Check that an attached eligibility proof still has its required signature and body channel.
    ///
    /// Returns `true` when `eligibility` is `None`: absence is not malformed and does not prove
    /// eligibility. `ScalarF32V1` requires `Source`, no generic parameters or tensor-policy
    /// requirements, synchronous non-generator posture, no separate error channel, and an exact
    /// `SizedNumeric(Fractus, F32)` return. Every value parameter must have that same exact type,
    /// use `Owned`, and have `optional`, `sponte`, and `axis` unset. Zero parameters are allowed;
    /// equivalent aliases or primitive `fractus` do not satisfy the exact snapshot match.
    /// `PureStaticV1` additionally requires explicit pure and static flags, no capture,
    /// fixed-width leaves (or a void return), and the same owned parameter restrictions.
    ///
    /// This is a read-only shape check. It does not inspect a body or its dependencies, confirm a
    /// source provider, check device metadata, or grant runtime permission or launchability.
    /// `Canonical` and `Missing` both fail the proofs' source-channel requirement.
    #[must_use]
    pub fn eligibility_contract_valid(&self) -> bool {
        let Some(contract) = &self.eligibility else {
            return true;
        };
        let scalar = |ty: &InterfaceTypeSnapshot| {
            matches!(
                ty,
                InterfaceTypeSnapshot::SizedNumeric(Primitive::Float, NumericWidth::F32)
            )
        };
        match contract.proof {
            InterfaceEligibilityProof::PureStaticV1 => {
                let leaf = |ty: &InterfaceTypeSnapshot| match ty {
                    InterfaceTypeSnapshot::SizedNumeric(..)
                    | InterfaceTypeSnapshot::Bits(..)
                    | InterfaceTypeSnapshot::Vector(..) => true,
                    InterfaceTypeSnapshot::Nominal(nominal) => {
                        !nominal.kind_guessed
                            && matches!(
                                nominal.kind,
                                InterfaceNominalKind::Struct | InterfaceNominalKind::Enum
                            )
                    }
                    InterfaceTypeSnapshot::Primitive(..)
                    | InterfaceTypeSnapshot::TensorEdgePolicy(..)
                    | InterfaceTypeSnapshot::Array(..)
                    | InterfaceTypeSnapshot::BoundedArray(..)
                    | InterfaceTypeSnapshot::RangedArray { .. }
                    | InterfaceTypeSnapshot::Queue(..)
                    | InterfaceTypeSnapshot::BoundedQueue(..)
                    | InterfaceTypeSnapshot::Stack(..)
                    | InterfaceTypeSnapshot::BoundedStack(..)
                    | InterfaceTypeSnapshot::Heap(..)
                    | InterfaceTypeSnapshot::Map(..)
                    | InterfaceTypeSnapshot::Ledger(..)
                    | InterfaceTypeSnapshot::Record(..)
                    | InterfaceTypeSnapshot::Set(..)
                    | InterfaceTypeSnapshot::Promissum(..)
                    | InterfaceTypeSnapshot::PromissumFailable(..)
                    | InterfaceTypeSnapshot::Cursor(..)
                    | InterfaceTypeSnapshot::AsyncCursor(..)
                    | InterfaceTypeSnapshot::Tensor(..)
                    | InterfaceTypeSnapshot::Matrix(..)
                    | InterfaceTypeSnapshot::Sparsa(..)
                    | InterfaceTypeSnapshot::Atomic(..)
                    | InterfaceTypeSnapshot::Complex(..)
                    | InterfaceTypeSnapshot::Intervallum(..)
                    | InterfaceTypeSnapshot::Pages(..)
                    | InterfaceTypeSnapshot::ModularWord(..)
                    | InterfaceTypeSnapshot::SaturatingWord(..)
                    | InterfaceTypeSnapshot::RangedInt { .. }
                    | InterfaceTypeSnapshot::PolicyFloat(..)
                    | InterfaceTypeSnapshot::SizedInstans(..)
                    | InterfaceTypeSnapshot::Option(..)
                    | InterfaceTypeSnapshot::Ref(..)
                    | InterfaceTypeSnapshot::Func(..)
                    | InterfaceTypeSnapshot::Param(..)
                    | InterfaceTypeSnapshot::Applied(..)
                    | InterfaceTypeSnapshot::Union(..)
                    | InterfaceTypeSnapshot::Intersection(..)
                    | InterfaceTypeSnapshot::Tuple(..)
                    | InterfaceTypeSnapshot::BuiltinNominal(..)
                    | InterfaceTypeSnapshot::Point(..)
                    | InterfaceTypeSnapshot::Field { .. } => false,
                };
                contract.body == InterfaceBodyChannel::Source
                    && self.is_pure
                    && self.is_static
                    && !self.is_capturing
                    && self.type_params.is_empty()
                    && self.tensor_edge_policy_requirements.is_empty()
                    && !self.is_async
                    && !self.is_generator
                    && self.err.is_none()
                    && (leaf(&self.ret)
                        || matches!(*self.ret, InterfaceTypeSnapshot::Primitive(Primitive::Void)))
                    && self.params.iter().all(|p| {
                        leaf(&p.ty)
                            && p.mode == SemanticParamMode::Owned
                            && !p.optional
                            && !p.sponte
                            && !p.axis
                    })
            }
            InterfaceEligibilityProof::ScalarF32V1 => {
                contract.body == InterfaceBodyChannel::Source
                    && self.type_params.is_empty()
                    && self.tensor_edge_policy_requirements.is_empty()
                    && !self.is_async
                    && !self.is_generator
                    && self.err.is_none()
                    && scalar(&self.ret)
                    && self.params.iter().all(|param| {
                        scalar(&param.ty)
                            && param.mode == SemanticParamMode::Owned
                            && !param.optional
                            && !param.sponte
                            && !param.axis
                    })
            }
        }
    }
    /// Record which parameters carry the `axis` marker, in declaration order.
    ///
    /// A [`FuncSig`] collapses `axis` into [`SemanticParamMode::Owned`], so a
    /// producer holding the lowered declaration applies the separable flag
    /// after snapshotting: the interface record keeps it and the importer's
    /// echo rule can check imported calls like local ones.
    ///
    /// Only the common prefix is updated. Extra flags are ignored; parameters past a short slice
    /// retain their previous flags. No arity validation is performed.
    pub fn set_axis_params(&mut self, axis: &[bool]) {
        for (param, axis) in self.params.iter_mut().zip(axis) {
            param.axis = *axis;
        }
    }

    /// Record which parameters carry a source default expression, in declaration order.
    ///
    /// A [`FuncSig`] does not retain default expressions (and `optional && !sponte` misses
    /// parameters that combine `sponte` with a default), so producers holding the lowered
    /// declaration apply this flag after snapshotting.
    ///
    /// Only the common prefix is updated. Extra flags are ignored; parameters past a short slice
    /// retain their previous flags. No arity validation is performed.
    pub fn set_default_params(&mut self, defaults: &[bool]) {
        for (param, has_default) in self.params.iter_mut().zip(defaults) {
            param.has_default = *has_default;
        }
    }
}

/// Versioned body-eligibility assertion for an ordinary callable, not a runtime permission.
///
/// The analyzed export builder in `radix-program` uses
/// [`crate::passes::kernel_eligibility::scalar_f32_helpers`] or
/// [`crate::passes::kernel_eligibility::pure_static_helpers`] to establish the body/dependency proof
/// before attaching this record. Public fields do not enforce that provenance. Consumers must also
/// check the enclosing [`InterfaceCallable::eligibility_contract_valid`]; neither the assertion nor
/// that shape check grants a device role, launchability, or permission at a particular call site.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InterfaceEligibilityContract {
    /// Versioned proof domain established for the producer's analyzed body and dependencies.
    pub proof: InterfaceEligibilityProof,
    /// Availability of the proved body; the current proof accepts only `Source`.
    ///
    /// No body is embedded by that marker. `Canonical` or `Missing` makes the enclosing callable's
    /// eligibility contract invalid rather than degrading it to an absent proof.
    pub body: InterfaceBodyChannel,
}

/// Closed body-proof domains understood by callable eligibility transport.
///
/// A variant identifies a producer-established subset, not a request to analyze the body here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum InterfaceEligibilityProof {
    /// Concrete synchronous scalar-f32 helper subset with closed local dependencies.
    ///
    /// The producer's `scalar_f32_helpers` body scan narrows the general eligibility report to this
    /// subset. The enclosing callable must also pass `eligibility_contract_valid`; signature shape
    /// alone cannot establish this proof.
    ScalarF32V1,
    /// Explicitly pure and static fixed-width helper with closed dependencies.
    PureStaticV1,
}

/// Portable `limes<P>()` obligation on one exported generic type parameter.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceTensorEdgePolicyRequirement {
    /// Name of the ordered generic type parameter used as the policy selector.
    pub policy_param: String,
    /// Tensor element type checked by the provider callbacks.
    pub element_type: InterfaceTypeSnapshot,
    /// Statically known tensor rank.
    pub rank: usize,
}

/// Device role, launch visibility, and body availability for an exported `@ nucleum` callable.
///
/// Importers need all three facts: role propagation alone cannot make a signature-only declaration
/// composable. This carrier records availability; it does not load or validate a body or certify
/// that a particular backend can execute it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InterfaceDeviceContract {
    /// `@ nucleum` compute role. Manifest-bound graphics stages use a separate target contract.
    pub role: InterfaceDeviceRole,
    /// Launch-surface visibility from `@ publica`/`@ public`.
    /// Only a public `Kernel` is an entry candidate.
    /// Visibility alone does not establish body availability or backend support.
    pub visibility: InterfaceDeviceVisibility,
    /// Explicit body availability and source for cross-unit composition.
    pub body: InterfaceBodyChannel,
}

impl InterfaceDeviceContract {
    /// Whether the body channel can back a concrete device composition.
    ///
    /// Fail-closed: only a present source body or a canonical artifact is
    /// composable; a signature alone never is.
    ///
    /// This checks the enum state only: it neither validates canonical bytes or their hash nor
    /// confirms that a source provider is still reachable. Consumers must establish those facts.
    #[must_use]
    pub fn is_composable(&self) -> bool {
        !matches!(self.body, InterfaceBodyChannel::Missing)
    }
}

/// Device role carried by an exported `@ nucleum` callable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum InterfaceDeviceRole {
    /// `@ nucleum` compute function; an entry candidate when public and backed by a usable body.
    Kernel,
}

/// Launch visibility carried by an exported device callable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum InterfaceDeviceVisibility {
    /// Public device surface; a dispatch/reflection entry only when the role is `Kernel`.
    Public,
    /// Unmarked device surface: helper-only visibility, never a launch entry.
    Private,
}

/// Body availability for cross-module composition and eligibility, separate from a signature.
///
/// `Source` is an availability marker, not embedded HIR. `Canonical` owns an opaque payload; its
/// consumer validates compatibility. `Missing` records that neither route is usable so a consumer
/// can refuse composition rather than silently treating a signature as a body. Device contracts
/// admit both usable channels; the current ordinary-callable eligibility proof requires `Source`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub enum InterfaceBodyChannel {
    /// The exporter's source body is available to this consumer (the
    /// interface was snapshotted from the exporter's source).
    Source,
    /// Canonical body bytes are attached for a consumer to decode and validate.
    Canonical(InterfaceCanonicalBody),
    /// No usable body: the export is signature-only (or the artifact is
    /// incompatible). Missing and incompatible share one fail-closed state.
    Missing,
}

/// Opaque canonical body bytes with a deterministic content digest.
///
/// `radix-module` artifact assembly and composition own the payload format and compatibility
/// checks. Public fields allow construction or mutation without keeping the digest consistent; use
/// `new` to compute it. This transport does not verify payload validity or hash integrity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InterfaceCanonicalBody {
    /// Compilation profile that produced this compiled body.
    pub device_mode: radix_types::DeviceMode,
    /// Canonical serialized body template bytes.
    pub template: Vec<u8>,
    /// FNV-1a/64 digest over [`Self::template`], hex-encoded. Deterministic
    /// across processes so cache identity (body hash) is stable.
    pub body_hash: String,
}

impl InterfaceCanonicalBody {
    /// Own the supplied bytes and compute a lowercase, 16-digit FNV-1a/64 digest.
    ///
    /// Empty bytes are accepted and hashed. The digest covers only `template`, not `device_mode`;
    /// consumers must check profile compatibility separately. No decoding occurs, and the digest
    /// is not a cryptographic authenticity check.
    #[must_use]
    pub fn new(template: Vec<u8>, device_mode: radix_types::DeviceMode) -> Self {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for byte in &template {
            hash ^= u64::from(*byte);
            hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
        }
        Self {
            device_mode,
            template,
            body_hash: format!("{hash:016x}"),
        }
    }
}

/// One declared generic parameter of an exported callable.
///
/// Name, kind, constraint, and default stay together so importers rebuild
/// [`GenericParamDescriptor`] rows even when the parameter does not occur in a value parameter
/// type.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceCallableParam {
    /// Parameter spelling used by type or size references in the signature.
    pub name: String,
    /// Declared sort; the producer must keep any default variant consistent with it.
    pub kind: GenericParamKind,
    /// Portable type restriction, or `Any` for an unconstrained parameter.
    pub constraint: InterfaceTypeParamConstraint,
    /// Declaration-time default, or `None` when no default was attached.
    pub default: Option<InterfaceGenericParamDefault>,
    /// Resolved scoped policy domain as bare member spellings, or `None` when the
    /// parameter's policy words are unrestricted.
    pub domain: Option<Vec<String>>,
    /// Whether `domain` holds authored enum member identities (`via P ∈ MyEnum`)
    /// rather than listed reduction identities (`via P ∈ [a, b]`); `false` when
    /// `domain` is `None`.
    pub domain_named: bool,
}

/// Snapshot form of a generic parameter's declaration-time default.
///
/// Producers must match the variant to the parameter's `GenericParamKind`; import copies it without
/// checking that correspondence.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum InterfaceGenericParamDefault {
    /// Type-valued default, recursively remapped on import.
    Typus(Box<InterfaceTypeSnapshot>),
    /// Natural-number size default, including zero.
    Magnitudo(u64),
    /// Bare policy-member default.
    Via(String),
}

/// Portable generic restrictions, including nominal contract bounds.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub enum InterfaceTypeParamConstraint {
    /// No type restriction.
    Any,
    /// Allowed type alternatives in stored order. Empty is preserved as an empty alternative set,
    /// not converted to `Any`; this transport does not check satisfiability.
    OneOf(Vec<InterfaceTypeSnapshot>),
    /// Every nominal interface bound, in declaration order.
    Implements(Vec<InterfaceTypeSnapshot>),
    /// A float type argument.
    Float,
    /// A fixed-width signed integer type argument.
    Signed,
    /// A fixed-width unsigned integer type argument.
    Unsigned,
    /// A raw-bits type argument.
    Bits,
    /// A word-aligned type argument (`w1`..`w32`).
    Word,
    /// A page-aligned buffer type argument (`p1`..`p32`).
    Page,
    /// A concrete fixed-point decimal type argument (`d64`, `decimal[S]`, `decimal[W, S]`).
    Decimal,
}

/// Parameter type and passing mode for a callable snapshot.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InterfaceParam {
    /// Parameter type, recursively imported into the consumer type table.
    pub ty: InterfaceTypeSnapshot,
    /// Semantic access/passing mode; source `axis` uses `Owned` plus the separate marker.
    pub mode: SemanticParamMode,
    /// Whether the argument may be omitted, whether defaulted or declared `sponte`.
    pub optional: bool,
    /// Whether the parameter is a source `sponte` slot (accepts an optional
    /// argument), as opposed to a merely defaulted, omittable parameter.
    pub sponte: bool,
    /// Whether the source declares `axis`; needed for imported-call echo checking because the
    /// semantic passing mode alone no longer distinguishes it from an ordinary owned integer.
    pub axis: bool,
    /// Whether the source declares a default expression (independent of `sponte`); needed so
    /// caches exclude or track defaulted parameters even when combined with `sponte`.
    pub has_default: bool,
}

/// Name and home-module identity of a nominal type, never a producer-local `DefId`.
///
/// Identity-bearing imports use the consumer's canonical nominal table and fail on a miss rather
/// than binding to another module's same-named type. Identity-less snapshots retain the legacy
/// name-keyed path with ambiguity checks, followed by exact-kind local type lookup.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct InterfaceNominalType {
    /// Declared nominal category, or the syntax builder's guess when `kind_guessed` is true.
    pub kind: InterfaceNominalKind,
    /// Canonical declaration spelling, independent of a local import alias.
    pub name: String,
    /// Canonical home-module identity; `None` enables legacy name-based resolution.
    pub identity: Option<InterfaceLibraryIdentity>,
    /// The AST export snapshot guesses the kind of names the exporting module
    /// does not declare locally (qualified references default to Struct).
    /// When set, importers may resolve the nominal through its module
    /// identity or name under any sibling kind instead of failing on the
    /// guessed kind alone. Semantic snapshots leave this false and require an exact kind match.
    /// The final local-symbol fallback remains kind-exact even when this flag is true.
    pub kind_guessed: bool,
}

/// Compiler-owned nominal identities that may occur inside an exported
/// interface.  These are resolved through the consumer's builtin registry,
/// never by their source spelling or by a provider module identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum InterfaceBuiltinNominal {
    /// Compiler-owned `Sermo` frame struct.
    Sermo,
    /// Compiler-owned `Scrinium` frame struct.
    Scrinium,
    /// Compiler-owned `Meus` frame struct.
    Meus,
    /// Compiler-owned `Tuus` frame struct.
    Tuus,
    /// Compiler-owned `Status` frame enum.
    Status,
}

impl InterfaceBuiltinNominal {
    /// Nominal category used when re-establishing this builtin through the consumer registry.
    #[must_use]
    pub const fn kind(self) -> InterfaceNominalKind {
        match self {
            Self::Sermo | Self::Scrinium | Self::Meus | Self::Tuus => InterfaceNominalKind::Struct,
            Self::Status => InterfaceNominalKind::Enum,
        }
    }
}

/// Declaration category used to keep nominal remapping kind-exact unless explicitly guessed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum InterfaceNominalKind {
    /// Struct or class nominal identity.
    Struct,
    /// Enum or union nominal identity.
    Enum,
    /// Contract nominal identity.
    Interface,
    /// Computational space nominal identity.
    Space,
}

/// Structured failure from snapshot or import operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FileInterfaceError {
    /// A nominal lacks a usable resolver, symbol, builtin registration, or compatible local kind;
    /// also used for unsupported contract bounds and non-contract `implet` references.
    NominalTypeUnsupported {
        /// Nominal category requested by the conversion.
        kind: InterfaceNominalKind,
    },
    /// An identity-less nominal matches an ambiguous imported short name in the requested kind.
    NominalTypeAmbiguous {
        /// Nominal category requested by the conversion.
        kind: InterfaceNominalKind,
        /// Owned declaration spelling that could not be resolved unambiguously.
        name: String,
    },
    /// Canonical home-module/name/kind lookup failed. An identity-bearing snapshot never falls
    /// through to short-name lookup, which could silently bind it to another module's nominal.
    NominalIdentityUnknown {
        /// Nominal category requested by the conversion.
        kind: InterfaceNominalKind,
        /// Owned declaration spelling whose canonical lookup failed.
        name: String,
    },
    /// An inference-only type or marker hole was encountered; also used for bounded text and ASCII
    /// types, which currently have no snapshot representation.
    InferenceTypeUnsupported,
    /// A semantic recovery/error type cannot form a usable export contract.
    ErrorTypeUnsupported,
    /// Host rationals cannot yet be represented in file interfaces.
    RationalTypeUnsupported,
    /// A field default contains an expression form outside the definition-free transport subset.
    FieldDefaultUnsupported,
    /// A field-default snapshot has more local type/text entries than its `u32` slot namespace.
    FieldDefaultSlotOverflow,
    /// A `field_walk_template` contains external definition references or unsupported HIR/type forms.
    FieldWalkTemplateUnsupported,
    /// A `field_walk_template` snapshot has more local type/text entries than its `u32` slot namespace.
    FieldWalkTemplateSlotOverflow,
    /// An index is still inferring or has a runtime origin local to its producer HIR.
    IndexInferenceUnsupported,
    /// An export builder cannot express a tensor edge-policy requirement; type conversion here
    /// does not itself construct this variant.
    TensorEdgePolicyRequirementUnsupported,
    /// An inline refinement is malformed or cannot be represented safely.
    SpaceRefinementInvalid,
    /// Dependent family witnesses are not yet portable across file interfaces.
    FamilyWitnessUnsupported,
    /// A serialized family parameter or dependent binder reference is out of bounds.
    UnboundFamilyBinder {
        /// Unbound positional parameter index or De Bruijn binder depth.
        index: u32,
    },
    /// A space export's `witness_kinds` vector disagrees with its generic parameters.
    InvalidWitnessKinds,
    /// An attached callable eligibility proof fails its exact signature/body-channel requirements.
    /// This does not mean the body was analyzed and rejected; import only checks contract shape.
    EligibilityContractInvalid,
    /// Capacity or shape arithmetic is non-scalar, divides by zero, or has a known negative,
    /// overflowing, or non-integral result. Symbolic terms retain their obligations for later
    /// checking instead of requiring a concrete value here.
    InvalidIndexArithmetic(radix_types::IndexArithmeticError),
}

/// Conversion result; callers choose how to report or omit an unsupported export.
pub type FileInterfaceResult<T> = Result<T, FileInterfaceError>;

// TYPE SNAPSHOT

/// Copy a structural semantic type into an arena-independent snapshot without nominal resolution.
///
/// `type_id` and all reachable types, indices, and symbols must belong to `types` and `interner`.
/// The inputs are not mutated. Aliases expand to their resolved targets; generic argument order and
/// kind are retained. No declaration legality or generic-arity check is performed.
///
/// # Errors
///
/// Returns `FileInterfaceError` for inference/error types, unsupported bounded text or ASCII,
/// unrepresentable nominal references or callable constraints, nonportable runtime indices, and
/// invalid known index arithmetic. A failure in any child rejects the whole snapshot.
/// Any nested user or builtin nominal is unsupported without a resolver.
///
/// # Panics
///
/// Panics if a visited type/index ID or symbol is outside the supplied arenas. IDs and names from a
/// different analysis are not checked for ownership; callers must supply coherent companion state.
pub fn snapshot_interface_type(
    type_id: TypeId,
    types: &TypeTable,
    interner: &Interner,
) -> FileInterfaceResult<InterfaceTypeSnapshot> {
    snapshot_interface_type_inner(type_id, types, interner, None, None)
}

/// Snapshot a type using the matching resolver to recover nominal names and imported identities.
///
/// Uses the same structural conversion as `snapshot_interface_type`. Local nominals receive no
/// home-module identity unless the resolver already supplies one; use
/// `snapshot_interface_type_with_identity` to provide a local-module fallback. All companion state
/// must come from the analysis that owns `type_id`; inputs are read-only.
///
/// # Errors
///
/// Returns `FileInterfaceError` for inference/error types, unsupported bounded text or ASCII,
/// unrepresentable nominal references or callable constraints, nonportable runtime indices, and
/// invalid known index arithmetic. A failure in any child rejects the whole snapshot.
///
/// # Panics
///
/// Panics if a visited type/index ID or symbol is outside the supplied arenas. IDs and names from a
/// different analysis are not checked for ownership; callers must supply coherent companion state.
pub fn snapshot_interface_type_with_resolver(
    type_id: TypeId,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
) -> FileInterfaceResult<InterfaceTypeSnapshot> {
    snapshot_interface_type_with_identity(type_id, types, interner, resolver, None)
}

/// Snapshot a type with nominal names and a fallback home-module identity.
///
/// `module_identity` identifies the exporting module, not the consumer's import alias. Each nominal
/// first uses `Resolver::nominal_module_identity`; if absent, it uses this fallback. `None` leaves
/// such nominals identity-less. Compiler builtins use their registry identity instead. The
/// resolver, type table, and interner must describe the same analysis. Inputs are not mutated.
///
/// # Errors
///
/// Returns `FileInterfaceError` for inference/error types, unsupported bounded text or ASCII,
/// unrepresentable nominal references or callable constraints, nonportable runtime indices, and
/// invalid known index arithmetic. A failure in any child rejects the whole snapshot.
///
/// # Panics
///
/// Panics if a visited type/index ID or symbol is outside the supplied arenas. IDs and names from a
/// different analysis are not checked for ownership; callers must supply coherent companion state.
pub fn snapshot_interface_type_with_identity(
    type_id: TypeId,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceTypeSnapshot> {
    snapshot_interface_type_inner(type_id, types, interner, Some(resolver), module_identity)
}

pub fn snapshot_interface_type_with_params(
    type_id: TypeId,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
    space_param_defs: &[DefId],
) -> FileInterfaceResult<InterfaceTypeSnapshot> {
    snapshot_interface_type_in_params(
        type_id,
        types,
        interner,
        Some(resolver),
        module_identity,
        space_param_defs,
    )
}

fn snapshot_interface_type_inner(
    type_id: TypeId,
    types: &TypeTable,
    interner: &Interner,
    resolver: Option<&Resolver>,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceTypeSnapshot> {
    snapshot_interface_type_in_params(type_id, types, interner, resolver, module_identity, &[])
}

/// Recursively remove arena references while propagating nominal-resolution context and enclosing
/// `space T` witness parameter definitions to every child.
///
/// This walk follows aliases rather than exporting alias definition IDs. It assumes finite,
/// coherent type/index graphs and does not memoize nodes; repeated subtypes produce repeated owned
/// snapshots.
fn snapshot_interface_type_in_params(
    type_id: TypeId,
    types: &TypeTable,
    interner: &Interner,
    resolver: Option<&Resolver>,
    module_identity: Option<&InterfaceLibraryIdentity>,
    space_param_defs: &[DefId],
) -> FileInterfaceResult<InterfaceTypeSnapshot> {
    let rec = |id: TypeId| {
        snapshot_interface_type_in_params(
            id,
            types,
            interner,
            resolver,
            module_identity,
            space_param_defs,
        )
    };
    match types.get(type_id) {
        Type::Primitive(primitive) => Ok(InterfaceTypeSnapshot::Primitive(*primitive)),
        Type::TensorEdgePolicy(policy) => Ok(InterfaceTypeSnapshot::TensorEdgePolicy(*policy)),
        Type::Array(element) => Ok(InterfaceTypeSnapshot::Array(Box::new(rec(*element)?))),
        Type::BoundedArray { element, capacity } => Ok(InterfaceTypeSnapshot::BoundedArray(
            Box::new(rec(*element)?),
            snapshot_interface_index(*capacity, types, interner)?,
        )),
        Type::RangedArray { element, min, max } => Ok(InterfaceTypeSnapshot::RangedArray {
            element: Box::new(rec(*element)?),
            min: *min,
            max: *max,
        }),
        Type::BoundedBytes { capacity } => Ok(InterfaceTypeSnapshot::BoundedArray(
            Box::new(InterfaceTypeSnapshot::Bits(radix_types::BitsWidth::B8)),
            snapshot_interface_index(*capacity, types, interner)?,
        )),
        Type::Queue(element) => Ok(InterfaceTypeSnapshot::Queue(Box::new(rec(*element)?))),
        Type::BoundedQueue { element, capacity } => Ok(InterfaceTypeSnapshot::BoundedQueue(
            Box::new(rec(*element)?),
            snapshot_interface_index(*capacity, types, interner)?,
        )),
        Type::Stack(element) => Ok(InterfaceTypeSnapshot::Stack(Box::new(rec(*element)?))),
        Type::Heap {
            element,
            capacity,
            direction,
        } => Ok(InterfaceTypeSnapshot::Heap(
            Box::new(rec(*element)?),
            capacity
                .map(|index| snapshot_interface_index(index, types, interner))
                .transpose()?,
            *direction,
        )),
        Type::BoundedStack { element, capacity } => Ok(InterfaceTypeSnapshot::BoundedStack(
            Box::new(rec(*element)?),
            snapshot_interface_index(*capacity, types, interner)?,
        )),
        Type::Ledger(key, value) => Ok(InterfaceTypeSnapshot::Ledger(
            Box::new(rec(*key)?),
            Box::new(rec(*value)?),
        )),
        Type::Map(key, value) => Ok(InterfaceTypeSnapshot::Map(
            Box::new(rec(*key)?),
            Box::new(rec(*value)?),
        )),
        Type::Record(fields) => fields
            .iter()
            .map(|(name, field_ty)| Ok((interner.resolve(*name).to_owned(), rec(*field_ty)?)))
            .collect::<FileInterfaceResult<BTreeMap<_, _>>>()
            .map(InterfaceTypeSnapshot::Record),
        Type::Set(element) => Ok(InterfaceTypeSnapshot::Set(Box::new(rec(*element)?))),
        Type::Promise(inner) => Ok(InterfaceTypeSnapshot::Promissum(Box::new(rec(*inner)?))),
        Type::PromiseFailable(success, alternate) => Ok(InterfaceTypeSnapshot::PromissumFailable(
            Box::new(rec(*success)?),
            Box::new(rec(*alternate)?),
        )),
        Type::Cursor(inner) => Ok(InterfaceTypeSnapshot::Cursor(Box::new(rec(*inner)?))),
        Type::AsyncCursor(item, alternate) => Ok(InterfaceTypeSnapshot::AsyncCursor(
            Box::new(rec(*item)?),
            Box::new(rec(*alternate)?),
        )),
        Type::Tensor(element, shape) => Ok(InterfaceTypeSnapshot::Tensor(
            Box::new(rec(*element)?),
            snapshot_interface_index(*shape, types, interner)?,
        )),
        Type::Vector(element, width) => Ok(InterfaceTypeSnapshot::Vector(
            Box::new(rec(*element)?),
            snapshot_interface_index(*width, types, interner)?,
        )),
        Type::Matrix(element, shape) => Ok(InterfaceTypeSnapshot::Matrix(
            Box::new(rec(*element)?),
            snapshot_interface_index(*shape, types, interner)?,
        )),
        Type::Sparse(element, shape) => Ok(InterfaceTypeSnapshot::Sparsa(
            Box::new(rec(*element)?),
            snapshot_interface_index(*shape, types, interner)?,
        )),
        Type::Atomic(element) => Ok(InterfaceTypeSnapshot::Atomic(Box::new(rec(*element)?))),
        Type::Complex(element) => Ok(InterfaceTypeSnapshot::Complex(Box::new(rec(*element)?))),
        Type::Range(bound, _) => Ok(InterfaceTypeSnapshot::Intervallum(Box::new(rec(*bound)?))),
        Type::SizedNumeric(primitive, width) => {
            Ok(InterfaceTypeSnapshot::SizedNumeric(*primitive, *width))
        }
        Type::Bits(width) => Ok(InterfaceTypeSnapshot::Bits(*width)),
        Type::Pages { count } => Ok(InterfaceTypeSnapshot::Pages(snapshot_interface_index(
            *count, types, interner,
        )?)),
        Type::ModularWord(width) => Ok(InterfaceTypeSnapshot::ModularWord(*width)),
        Type::SaturatingWord(width) => Ok(InterfaceTypeSnapshot::SaturatingWord(*width)),
        Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => Ok(InterfaceTypeSnapshot::RangedInt {
            policy: *policy,
            width: *width,
            lo: *lo,
            hi: *hi,
        }),
        Type::WitnessRangedInt { .. }
        | Type::RangedFloat { .. }
        | Type::SymbolicFloat { .. }
        | Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. }
        | Type::SymbolicDecimal { .. } => Err(FileInterfaceError::InferenceTypeUnsupported),
        Type::PolicyFloat(policy, width) => Ok(InterfaceTypeSnapshot::PolicyFloat(*policy, *width)),
        Type::SizedInstant(precision) => Ok(InterfaceTypeSnapshot::SizedInstans(*precision)),
        Type::Option(inner) => Ok(InterfaceTypeSnapshot::Option(Box::new(rec(*inner)?))),
        Type::Ref(mutability, inner) => Ok(InterfaceTypeSnapshot::Ref(
            *mutability,
            Box::new(rec(*inner)?),
        )),
        Type::Struct(def_id) => snapshot_nominal_type(
            *def_id,
            InterfaceNominalKind::Struct,
            interner,
            resolver,
            module_identity,
        ),
        Type::Enum(def_id) => snapshot_nominal_type(
            *def_id,
            InterfaceNominalKind::Enum,
            interner,
            resolver,
            module_identity,
        ),
        Type::Interface(def_id) => snapshot_nominal_type(
            *def_id,
            InterfaceNominalKind::Interface,
            interner,
            resolver,
            module_identity,
        ),
        Type::Space(def_id) => snapshot_nominal_type(
            *def_id,
            InterfaceNominalKind::Space,
            interner,
            resolver,
            module_identity,
        ),
        Type::Point(space) => Ok(InterfaceTypeSnapshot::Point(Box::new(
            snapshot_space_ref_with_params(
                space,
                types,
                interner,
                resolver,
                module_identity,
                space_param_defs,
            )?,
        ))),
        Type::Field {
            domain,
            element,
            layout,
        } => Ok(InterfaceTypeSnapshot::Field {
            domain: Box::new(snapshot_space_ref_with_params(
                domain,
                types,
                interner,
                resolver,
                module_identity,
                space_param_defs,
            )?),
            element: Box::new(rec(*element)?),
            layout: *layout,
        }),
        Type::Alias(_, aliased) => rec(*aliased),
        Type::Func(sig) => Ok(InterfaceTypeSnapshot::Func(
            snapshot_interface_callable_inner(sig, types, interner, resolver, module_identity)?,
        )),
        Type::Param(name) => Ok(InterfaceTypeSnapshot::Param(
            interner.resolve(*name).to_owned(),
        )),
        Type::Applied(base, args) => Ok(InterfaceTypeSnapshot::Applied(
            Box::new(rec(*base)?),
            args.iter()
                .map(|arg| {
                    snapshot_applied_arg_with_params(
                        arg,
                        types,
                        interner,
                        resolver,
                        module_identity,
                        space_param_defs,
                    )
                })
                .collect::<FileInterfaceResult<Vec<_>>>()?,
        )),
        Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. } => Err(FileInterfaceError::InferenceTypeUnsupported),
        Type::Union(members) => members
            .iter()
            .map(|member| rec(*member))
            .collect::<FileInterfaceResult<Vec<_>>>()
            .map(InterfaceTypeSnapshot::Union),
        Type::Intersection(members) => members
            .iter()
            .map(|member| rec(*member))
            .collect::<FileInterfaceResult<Vec<_>>>()
            .map(InterfaceTypeSnapshot::Intersection),
        Type::Tuple(elements) => elements
            .iter()
            .map(|element| rec(*element))
            .collect::<FileInterfaceResult<Vec<_>>>()
            .map(InterfaceTypeSnapshot::Tuple),
        Type::Rational => Err(FileInterfaceError::RationalTypeUnsupported),
        Type::Error => Err(FileInterfaceError::ErrorTypeUnsupported),
    }
}

fn snapshot_applied_arg_with_params(
    arg: &radix_types::AppliedArg,
    types: &TypeTable,
    interner: &Interner,
    resolver: Option<&Resolver>,
    module_identity: Option<&InterfaceLibraryIdentity>,
    space_param_defs: &[DefId],
) -> FileInterfaceResult<InterfaceAppliedArg> {
    match arg {
        radix_types::AppliedArg::Type(id) => snapshot_interface_type_in_params(
            *id,
            types,
            interner,
            resolver,
            module_identity,
            space_param_defs,
        )
        .map(InterfaceAppliedArg::Type),
        radix_types::AppliedArg::Size(index) => {
            snapshot_interface_index(*index, types, interner).map(InterfaceAppliedArg::Size)
        }
        radix_types::AppliedArg::Policy(policy) => Ok(InterfaceAppliedArg::Via(match policy {
            radix_types::GenericPolicyArg::Policy(sym) => {
                InterfacePolicyArg::Policy(interner.resolve(*sym).to_owned())
            }
            radix_types::GenericPolicyArg::Param(sym) => {
                InterfacePolicyArg::Param(interner.resolve(*sym).to_owned())
            }
            // An unsolved `via _` hole has no export witness.
            radix_types::GenericPolicyArg::Infer(_) => {
                return Err(FileInterfaceError::InferenceTypeUnsupported);
            }
        })),
    }
}

fn space_ref_refinements_present(space: &radix_types::SpaceRef, types: &TypeTable) -> bool {
    use radix_types::SpaceRef;
    match space {
        SpaceRef::Apply { .. } | SpaceRef::Binder { .. } => false,
        SpaceRef::Named(_) => true,
        SpaceRef::Specialize { base, .. } => space_ref_refinements_present(base, types),
        SpaceRef::Refine { base, span } => {
            types.space_refinement(*span).is_some() && space_ref_refinements_present(base, types)
        }
        SpaceRef::Mapping {
            domain: left,
            codomain: right,
        }
        | SpaceRef::Binary { left, right, .. }
        | SpaceRef::Relation { left, right } => {
            space_ref_refinements_present(left, types)
                && space_ref_refinements_present(right, types)
        }
    }
}

fn interface_space_ref_refinements_present(space: &InterfaceSpaceRef) -> bool {
    match space {
        InterfaceSpaceRef::Named(_)
        | InterfaceSpaceRef::Param { .. }
        | InterfaceSpaceRef::BinderVar { .. } => true,
        InterfaceSpaceRef::Specialize { base, .. } => interface_space_ref_refinements_present(base),
        InterfaceSpaceRef::Refine {
            base, predicate, ..
        } => predicate.is_some() && interface_space_ref_refinements_present(base),
        InterfaceSpaceRef::Binder { domain, body, .. }
        | InterfaceSpaceRef::Mapping {
            domain,
            codomain: body,
        }
        | InterfaceSpaceRef::Binary {
            left: domain,
            right: body,
            ..
        }
        | InterfaceSpaceRef::Relation {
            left: domain,
            right: body,
        } => {
            interface_space_ref_refinements_present(domain)
                && interface_space_ref_refinements_present(body)
        }
    }
}

fn is_distinct_relation_target(
    space: &radix_types::SpaceRef,
    types: &TypeTable,
    allow_deferred: bool,
    initial_def_id: DefId,
) -> bool {
    let mut current = space;
    let mut seen = handroll::FxHashSet::default();
    seen.insert(initial_def_id);
    for _ in 0..128 {
        match current {
            radix_types::SpaceRef::Relation { .. } => return true,
            radix_types::SpaceRef::Named(target) => {
                if !seen.insert(*target) {
                    return false;
                }
                if let Some(next) = types.space_relation(*target) {
                    current = next;
                } else {
                    return allow_deferred
                        && types.space_domain(*target).is_none()
                        && types.space_mapping(*target).is_none();
                }
            }
            radix_types::SpaceRef::Specialize { .. }
            | radix_types::SpaceRef::Refine { .. }
            | radix_types::SpaceRef::Mapping { .. }
            | radix_types::SpaceRef::Binary { .. }
            | radix_types::SpaceRef::Apply { .. }
            | radix_types::SpaceRef::Binder { .. } => return false,
        }
    }
    false
}

/// Snapshot a space reference with portable nominal identities.
///
/// # Errors
/// Returns an error when any referenced type or nominal cannot be snapshotted.
pub fn snapshot_space_ref(
    space: &radix_types::SpaceRef,
    types: &TypeTable,
    interner: &Interner,
    resolver: Option<&Resolver>,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceSpaceRef> {
    snapshot_space_ref_with_params(space, types, interner, resolver, module_identity, &[])
}

/// Snapshot a space reference while remapping enclosing `space T` witness parameter
/// definitions to positional [`InterfaceSpaceRef::Param`] indices.
///
/// # Errors
/// Returns an error when any referenced type, nominal, or unindexed family witness
/// cannot be snapshotted.
pub fn snapshot_space_ref_with_params(
    space: &radix_types::SpaceRef,
    types: &TypeTable,
    interner: &Interner,
    resolver: Option<&Resolver>,
    module_identity: Option<&InterfaceLibraryIdentity>,
    space_param_defs: &[DefId],
) -> FileInterfaceResult<InterfaceSpaceRef> {
    if space.has_application() {
        return Err(FileInterfaceError::FamilyWitnessUnsupported);
    }
    match space {
        radix_types::SpaceRef::Apply { .. } => Err(FileInterfaceError::FamilyWitnessUnsupported),
        radix_types::SpaceRef::Binder {
            op,
            domain,
            body,
            span,
        } => {
            if span.0 > span.1 {
                return Err(FileInterfaceError::SpaceRefinementInvalid);
            }
            if body.has_application() {
                return Err(FileInterfaceError::FamilyWitnessUnsupported);
            }
            Ok(InterfaceSpaceRef::Binder {
                op: *op,
                domain: Box::new(snapshot_space_ref_with_params(
                    domain,
                    types,
                    interner,
                    resolver,
                    module_identity,
                    space_param_defs,
                )?),
                body: Box::new(snapshot_space_ref_with_params(
                    body,
                    types,
                    interner,
                    resolver,
                    module_identity,
                    space_param_defs,
                )?),
                span: *span,
            })
        }
        radix_types::SpaceRef::Named(def_id) => {
            if let Some(pos) = space_param_defs.iter().position(|id| id == def_id) {
                let index =
                    u32::try_from(pos).map_err(|_| FileInterfaceError::FamilyWitnessUnsupported)?;
                return Ok(InterfaceSpaceRef::Param { index });
            }
            Ok(InterfaceSpaceRef::Named(snapshot_nominal_descriptor(
                *def_id,
                InterfaceNominalKind::Space,
                interner,
                resolver,
                module_identity,
            )?))
        }
        radix_types::SpaceRef::Specialize { base, args } => Ok(InterfaceSpaceRef::Specialize {
            base: Box::new(snapshot_space_ref_with_params(
                base,
                types,
                interner,
                resolver,
                module_identity,
                space_param_defs,
            )?),
            args: args
                .iter()
                .map(|arg| {
                    snapshot_applied_arg_with_params(
                        arg,
                        types,
                        interner,
                        resolver,
                        module_identity,
                        space_param_defs,
                    )
                })
                .collect::<FileInterfaceResult<Vec<_>>>()?,
        }),
        radix_types::SpaceRef::Refine { base, span } => Ok(InterfaceSpaceRef::Refine {
            base: Box::new(snapshot_space_ref_with_params(
                base,
                types,
                interner,
                resolver,
                module_identity,
                space_param_defs,
            )?),
            span: *span,
            predicate: types
                .space_refinement(*span)
                .map(|predicate| {
                    let resolver = resolver.ok_or(FileInterfaceError::SpaceRefinementInvalid)?;
                    snapshot_space_predicate_expr(
                        predicate,
                        types,
                        interner,
                        resolver,
                        module_identity,
                    )
                    .map(Box::new)
                })
                .transpose()?,
        }),
        radix_types::SpaceRef::Mapping { domain, codomain } => Ok(InterfaceSpaceRef::Mapping {
            domain: Box::new(snapshot_space_ref_with_params(
                domain,
                types,
                interner,
                resolver,
                module_identity,
                space_param_defs,
            )?),
            codomain: Box::new(snapshot_space_ref_with_params(
                codomain,
                types,
                interner,
                resolver,
                module_identity,
                space_param_defs,
            )?),
        }),
        radix_types::SpaceRef::Relation { left, right } => {
            if !space_ref_refinements_present(left, types)
                || !space_ref_refinements_present(right, types)
            {
                return Err(FileInterfaceError::SpaceRefinementInvalid);
            }
            Ok(InterfaceSpaceRef::Relation {
                left: Box::new(snapshot_space_ref_with_params(
                    left,
                    types,
                    interner,
                    resolver,
                    module_identity,
                    space_param_defs,
                )?),
                right: Box::new(snapshot_space_ref_with_params(
                    right,
                    types,
                    interner,
                    resolver,
                    module_identity,
                    space_param_defs,
                )?),
            })
        }
        radix_types::SpaceRef::Binary { left, op, right } => Ok(InterfaceSpaceRef::Binary {
            left: Box::new(snapshot_space_ref_with_params(
                left,
                types,
                interner,
                resolver,
                module_identity,
                space_param_defs,
            )?),
            op: *op,
            right: Box::new(snapshot_space_ref_with_params(
                right,
                types,
                interner,
                resolver,
                module_identity,
                space_param_defs,
            )?),
        }),
    }
}

/// Snapshot a checked [`radix_types::SpaceFamilySpec`] into a portable
/// [`InterfaceSpaceFamily`] without persisting producer `DefId`s.
///
/// # Errors
/// Returns [`FileInterfaceError`] if the root nominal, any partial generic argument,
/// value parameter type, or constant domain cannot be snapshotted.
pub fn snapshot_space_family_with_identity(
    spec: &radix_types::SpaceFamilySpec,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceSpaceFamily> {
    let root = snapshot_nominal_descriptor(
        spec.root_def_id,
        InterfaceNominalKind::Space,
        interner,
        Some(resolver),
        module_identity,
    )?;
    let space_param_defs: Vec<DefId> = spec.params.iter().map(|param| param.def_id).collect();
    let partial_args = spec
        .partial_args
        .iter()
        .map(|arg| {
            snapshot_applied_arg_with_params(
                arg,
                types,
                interner,
                Some(resolver),
                module_identity,
                &space_param_defs,
            )
        })
        .collect::<FileInterfaceResult<Vec<_>>>()?;
    let params = spec
        .params
        .iter()
        .map(|param| InterfaceSpaceFamilyParam {
            name: interner.resolve(param.name).to_owned(),
            kind: param.kind,
            is_size: param.is_size,
        })
        .collect();
    let value_params = spec
        .value_params
        .iter()
        .map(|param| {
            Ok(InterfaceSpaceValueParam {
                name: interner.resolve(param.name).to_owned(),
                ty: snapshot_interface_type_in_params(
                    param.ty,
                    types,
                    interner,
                    Some(resolver),
                    module_identity,
                    &space_param_defs,
                )?,
                used: param.used,
            })
        })
        .collect::<FileInterfaceResult<Vec<_>>>()?;
    let constant_domain = spec
        .constant_domain
        .as_ref()
        .map(|domain| {
            snapshot_space_domain_with_identity(domain, types, interner, resolver, module_identity)
        })
        .transpose()?;
    let dependent_domain = spec
        .dependent_domain
        .as_ref()
        .map(|dep| {
            snapshot_dependent_space_with_identity(dep, types, interner, resolver, module_identity)
        })
        .transpose()?;
    Ok(InterfaceSpaceFamily {
        root,
        partial_args,
        params,
        value_params,
        constant_domain,
        dependent_domain,
    })
}

fn snapshot_space_bound_binder(binder: radix_types::SpaceBoundBinder) -> InterfaceSpaceBoundBinder {
    match binder {
        radix_types::SpaceBoundBinder::ValueParam { index, .. } => {
            InterfaceSpaceBoundBinder::ValueParam { index }
        }
        radix_types::SpaceBoundBinder::Axis { order, .. } => {
            InterfaceSpaceBoundBinder::Axis { order }
        }
    }
}

fn snapshot_space_bound_expr(
    expr: &radix_types::SpaceBoundExpr,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceSpaceBoundExpr> {
    use radix_types::SpaceBoundExpr;
    match expr {
        SpaceBoundExpr::Value(value) => {
            snapshot_space_axis_value(value, types, interner, resolver, module_identity)
                .map(InterfaceSpaceBoundExpr::Value)
        }
        SpaceBoundExpr::Binder(binder) => Ok(InterfaceSpaceBoundExpr::Binder(
            snapshot_space_bound_binder(*binder),
        )),
        SpaceBoundExpr::Projection { binder, steps, ty } => {
            if steps.is_empty() {
                return Err(FileInterfaceError::SpaceRefinementInvalid);
            }
            let steps = steps
                .iter()
                .map(|step| match step {
                    SpacePredicateProjectionStep::Axis { order, name } => {
                        InterfaceSpacePredicateProjectionStep::Axis {
                            order: *order,
                            name: interner.resolve(*name).to_owned(),
                        }
                    }
                    SpacePredicateProjectionStep::Method { order, name } => {
                        InterfaceSpacePredicateProjectionStep::Method {
                            order: *order,
                            name: interner.resolve(*name).to_owned(),
                        }
                    }
                })
                .collect();
            let ty = snapshot_interface_type_inner(
                *ty,
                types,
                interner,
                Some(resolver),
                module_identity,
            )?;
            Ok(InterfaceSpaceBoundExpr::Projection {
                binder: snapshot_space_bound_binder(*binder),
                steps,
                ty,
            })
        }
        SpaceBoundExpr::Unary { op, operand } => Ok(InterfaceSpaceBoundExpr::Unary {
            op: *op,
            operand: Box::new(snapshot_space_bound_expr(
                operand,
                types,
                interner,
                resolver,
                module_identity,
            )?),
        }),
        SpaceBoundExpr::Binary { op, lhs, rhs } => Ok(InterfaceSpaceBoundExpr::Binary {
            op: *op,
            lhs: Box::new(snapshot_space_bound_expr(
                lhs,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            rhs: Box::new(snapshot_space_bound_expr(
                rhs,
                types,
                interner,
                resolver,
                module_identity,
            )?),
        }),
        SpaceBoundExpr::InRange {
            value,
            start,
            end,
            inclusive,
            step,
            negated,
        } => Ok(InterfaceSpaceBoundExpr::InRange {
            value: Box::new(snapshot_space_bound_expr(
                value,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            start: Box::new(snapshot_space_bound_expr(
                start,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            end: Box::new(snapshot_space_bound_expr(
                end,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            inclusive: *inclusive,
            step: *step,
            negated: *negated,
        }),
        SpaceBoundExpr::InList {
            value,
            elements,
            negated,
        } => Ok(InterfaceSpaceBoundExpr::InList {
            value: Box::new(snapshot_space_bound_expr(
                value,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            elements: elements
                .iter()
                .map(|elem| {
                    snapshot_space_bound_expr(elem, types, interner, resolver, module_identity)
                })
                .collect::<FileInterfaceResult<Vec<_>>>()?,
            negated: *negated,
        }),
    }
}

/// Snapshot a checked [`radix_types::DependentSpaceSpec`] into a portable
/// [`InterfaceDependentSpace`] without persisting producer `DefId`s.
///
/// # Errors
/// Returns [`FileInterfaceError`] if any axis type, domain, or predicate expression cannot be
/// snapshotted.
pub fn snapshot_dependent_space_with_identity(
    spec: &radix_types::DependentSpaceSpec,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceDependentSpace> {
    use radix_types::DependentAxisDomain;
    let mut param_index_by_def = handroll::FxHashMap::default();
    let mut axis_order_by_def = handroll::FxHashMap::default();
    for axis in &spec.axes {
        axis_order_by_def.insert(axis.def_id, axis.order);
    }
    let collect_binder_indices =
        |expr: &radix_types::SpaceBoundExpr, out: &mut handroll::FxHashMap<DefId, u32>| {
            fn walk(expr: &radix_types::SpaceBoundExpr, out: &mut handroll::FxHashMap<DefId, u32>) {
                use radix_types::SpaceBoundExpr;
                match expr {
                    SpaceBoundExpr::Value(_) => {}
                    SpaceBoundExpr::Binder(radix_types::SpaceBoundBinder::ValueParam {
                        def_id,
                        index,
                    })
                    | SpaceBoundExpr::Projection {
                        binder: radix_types::SpaceBoundBinder::ValueParam { def_id, index },
                        ..
                    } => {
                        out.insert(*def_id, *index);
                    }
                    SpaceBoundExpr::Binder(_) | SpaceBoundExpr::Projection { .. } => {}
                    SpaceBoundExpr::Unary { operand, .. } => walk(operand, out),
                    SpaceBoundExpr::Binary { lhs, rhs, .. } => {
                        walk(lhs, out);
                        walk(rhs, out);
                    }
                    SpaceBoundExpr::InRange {
                        value, start, end, ..
                    } => {
                        walk(value, out);
                        walk(start, out);
                        walk(end, out);
                    }
                    SpaceBoundExpr::InList {
                        value, elements, ..
                    } => {
                        walk(value, out);
                        for elem in elements {
                            walk(elem, out);
                        }
                    }
                }
            }
            walk(expr, out);
        };
    let mut axes = Vec::with_capacity(spec.axes.len());
    for axis in &spec.axes {
        let domain = match &axis.domain {
            DependentAxisDomain::Values(values) => {
                for expr in values {
                    collect_binder_indices(expr, &mut param_index_by_def);
                }
                InterfaceDependentAxisDomain::Values(
                    values
                        .iter()
                        .map(|expr| {
                            snapshot_space_bound_expr(
                                expr,
                                types,
                                interner,
                                resolver,
                                module_identity,
                            )
                        })
                        .collect::<FileInterfaceResult<Vec<_>>>()?,
                )
            }
            DependentAxisDomain::IntRange {
                start,
                end,
                inclusive,
                step,
            } => {
                collect_binder_indices(start, &mut param_index_by_def);
                collect_binder_indices(end, &mut param_index_by_def);
                InterfaceDependentAxisDomain::IntRange {
                    start: snapshot_space_bound_expr(
                        start,
                        types,
                        interner,
                        resolver,
                        module_identity,
                    )?,
                    end: snapshot_space_bound_expr(
                        end,
                        types,
                        interner,
                        resolver,
                        module_identity,
                    )?,
                    inclusive: *inclusive,
                    step: *step,
                }
            }
            DependentAxisDomain::Space(space_ref) => InterfaceDependentAxisDomain::Space(
                snapshot_space_ref(space_ref, types, interner, Some(resolver), module_identity)?,
            ),
        };
        let deps = axis
            .deps
            .iter()
            .map(|dep_id| {
                if let Some(&order) = axis_order_by_def.get(dep_id) {
                    Ok(InterfaceSpaceBoundBinder::Axis { order })
                } else if let Some(&index) = param_index_by_def.get(dep_id) {
                    Ok(InterfaceSpaceBoundBinder::ValueParam { index })
                } else {
                    Err(FileInterfaceError::SpaceRefinementInvalid)
                }
            })
            .collect::<FileInterfaceResult<Vec<_>>>()?;
        axes.push(InterfaceDependentAxis {
            name: interner.resolve(axis.name).to_owned(),
            ty: snapshot_interface_type_inner(
                axis.ty,
                types,
                interner,
                Some(resolver),
                module_identity,
            )?,
            domain,
            deps,
        });
    }
    collect_binder_indices(&spec.predicate, &mut param_index_by_def);
    let predicate =
        snapshot_space_bound_expr(&spec.predicate, types, interner, resolver, module_identity)?;
    let value_param_deps = spec
        .value_param_deps
        .iter()
        .map(|dep_id| {
            param_index_by_def
                .get(dep_id)
                .copied()
                .ok_or(FileInterfaceError::SpaceRefinementInvalid)
        })
        .collect::<FileInterfaceResult<Vec<_>>>()?;
    Ok(InterfaceDependentSpace {
        type_param_names: spec
            .type_param_names
            .iter()
            .map(|name| interner.resolve(*name).to_owned())
            .collect(),
        axes,
        predicate,
        value_param_deps,
    })
}

/// Snapshot a checked [`radix_types::SpaceBinderSpec`] into a portable
/// [`InterfaceSpaceBinder`] without persisting producer `DefId`s.
///
/// # Errors
/// Returns [`FileInterfaceError`] if the base domain, fiber body, or family descriptor cannot be
/// snapshotted.
pub fn snapshot_space_binder_with_identity(
    spec: &radix_types::SpaceBinderSpec,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceSpaceBinder> {
    let domain = snapshot_space_ref(
        &spec.domain,
        types,
        interner,
        Some(resolver),
        module_identity,
    )?;
    let body = match &spec.body {
        radix_types::SpaceRef::Apply { base, span } => InterfaceSpaceBinderBody::Apply {
            base: snapshot_space_ref(base, types, interner, Some(resolver), module_identity)?,
            span: *span,
        },
        other => InterfaceSpaceBinderBody::Ref(snapshot_space_ref(
            other,
            types,
            interner,
            Some(resolver),
            module_identity,
        )?),
    };
    let body_fiber = match &spec.body_fiber {
        None => None,
        Some(radix_types::SpaceBinderFiber::Constant(fiber_ref)) => {
            Some(InterfaceSpaceBinderFiber::Constant(snapshot_space_ref(
                fiber_ref,
                types,
                interner,
                Some(resolver),
                module_identity,
            )?))
        }
        Some(radix_types::SpaceBinderFiber::ConstantDomain {
            root_def_id,
            generic_args,
            domain,
        }) => Some(InterfaceSpaceBinderFiber::ConstantDomain {
            root: snapshot_nominal_descriptor(
                *root_def_id,
                InterfaceNominalKind::Space,
                interner,
                Some(resolver),
                module_identity,
            )?,
            generic_args: generic_args
                .iter()
                .map(|arg| {
                    snapshot_applied_arg_with_params(
                        arg,
                        types,
                        interner,
                        Some(resolver),
                        module_identity,
                        &[],
                    )
                })
                .collect::<FileInterfaceResult<Vec<_>>>()?,
            domain: snapshot_space_domain_with_identity(
                domain,
                types,
                interner,
                resolver,
                module_identity,
            )?,
        }),
        Some(radix_types::SpaceBinderFiber::Family {
            root_def_id,
            generic_args,
            dependent_domain,
            binder_param_index,
            binder_param_ty,
            ..
        }) => Some(InterfaceSpaceBinderFiber::Family {
            root: snapshot_nominal_descriptor(
                *root_def_id,
                InterfaceNominalKind::Space,
                interner,
                Some(resolver),
                module_identity,
            )?,
            generic_args: generic_args
                .iter()
                .map(|arg| {
                    snapshot_applied_arg_with_params(
                        arg,
                        types,
                        interner,
                        Some(resolver),
                        module_identity,
                        &[],
                    )
                })
                .collect::<FileInterfaceResult<Vec<_>>>()?,
            dependent_domain: dependent_domain
                .as_ref()
                .map(|dep| {
                    snapshot_dependent_space_with_identity(
                        dep,
                        types,
                        interner,
                        resolver,
                        module_identity,
                    )
                })
                .transpose()?,
            binder_param_index: *binder_param_index,
            binder_param_ty: snapshot_interface_type_inner(
                *binder_param_ty,
                types,
                interner,
                Some(resolver),
                module_identity,
            )?,
        }),
        Some(radix_types::SpaceBinderFiber::Nested) => Some(InterfaceSpaceBinderFiber::Nested),
    };
    Ok(InterfaceSpaceBinder {
        op: spec.op,
        domain,
        binder_name: interner.resolve(spec.binder_name).to_owned(),
        body,
        body_fiber,
        span: spec.span,
    })
}

fn import_space_bound_binder(
    binder: InterfaceSpaceBoundBinder,
    value_param_defs: &[DefId],
    axis_defs: &[DefId],
    max_axis_order: Option<u32>,
) -> FileInterfaceResult<radix_types::SpaceBoundBinder> {
    match binder {
        InterfaceSpaceBoundBinder::ValueParam { index } => {
            let Some(&def_id) = value_param_defs.get(index as usize) else {
                return Err(FileInterfaceError::UnboundFamilyBinder { index });
            };
            Ok(radix_types::SpaceBoundBinder::ValueParam { def_id, index })
        }
        InterfaceSpaceBoundBinder::Axis { order } => {
            if max_axis_order.is_some_and(|limit| order >= limit) {
                return Err(FileInterfaceError::UnboundFamilyBinder { index: order });
            }
            let Some(&def_id) = axis_defs.get(order as usize) else {
                return Err(FileInterfaceError::UnboundFamilyBinder { index: order });
            };
            Ok(radix_types::SpaceBoundBinder::Axis { def_id, order })
        }
    }
}

fn import_space_bound_expr(
    expr: &InterfaceSpaceBoundExpr,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
    interface_identity: Option<&InterfaceLibraryIdentity>,
    value_param_defs: &[DefId],
    axis_defs: &[DefId],
    max_axis_order: Option<u32>,
) -> FileInterfaceResult<radix_types::SpaceBoundExpr> {
    use radix_types::SpaceBoundExpr;
    match expr {
        InterfaceSpaceBoundExpr::Value(value) => {
            import_space_axis_value(value, types, interner, resolver, interface_identity)
                .map(SpaceBoundExpr::Value)
        }
        InterfaceSpaceBoundExpr::Binder(binder) => {
            import_space_bound_binder(*binder, value_param_defs, axis_defs, max_axis_order)
                .map(SpaceBoundExpr::Binder)
        }
        InterfaceSpaceBoundExpr::Projection { binder, steps, ty } => {
            if steps.is_empty() {
                return Err(FileInterfaceError::SpaceRefinementInvalid);
            }
            let binder =
                import_space_bound_binder(*binder, value_param_defs, axis_defs, max_axis_order)?;
            let steps = steps
                .iter()
                .map(|step| match step {
                    InterfaceSpacePredicateProjectionStep::Axis { order, name } => {
                        SpacePredicateProjectionStep::Axis {
                            order: *order,
                            name: interner.intern(name),
                        }
                    }
                    InterfaceSpacePredicateProjectionStep::Method { order, name } => {
                        SpacePredicateProjectionStep::Method {
                            order: *order,
                            name: interner.intern(name),
                        }
                    }
                })
                .collect();
            let ty = import_interface_type_with_identity(
                ty,
                types,
                interner,
                resolver,
                interface_identity,
            )?;
            Ok(SpaceBoundExpr::Projection { binder, steps, ty })
        }
        InterfaceSpaceBoundExpr::Unary { op, operand } => Ok(SpaceBoundExpr::Unary {
            op: *op,
            operand: Box::new(import_space_bound_expr(
                operand,
                types,
                interner,
                resolver,
                interface_identity,
                value_param_defs,
                axis_defs,
                max_axis_order,
            )?),
        }),
        InterfaceSpaceBoundExpr::Binary { op, lhs, rhs } => Ok(SpaceBoundExpr::Binary {
            op: *op,
            lhs: Box::new(import_space_bound_expr(
                lhs,
                types,
                interner,
                resolver,
                interface_identity,
                value_param_defs,
                axis_defs,
                max_axis_order,
            )?),
            rhs: Box::new(import_space_bound_expr(
                rhs,
                types,
                interner,
                resolver,
                interface_identity,
                value_param_defs,
                axis_defs,
                max_axis_order,
            )?),
        }),
        InterfaceSpaceBoundExpr::InRange {
            value,
            start,
            end,
            inclusive,
            step,
            negated,
        } => Ok(SpaceBoundExpr::InRange {
            value: Box::new(import_space_bound_expr(
                value,
                types,
                interner,
                resolver,
                interface_identity,
                value_param_defs,
                axis_defs,
                max_axis_order,
            )?),
            start: Box::new(import_space_bound_expr(
                start,
                types,
                interner,
                resolver,
                interface_identity,
                value_param_defs,
                axis_defs,
                max_axis_order,
            )?),
            end: Box::new(import_space_bound_expr(
                end,
                types,
                interner,
                resolver,
                interface_identity,
                value_param_defs,
                axis_defs,
                max_axis_order,
            )?),
            inclusive: *inclusive,
            step: *step,
            negated: *negated,
        }),
        InterfaceSpaceBoundExpr::InList {
            value,
            elements,
            negated,
        } => Ok(SpaceBoundExpr::InList {
            value: Box::new(import_space_bound_expr(
                value,
                types,
                interner,
                resolver,
                interface_identity,
                value_param_defs,
                axis_defs,
                max_axis_order,
            )?),
            elements: elements
                .iter()
                .map(|elem| {
                    import_space_bound_expr(
                        elem,
                        types,
                        interner,
                        resolver,
                        interface_identity,
                        value_param_defs,
                        axis_defs,
                        max_axis_order,
                    )
                })
                .collect::<FileInterfaceResult<Vec<_>>>()?,
            negated: *negated,
        }),
    }
}

/// Import a portable [`InterfaceDependentSpace`] into consumer-local arenas, validating that
/// every value-parameter and strictly-earlier-axis binder index is in bounds.
///
/// # Errors
/// Returns [`FileInterfaceError::UnboundFamilyBinder`] or [`FileInterfaceError::SpaceRefinementInvalid`]
/// when binder indices are stale, cyclic, or out of range.
pub fn import_dependent_space_with_identity(
    snapshot: &InterfaceDependentSpace,
    space_def_id: DefId,
    value_param_defs: &[DefId],
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: &mut Resolver,
    interface_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<radix_types::DependentSpaceSpec> {
    use radix_types::DependentAxisDomain;
    let axis_defs: Vec<DefId> = (0..snapshot.axes.len())
        .map(|_| resolver.fresh_def_id())
        .collect();
    let mut axes = Vec::with_capacity(snapshot.axes.len());
    for (order_usize, axis) in snapshot.axes.iter().enumerate() {
        let order =
            u32::try_from(order_usize).map_err(|_| FileInterfaceError::SpaceRefinementInvalid)?;
        let ty = import_interface_type_with_identity(
            &axis.ty,
            types,
            interner,
            resolver,
            interface_identity,
        )?;
        let domain = match &axis.domain {
            InterfaceDependentAxisDomain::Values(values) => DependentAxisDomain::Values(
                values
                    .iter()
                    .map(|expr| {
                        import_space_bound_expr(
                            expr,
                            types,
                            interner,
                            resolver,
                            interface_identity,
                            value_param_defs,
                            &axis_defs,
                            Some(order),
                        )
                    })
                    .collect::<FileInterfaceResult<Vec<_>>>()?,
            ),
            InterfaceDependentAxisDomain::IntRange {
                start,
                end,
                inclusive,
                step,
            } => DependentAxisDomain::IntRange {
                start: import_space_bound_expr(
                    start,
                    types,
                    interner,
                    resolver,
                    interface_identity,
                    value_param_defs,
                    &axis_defs,
                    Some(order),
                )?,
                end: import_space_bound_expr(
                    end,
                    types,
                    interner,
                    resolver,
                    interface_identity,
                    value_param_defs,
                    &axis_defs,
                    Some(order),
                )?,
                inclusive: *inclusive,
                step: *step,
            },
            InterfaceDependentAxisDomain::Space(source) => {
                DependentAxisDomain::Space(import_space_ref_with_identity(
                    source,
                    types,
                    interner,
                    Some(resolver),
                    interface_identity,
                )?)
            }
        };
        let mut deps = Vec::with_capacity(axis.deps.len());
        for &dep in &axis.deps {
            let resolved =
                import_space_bound_binder(dep, value_param_defs, &axis_defs, Some(order))?;
            deps.push(resolved.def_id());
        }
        axes.push(radix_types::DependentAxisSpec {
            def_id: axis_defs[order_usize],
            name: interner.intern(&axis.name),
            order,
            ty,
            domain,
            deps,
        });
    }
    let predicate = import_space_bound_expr(
        &snapshot.predicate,
        types,
        interner,
        resolver,
        interface_identity,
        value_param_defs,
        &axis_defs,
        None,
    )?;
    let mut value_param_deps = Vec::with_capacity(snapshot.value_param_deps.len());
    for &index in &snapshot.value_param_deps {
        let Some(&def_id) = value_param_defs.get(index as usize) else {
            return Err(FileInterfaceError::UnboundFamilyBinder { index });
        };
        value_param_deps.push(def_id);
    }
    Ok(radix_types::DependentSpaceSpec {
        space_def_id,
        type_param_names: snapshot
            .type_param_names
            .iter()
            .map(|name| interner.intern(name))
            .collect(),
        axes,
        predicate,
        value_param_deps,
    })
}

/// Validate that `witness_kinds` agrees with `params`.
///
/// An empty `witness_kinds` vector is accepted for non-family or legacy exports.
/// Otherwise its length must equal `params.len()` and every `Some(_)` entry must
/// correspond to a [`GenericParamKind::Type`] parameter.
///
/// # Errors
/// Returns [`FileInterfaceError::InvalidWitnessKinds`] on any mismatch.
pub fn validate_space_export_witnesses(
    params: &[InterfaceGenericParam],
    witness_kinds: &[Option<radix_syntax::SpaceParamKind>],
) -> FileInterfaceResult<()> {
    if witness_kinds.is_empty() {
        return Ok(());
    }
    if witness_kinds.len() != params.len() {
        return Err(FileInterfaceError::InvalidWitnessKinds);
    }
    for (param, kind) in params.iter().zip(witness_kinds) {
        if kind.is_some() && param.kind != GenericParamKind::Type {
            return Err(FileInterfaceError::InvalidWitnessKinds);
        }
    }
    Ok(())
}

/// Validate that every [`InterfaceSpaceRef::Param`] index is within `space_param_count`
/// and every [`InterfaceSpaceRef::BinderVar`] depth is within the enclosing `Binder` stack.
///
/// # Errors
/// Returns [`FileInterfaceError::UnboundFamilyBinder`] or
/// [`FileInterfaceError::SpaceRefinementInvalid`] on invalid indices or inverted spans.
pub fn validate_interface_space_ref_binders(
    space: &InterfaceSpaceRef,
    space_param_count: usize,
    binder_depth: u32,
) -> FileInterfaceResult<()> {
    match space {
        InterfaceSpaceRef::Named(_) => Ok(()),
        InterfaceSpaceRef::Param { index } => {
            if (*index as usize) >= space_param_count {
                return Err(FileInterfaceError::UnboundFamilyBinder { index: *index });
            }
            Ok(())
        }
        InterfaceSpaceRef::BinderVar { depth } => {
            if *depth >= binder_depth {
                return Err(FileInterfaceError::UnboundFamilyBinder { index: *depth });
            }
            Ok(())
        }
        InterfaceSpaceRef::Binder {
            domain, body, span, ..
        } => {
            if span.0 > span.1 {
                return Err(FileInterfaceError::SpaceRefinementInvalid);
            }
            validate_interface_space_ref_binders(domain, space_param_count, binder_depth)?;
            let next_depth =
                binder_depth
                    .checked_add(1)
                    .ok_or(FileInterfaceError::UnboundFamilyBinder {
                        index: binder_depth,
                    })?;
            validate_interface_space_ref_binders(body, space_param_count, next_depth)
        }
        InterfaceSpaceRef::Specialize { base, args } => {
            validate_interface_space_ref_binders(base, space_param_count, binder_depth)?;
            for arg in args {
                if let InterfaceAppliedArg::Type(ty) = arg {
                    validate_interface_type_binders(ty, space_param_count, binder_depth)?;
                }
            }
            Ok(())
        }
        InterfaceSpaceRef::Refine { base, span, .. } => {
            if span.0 > span.1 {
                return Err(FileInterfaceError::SpaceRefinementInvalid);
            }
            validate_interface_space_ref_binders(base, space_param_count, binder_depth)
        }
        InterfaceSpaceRef::Mapping { domain, codomain } => {
            validate_interface_space_ref_binders(domain, space_param_count, binder_depth)?;
            validate_interface_space_ref_binders(codomain, space_param_count, binder_depth)
        }
        InterfaceSpaceRef::Binary { left, right, .. }
        | InterfaceSpaceRef::Relation { left, right } => {
            validate_interface_space_ref_binders(left, space_param_count, binder_depth)?;
            validate_interface_space_ref_binders(right, space_param_count, binder_depth)
        }
    }
}

fn validate_interface_type_binders(
    ty: &InterfaceTypeSnapshot,
    space_param_count: usize,
    binder_depth: u32,
) -> FileInterfaceResult<()> {
    match ty {
        InterfaceTypeSnapshot::Point(space) => {
            validate_interface_space_ref_binders(space, space_param_count, binder_depth)
        }
        InterfaceTypeSnapshot::Field {
            domain, element, ..
        } => {
            validate_interface_space_ref_binders(domain, space_param_count, binder_depth)?;
            validate_interface_type_binders(element, space_param_count, binder_depth)
        }
        InterfaceTypeSnapshot::Array(inner)
        | InterfaceTypeSnapshot::BoundedArray(inner, _)
        | InterfaceTypeSnapshot::RangedArray { element: inner, .. }
        | InterfaceTypeSnapshot::Queue(inner)
        | InterfaceTypeSnapshot::BoundedQueue(inner, _)
        | InterfaceTypeSnapshot::Stack(inner)
        | InterfaceTypeSnapshot::BoundedStack(inner, _)
        | InterfaceTypeSnapshot::Heap(inner, _, _)
        | InterfaceTypeSnapshot::Set(inner)
        | InterfaceTypeSnapshot::Promissum(inner)
        | InterfaceTypeSnapshot::Cursor(inner)
        | InterfaceTypeSnapshot::Tensor(inner, _)
        | InterfaceTypeSnapshot::Vector(inner, _)
        | InterfaceTypeSnapshot::Matrix(inner, _)
        | InterfaceTypeSnapshot::Sparsa(inner, _)
        | InterfaceTypeSnapshot::Atomic(inner)
        | InterfaceTypeSnapshot::Complex(inner)
        | InterfaceTypeSnapshot::Intervallum(inner)
        | InterfaceTypeSnapshot::Option(inner)
        | InterfaceTypeSnapshot::Ref(_, inner) => {
            validate_interface_type_binders(inner, space_param_count, binder_depth)
        }
        InterfaceTypeSnapshot::Map(a, b)
        | InterfaceTypeSnapshot::Ledger(a, b)
        | InterfaceTypeSnapshot::PromissumFailable(a, b)
        | InterfaceTypeSnapshot::AsyncCursor(a, b) => {
            validate_interface_type_binders(a, space_param_count, binder_depth)?;
            validate_interface_type_binders(b, space_param_count, binder_depth)
        }
        InterfaceTypeSnapshot::Record(fields) => {
            for field_ty in fields.values() {
                validate_interface_type_binders(field_ty, space_param_count, binder_depth)?;
            }
            Ok(())
        }
        InterfaceTypeSnapshot::Union(items)
        | InterfaceTypeSnapshot::Intersection(items)
        | InterfaceTypeSnapshot::Tuple(items) => {
            for item in items {
                validate_interface_type_binders(item, space_param_count, binder_depth)?;
            }
            Ok(())
        }
        InterfaceTypeSnapshot::Applied(base, args) => {
            validate_interface_type_binders(base, space_param_count, binder_depth)?;
            for arg in args {
                if let InterfaceAppliedArg::Type(ty) = arg {
                    validate_interface_type_binders(ty, space_param_count, binder_depth)?;
                }
            }
            Ok(())
        }
        InterfaceTypeSnapshot::Func(callable) => {
            for param in &callable.params {
                validate_interface_type_binders(&param.ty, space_param_count, binder_depth)?;
            }
            validate_interface_type_binders(&callable.ret, space_param_count, binder_depth)?;
            if let Some(err) = &callable.err {
                validate_interface_type_binders(err, space_param_count, binder_depth)?;
            }
            Ok(())
        }
        InterfaceTypeSnapshot::Primitive(_)
        | InterfaceTypeSnapshot::TensorEdgePolicy(_)
        | InterfaceTypeSnapshot::SizedNumeric(_, _)
        | InterfaceTypeSnapshot::Bits(_)
        | InterfaceTypeSnapshot::Pages(_)
        | InterfaceTypeSnapshot::ModularWord(_)
        | InterfaceTypeSnapshot::SaturatingWord(_)
        | InterfaceTypeSnapshot::RangedInt { .. }
        | InterfaceTypeSnapshot::PolicyFloat(_, _)
        | InterfaceTypeSnapshot::SizedInstans(_)
        | InterfaceTypeSnapshot::Param(_)
        | InterfaceTypeSnapshot::BuiltinNominal(_)
        | InterfaceTypeSnapshot::Nominal(_) => Ok(()),
    }
}

/// Snapshot a declared `implet` reference as a contract nominal and ordered type arguments.
///
/// The caller supplies a resolved contract `DefId` and argument IDs from the matching analysis.
/// An empty argument list produces the bare nominal; otherwise the result is an `Applied` snapshot.
/// Home-module identity follows `snapshot_interface_type_with_identity`. Inputs remain unchanged;
/// this operation trusts that the definition actually denotes a contract and does not check arity.
///
/// # Errors
///
/// Returns `FileInterfaceError` if the contract cannot be named or any argument has an unsupported
/// type, index, or constraint as described by `snapshot_interface_type`.
///
/// # Panics
///
/// Panics if a visited type/index ID or symbol is outside the supplied arenas. IDs and names from a
/// different analysis are not checked for ownership; callers must supply coherent companion state.
pub fn snapshot_contract_ref_with_identity(
    contract: &radix_types::ContractRef,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceTypeSnapshot> {
    let base = snapshot_nominal_type(
        contract.contract,
        InterfaceNominalKind::Interface,
        interner,
        Some(resolver),
        module_identity,
    )?;
    if contract.args.is_empty() {
        return Ok(base);
    }
    let args = contract
        .args
        .iter()
        .map(|arg| {
            snapshot_interface_type_inner(*arg, types, interner, Some(resolver), module_identity)
                .map(InterfaceAppliedArg::Type)
        })
        .collect::<FileInterfaceResult<Vec<_>>>()?;
    Ok(InterfaceTypeSnapshot::Applied(Box::new(base), args))
}

/// Remap an `implet` reference and require an interface nominal, optionally applied to type
/// arguments.
///
/// The resolver must already register referenced nominals in the supplied consumer arenas. Returns
/// a consumer-local `ContractRef`; an unapplied nominal has an empty argument list. Application
/// arity and bounds are not checked here. Types, indices, and symbols allocated before an error
/// remain.
///
/// # Errors
///
/// Propagates type-import failures, including unknown/ambiguous nominals and invalid index
/// arithmetic or invalid eligibility contracts in nested callable types. Returns
/// `NominalTypeUnsupported` with kind `Interface` for a non-interface base, any size argument,
/// or any other imported shape that cannot be represented by `ContractRef`.
///
/// # Panics
///
/// Can panic if resolver-held type IDs do not belong to `types`; the supplied state must be
/// coherent.
pub fn import_contract_ref_with_resolver(
    snapshot: &InterfaceTypeSnapshot,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
) -> FileInterfaceResult<radix_types::ContractRef> {
    let ty = import_interface_type_inner(
        snapshot,
        types,
        interner,
        ImportContext::new(Some(resolver), None),
    )?;
    let contract_ref = match types.get(ty) {
        Type::Interface(contract) => Some(radix_types::ContractRef {
            contract: *contract,
            args: Vec::new(),
        }),
        Type::Applied(base, args) => match types.get(*base) {
            Type::Interface(contract) => args
                .iter()
                .map(|arg| match arg {
                    radix_types::AppliedArg::Type(arg) => Some(*arg),
                    radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
                })
                .collect::<Option<Vec<_>>>()
                .map(|args| radix_types::ContractRef {
                    contract: *contract,
                    args,
                }),
            _ => None,
        },
        _ => None,
    };
    contract_ref.ok_or(FileInterfaceError::NominalTypeUnsupported {
        kind: InterfaceNominalKind::Interface,
    })
}

/// Replace a definition ID with a builtin registry tag or an owned name and home-module identity.
///
/// Builtin recognition must precede the module fallback: assigning a provider's identity to a
/// compiler-injected frame declaration would prevent consumer-side builtin lookup. Semantic
/// snapshots always record an authoritative kind; this helper does not re-check the symbol's
/// declaration kind.
fn snapshot_nominal_descriptor(
    def_id: DefId,
    kind: InterfaceNominalKind,
    interner: &Interner,
    resolver: Option<&Resolver>,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceNominalType> {
    let Some(resolver) = resolver else {
        return Err(FileInterfaceError::NominalTypeUnsupported { kind });
    };
    let Some(symbol) = resolver.get_symbol(def_id) else {
        return Err(FileInterfaceError::NominalTypeUnsupported { kind });
    };
    let identity = resolver
        .nominal_module_identity(def_id)
        .or_else(|| module_identity.cloned());
    Ok(InterfaceNominalType {
        kind,
        name: interner.resolve(symbol.name).to_owned(),
        identity,
        kind_guessed: false,
    })
}

fn snapshot_nominal_type(
    def_id: DefId,
    kind: InterfaceNominalKind,
    interner: &Interner,
    resolver: Option<&Resolver>,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceTypeSnapshot> {
    let Some(resolver_ref) = resolver else {
        return Err(FileInterfaceError::NominalTypeUnsupported { kind });
    };
    if let Some(builtin) = resolver_ref.builtin_nominal_for_def_id(kind, def_id) {
        return Ok(InterfaceTypeSnapshot::BuiltinNominal(builtin));
    }
    snapshot_nominal_descriptor(def_id, kind, interner, resolver, module_identity)
        .map(InterfaceTypeSnapshot::Nominal)
}

// TYPE IMPORT

/// Rebuild a structural snapshot in the consumer's type/index arenas and interner, without a
/// resolver.
///
/// Returns a `TypeId` owned by `types`, not the producer's numeric ID. Child order and argument
/// kinds are preserved, subject to type-table canonicalization. Parameter names are interned, not
/// checked against a generic declaration. This mutates the supplied arenas even when a later child
/// fails.
///
/// # Errors
///
/// Returns `FileInterfaceError` for any nested nominal, invalid index arithmetic, or invalid
/// eligibility contract in a nested callable type. Use `import_interface_type_with_resolver` for
/// nominals.
#[derive(Clone, Copy)]
pub struct ImportContext<'a> {
    pub resolver: Option<&'a Resolver>,
    pub interface_identity: Option<&'a InterfaceLibraryIdentity>,
    pub space_param_defs: &'a [DefId],
    pub binder_depth: u32,
}

impl<'a> ImportContext<'a> {
    /// Construct a default import context with no active space-parameter or binder scope.
    #[must_use]
    pub const fn new(
        resolver: Option<&'a Resolver>,
        interface_identity: Option<&'a InterfaceLibraryIdentity>,
    ) -> Self {
        Self {
            resolver,
            interface_identity,
            space_param_defs: &[],
            binder_depth: 0,
        }
    }
}

pub fn import_interface_type(
    snapshot: &InterfaceTypeSnapshot,
    types: &mut TypeTable,
    interner: &mut Interner,
) -> FileInterfaceResult<TypeId> {
    import_interface_type_inner(snapshot, types, interner, ImportContext::new(None, None))
}

/// Rebuild a snapshot using consumer-local `space T` witness parameter definitions so
/// positional [`InterfaceSpaceRef::Param`] indices never collide with shadowed top-level names.
///
/// # Errors
/// Returns [`FileInterfaceError::UnboundFamilyBinder`] if a positional parameter or binder
/// depth is out of bounds, or propagates any other type-import error.
pub fn import_interface_type_with_params(
    snapshot: &InterfaceTypeSnapshot,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
    interface_identity: Option<&InterfaceLibraryIdentity>,
    space_param_defs: &[DefId],
) -> FileInterfaceResult<TypeId> {
    import_interface_type_inner(
        snapshot,
        types,
        interner,
        ImportContext {
            resolver: Some(resolver),
            interface_identity,
            space_param_defs,
            binder_depth: 0,
        },
    )
}

/// Rebuild a snapshot using the consumer's registered nominal identities and semantic arenas.
///
/// Register nominal shells before importing recursive payloads. The resolver's stored type IDs must
/// belong to `types`, and its names to `interner`. Canonical identity misses never fall back to
/// local short names; identity-less references use ambiguity-checked legacy lookup. Success returns
/// a consumer-local type, not a proof of declaration legality, argument arity, or runtime-index
/// bounds. Arenas and interner may retain additions after failure.
///
/// # Errors
///
/// Returns `FileInterfaceError` for missing, ambiguous, or unknown canonical nominals, unavailable
/// builtins, invalid known index arithmetic, or an invalid eligibility contract in a nested
/// callable type.
///
/// # Panics
///
/// Can panic if resolver-held type IDs do not belong to the supplied type table.
pub fn import_interface_type_with_resolver(
    snapshot: &InterfaceTypeSnapshot,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
) -> FileInterfaceResult<TypeId> {
    import_interface_type_with_identity(snapshot, types, interner, resolver, None)
}

/// Rebuild a snapshot using the consumer's registered nominal identities while attributing any
/// imported space refinement witnesses to `interface_identity` when supplied.
///
/// # Errors
///
/// Same as [`import_interface_type_with_resolver`].
///
/// # Panics
///
/// Can panic if resolver-held type IDs do not belong to the supplied type table.
pub fn import_interface_type_with_identity(
    snapshot: &InterfaceTypeSnapshot,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
    interface_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<TypeId> {
    import_interface_type_inner(
        snapshot,
        types,
        interner,
        ImportContext::new(Some(resolver), interface_identity),
    )
}

/// Recursively intern a snapshot using one consumer context, returning at the first failed child.
///
/// Use type-table constructors where they define canonical container identity; do not reuse
/// producer IDs or derive type equality from formatted text. Generic names and indices are
/// transported without repeating declaration/typechecking validation.
fn import_interface_type_inner(
    snapshot: &InterfaceTypeSnapshot,
    types: &mut TypeTable,
    interner: &mut Interner,
    ctx: ImportContext<'_>,
) -> FileInterfaceResult<TypeId> {
    match snapshot {
        InterfaceTypeSnapshot::Primitive(primitive) => Ok(types.primitive(*primitive)),
        InterfaceTypeSnapshot::TensorEdgePolicy(policy) => Ok(types.tensor_edge_policy(*policy)),
        InterfaceTypeSnapshot::Array(element) => {
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            Ok(types.array(element))
        }
        InterfaceTypeSnapshot::BoundedArray(element, capacity) => {
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            let capacity = import_interface_index(capacity, types, interner)?;
            Ok(types.bounded_array(element, capacity))
        }
        InterfaceTypeSnapshot::RangedArray { element, min, max } => {
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            Ok(types.ranged_array(element, *min, *max))
        }
        InterfaceTypeSnapshot::Queue(element) => {
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            Ok(types.queue(element))
        }
        InterfaceTypeSnapshot::BoundedQueue(element, capacity) => {
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            let capacity = import_interface_index(capacity, types, interner)?;
            Ok(types.bounded_queue(element, capacity))
        }
        InterfaceTypeSnapshot::Stack(element) => {
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            Ok(types.stack(element))
        }
        InterfaceTypeSnapshot::BoundedStack(element, capacity) => {
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            let capacity = import_interface_index(capacity, types, interner)?;
            Ok(types.bounded_stack(element, capacity))
        }
        InterfaceTypeSnapshot::Heap(element, capacity, direction) => {
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            let capacity = capacity
                .as_ref()
                .map(|index| import_interface_index(index, types, interner))
                .transpose()?;
            Ok(types.heap(element, capacity, *direction))
        }
        InterfaceTypeSnapshot::Map(key, value) => {
            let key = import_interface_type_inner(key, types, interner, ctx)?;
            let value = import_interface_type_inner(value, types, interner, ctx)?;
            Ok(types.map(key, value))
        }
        InterfaceTypeSnapshot::Ledger(key, value) => {
            let key = import_interface_type_inner(key, types, interner, ctx)?;
            let value = import_interface_type_inner(value, types, interner, ctx)?;
            Ok(types.ledger(key, value))
        }
        InterfaceTypeSnapshot::Record(fields) => {
            let mut remapped = Vec::with_capacity(fields.len());
            for (name, field_ty) in fields {
                remapped.push((
                    interner.intern(name),
                    import_interface_type_inner(field_ty, types, interner, ctx)?,
                ));
            }
            Ok(types.record(remapped))
        }
        InterfaceTypeSnapshot::Set(element) => {
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            Ok(types.set(element))
        }
        InterfaceTypeSnapshot::Promissum(inner) => {
            let inner = import_interface_type_inner(inner, types, interner, ctx)?;
            Ok(types.promissum(inner))
        }
        InterfaceTypeSnapshot::PromissumFailable(success, alternate) => {
            let success = import_interface_type_inner(success, types, interner, ctx)?;
            let alternate = import_interface_type_inner(alternate, types, interner, ctx)?;
            Ok(
                if types.inhabited_error_channel(Some(alternate)).is_none() {
                    types.promissum(success)
                } else {
                    types.promissum_failable(success, alternate)
                },
            )
        }
        InterfaceTypeSnapshot::Cursor(inner) => {
            let inner = import_interface_type_inner(inner, types, interner, ctx)?;
            Ok(types.cursor(inner))
        }
        InterfaceTypeSnapshot::AsyncCursor(item, alternate) => {
            let item = import_interface_type_inner(item, types, interner, ctx)?;
            let alternate = import_interface_type_inner(alternate, types, interner, ctx)?;
            Ok(types.async_cursor(item, alternate))
        }
        InterfaceTypeSnapshot::Tensor(element, shape) => {
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            let shape = import_interface_index(shape, types, interner)?;
            Ok(types.tensor_with_shape(element, shape))
        }
        InterfaceTypeSnapshot::Vector(element, width) => {
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            let width = import_interface_index(width, types, interner)?;
            Ok(types.vector_with_width(element, width))
        }
        InterfaceTypeSnapshot::Matrix(element, shape) => {
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            let shape = import_interface_index(shape, types, interner)?;
            Ok(types.matrix_with_shape(element, shape))
        }
        InterfaceTypeSnapshot::Sparsa(element, shape) => {
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            let shape = import_interface_index(shape, types, interner)?;
            Ok(types.sparsa_with_shape(element, shape))
        }
        InterfaceTypeSnapshot::Atomic(element) => {
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            Ok(types.atomic(element))
        }
        InterfaceTypeSnapshot::Complex(element) => {
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            Ok(types.complex(element))
        }
        InterfaceTypeSnapshot::Intervallum(bound) => {
            let bound = import_interface_type_inner(bound, types, interner, ctx)?;
            Ok(types.intervallum(bound))
        }
        InterfaceTypeSnapshot::SizedNumeric(primitive, width) => {
            Ok(types.sized_numeric(*primitive, *width))
        }
        InterfaceTypeSnapshot::Bits(width) => Ok(types.intern(Type::Bits(*width))),
        InterfaceTypeSnapshot::Pages(count) => {
            let count = import_interface_index(count, types, interner)?;
            Ok(types.pages(count))
        }
        InterfaceTypeSnapshot::ModularWord(width) => Ok(types.intern(Type::ModularWord(*width))),
        InterfaceTypeSnapshot::SaturatingWord(width) => {
            Ok(types.intern(Type::SaturatingWord(*width)))
        }
        InterfaceTypeSnapshot::RangedInt {
            policy,
            width,
            lo,
            hi,
        } => Ok(types.ranged_int(*policy, *width, *lo, *hi)),
        InterfaceTypeSnapshot::PolicyFloat(policy, width) => {
            Ok(types.intern(Type::PolicyFloat(*policy, *width)))
        }
        InterfaceTypeSnapshot::SizedInstans(precision) => Ok(types.sized_instans(*precision)),
        InterfaceTypeSnapshot::Option(inner) => {
            let inner = import_interface_type_inner(inner, types, interner, ctx)?;
            Ok(types.option(inner))
        }
        InterfaceTypeSnapshot::Ref(mutability, inner) => {
            let inner = import_interface_type_inner(inner, types, interner, ctx)?;
            Ok(types.reference(*mutability, inner))
        }
        InterfaceTypeSnapshot::Func(callable) => {
            let sig = import_interface_callable_inner(callable, types, interner, ctx)?;
            Ok(types.intern(Type::Func(sig)))
        }
        InterfaceTypeSnapshot::Param(name) => Ok(types.intern(Type::Param(interner.intern(name)))),
        InterfaceTypeSnapshot::Applied(base, args) => {
            let base = import_interface_type_inner(base, types, interner, ctx)?;
            let args = args
                .iter()
                .map(|arg| import_applied_arg(arg, types, interner, ctx))
                .collect::<FileInterfaceResult<Vec<_>>>()?;
            Ok(types.intern(Type::Applied(base, args)))
        }
        InterfaceTypeSnapshot::Union(members) => {
            let members = members
                .iter()
                .map(|member| import_interface_type_inner(member, types, interner, ctx))
                .collect::<FileInterfaceResult<Vec<_>>>()?;
            Ok(types.intern(Type::Union(members)))
        }
        InterfaceTypeSnapshot::Intersection(members) => {
            let members = members
                .iter()
                .map(|member| import_interface_type_inner(member, types, interner, ctx))
                .collect::<FileInterfaceResult<Vec<_>>>()?;
            Ok(types.intern(Type::Intersection(members)))
        }
        InterfaceTypeSnapshot::Tuple(elements) => {
            let elements = elements
                .iter()
                .map(|element| import_interface_type_inner(element, types, interner, ctx))
                .collect::<FileInterfaceResult<Vec<_>>>()?;
            Ok(types.tuple(elements))
        }
        InterfaceTypeSnapshot::BuiltinNominal(builtin) => {
            let Some(resolver) = ctx.resolver else {
                return Err(FileInterfaceError::NominalTypeUnsupported {
                    kind: builtin.kind(),
                });
            };
            let Some(def_id) = resolver.builtin_nominal_def_id(*builtin) else {
                return Err(FileInterfaceError::NominalTypeUnsupported {
                    kind: builtin.kind(),
                });
            };
            let ty = match builtin.kind() {
                InterfaceNominalKind::Struct => Type::Struct(def_id),
                InterfaceNominalKind::Enum => Type::Enum(def_id),
                InterfaceNominalKind::Interface => Type::Interface(def_id),
                InterfaceNominalKind::Space => Type::Space(def_id),
            };
            Ok(types.intern(ty))
        }
        InterfaceTypeSnapshot::Nominal(nominal) => {
            import_nominal_type(nominal, types, interner, ctx.resolver)
        }
        InterfaceTypeSnapshot::Point(space) => {
            let space = import_space_ref_inner(space, types, interner, ctx)?;
            Ok(types.point(space))
        }
        InterfaceTypeSnapshot::Field {
            domain,
            element,
            layout,
        } => {
            let domain = import_space_ref_inner(domain, types, interner, ctx)?;
            let element = import_interface_type_inner(element, types, interner, ctx)?;
            Ok(types.intern(Type::Field {
                domain,
                element,
                layout: *layout,
            }))
        }
    }
}

fn import_applied_arg(
    arg: &InterfaceAppliedArg,
    types: &mut TypeTable,
    interner: &mut Interner,
    ctx: ImportContext<'_>,
) -> FileInterfaceResult<radix_types::AppliedArg> {
    match arg {
        InterfaceAppliedArg::Type(ty) => {
            import_interface_type_inner(ty, types, interner, ctx).map(radix_types::AppliedArg::Type)
        }
        InterfaceAppliedArg::Size(index) => {
            import_interface_index(index, types, interner).map(radix_types::AppliedArg::Size)
        }
        InterfaceAppliedArg::Via(policy) => {
            let lowered = match policy {
                InterfacePolicyArg::Policy(name) => {
                    radix_types::GenericPolicyArg::Policy(interner.intern(name))
                }
                InterfacePolicyArg::Param(name) => {
                    radix_types::GenericPolicyArg::Param(interner.intern(name))
                }
            };
            Ok(radix_types::AppliedArg::Policy(lowered))
        }
    }
}

fn interface_space_ref_identity<'a>(
    space: &'a InterfaceSpaceRef,
) -> Option<&'a InterfaceLibraryIdentity> {
    match space {
        InterfaceSpaceRef::Named(nominal) => nominal.identity.as_ref(),
        InterfaceSpaceRef::Specialize { base, .. } | InterfaceSpaceRef::Refine { base, .. } => {
            interface_space_ref_identity(base)
        }
        InterfaceSpaceRef::Mapping { domain, codomain } => {
            let domain_id = interface_space_ref_identity(domain);
            let codomain_id = interface_space_ref_identity(codomain);
            domain_id.filter(|id| Some(*id) == codomain_id)
        }
        InterfaceSpaceRef::Binary { .. }
        | InterfaceSpaceRef::Relation { .. }
        | InterfaceSpaceRef::Param { .. }
        | InterfaceSpaceRef::Binder { .. }
        | InterfaceSpaceRef::BinderVar { .. } => None,
    }
}

fn imported_refinement_identity(
    interface_identity: Option<&InterfaceLibraryIdentity>,
) -> Option<(String, Option<String>, Vec<String>)> {
    interface_identity.map(|identity| {
        (
            identity.provider.clone(),
            identity.package.clone(),
            identity.module_path.clone(),
        )
    })
}

/// Import a portable space reference into the consumer's arenas.
///
/// # Errors
/// Returns an error if a nominal or argument cannot be resolved.
pub fn import_space_ref(
    space: &InterfaceSpaceRef,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: Option<&Resolver>,
) -> FileInterfaceResult<radix_types::SpaceRef> {
    import_space_ref_with_identity(space, types, interner, resolver, None)
}

/// Import a portable space reference into the consumer's arenas, attributing imported refinement
/// witnesses to `interface_identity` when supplied.
///
/// # Errors
/// Returns an error if a nominal, argument, or refinement cannot be resolved.
pub fn import_space_ref_with_identity(
    space: &InterfaceSpaceRef,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: Option<&Resolver>,
    interface_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<radix_types::SpaceRef> {
    import_space_ref_inner(
        space,
        types,
        interner,
        ImportContext::new(resolver, interface_identity),
    )
}

/// Import a portable space reference while remapping [`InterfaceSpaceRef::Param`] indices
/// to consumer-local `space T` witness parameter definitions.
///
/// # Errors
/// Returns [`FileInterfaceError::UnboundFamilyBinder`] for out-of-range parameter or
/// binder indices, or propagates any nominal/refinement import failure.
pub fn import_space_ref_with_params(
    space: &InterfaceSpaceRef,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: Option<&Resolver>,
    interface_identity: Option<&InterfaceLibraryIdentity>,
    space_param_defs: &[DefId],
) -> FileInterfaceResult<radix_types::SpaceRef> {
    import_space_ref_inner(
        space,
        types,
        interner,
        ImportContext {
            resolver,
            interface_identity,
            space_param_defs,
            binder_depth: 0,
        },
    )
}

fn import_space_ref_inner(
    space: &InterfaceSpaceRef,
    types: &mut TypeTable,
    interner: &mut Interner,
    ctx: ImportContext<'_>,
) -> FileInterfaceResult<radix_types::SpaceRef> {
    match space {
        InterfaceSpaceRef::Named(nominal) => {
            let ty = import_nominal_type(nominal, types, interner, ctx.resolver)?;
            match types.get(ty) {
                Type::Space(def_id) => Ok(radix_types::SpaceRef::Named(*def_id)),
                _ => Err(FileInterfaceError::NominalTypeUnsupported {
                    kind: InterfaceNominalKind::Space,
                }),
            }
        }
        InterfaceSpaceRef::Param { index } => ctx
            .space_param_defs
            .get(*index as usize)
            .copied()
            .map(radix_types::SpaceRef::Named)
            .ok_or(FileInterfaceError::UnboundFamilyBinder { index: *index }),
        InterfaceSpaceRef::BinderVar { depth } => {
            if *depth >= ctx.binder_depth {
                Err(FileInterfaceError::UnboundFamilyBinder { index: *depth })
            } else {
                Err(FileInterfaceError::FamilyWitnessUnsupported)
            }
        }
        InterfaceSpaceRef::Binder {
            op,
            domain,
            body,
            span,
        } => {
            if span.0 > span.1 {
                return Err(FileInterfaceError::SpaceRefinementInvalid);
            }
            let domain = import_space_ref_inner(domain, types, interner, ctx)?;
            let next_depth =
                ctx.binder_depth
                    .checked_add(1)
                    .ok_or(FileInterfaceError::UnboundFamilyBinder {
                        index: ctx.binder_depth,
                    })?;
            let body_ctx = ImportContext {
                binder_depth: next_depth,
                ..ctx
            };
            let body = import_space_ref_inner(body, types, interner, body_ctx)?;
            Ok(radix_types::SpaceRef::Binder {
                op: *op,
                domain: Box::new(domain),
                body: Box::new(body),
                span: *span,
            })
        }
        InterfaceSpaceRef::Specialize { base, args } => Ok(radix_types::SpaceRef::Specialize {
            base: Box::new(import_space_ref_inner(base, types, interner, ctx)?),
            args: args
                .iter()
                .map(|arg| import_applied_arg(arg, types, interner, ctx))
                .collect::<FileInterfaceResult<Vec<_>>>()?,
        }),
        InterfaceSpaceRef::Refine {
            base,
            span,
            predicate,
        } => {
            if span.0 > span.1 {
                return Err(FileInterfaceError::SpaceRefinementInvalid);
            }
            let refinement_identity = ctx
                .interface_identity
                .or_else(|| interface_space_ref_identity(base));
            let base = import_space_ref_inner(base, types, interner, ctx)?;
            let predicate = predicate
                .as_ref()
                .map(|predicate| {
                    let resolver = ctx
                        .resolver
                        .ok_or(FileInterfaceError::SpaceRefinementInvalid)?;
                    import_space_predicate_expr(
                        predicate,
                        types,
                        interner,
                        resolver,
                        refinement_identity,
                    )
                })
                .transpose()?;
            if let Some(predicate) = &predicate
                && let Ok(Some(domain)) = types.resolve_space_ref_domain_readonly(&base)
                && !validate_space_predicate_for_domain(predicate, &domain, types)
            {
                return Err(FileInterfaceError::SpaceRefinementInvalid);
            }
            let span = if let Some(predicate) = predicate {
                let key = radix_types::ImportedSpaceRefinementKey {
                    interface_identity: imported_refinement_identity(refinement_identity),
                    base: base.clone(),
                    source_span: *span,
                    predicate: predicate.clone(),
                };
                if let Some(existing) = types.imported_space_refinement(&key) {
                    existing
                } else {
                    let reserved = types
                        .reserve_imported_space_refinement()
                        .ok_or(FileInterfaceError::SpaceRefinementInvalid)?;
                    types.register_imported_space_refinement(key, reserved, predicate);
                    reserved
                }
            } else {
                types
                    .reserve_imported_space_refinement()
                    .ok_or(FileInterfaceError::SpaceRefinementInvalid)?
            };
            Ok(radix_types::SpaceRef::Refine {
                base: Box::new(base),
                span,
            })
        }
        InterfaceSpaceRef::Mapping { domain, codomain } => Ok(radix_types::SpaceRef::Mapping {
            domain: Box::new(import_space_ref_inner(domain, types, interner, ctx)?),
            codomain: Box::new(import_space_ref_inner(codomain, types, interner, ctx)?),
        }),
        InterfaceSpaceRef::Relation { left, right } => {
            if !interface_space_ref_refinements_present(left)
                || !interface_space_ref_refinements_present(right)
            {
                return Err(FileInterfaceError::SpaceRefinementInvalid);
            }
            Ok(radix_types::SpaceRef::Relation {
                left: Box::new(import_space_ref_inner(left, types, interner, ctx)?),
                right: Box::new(import_space_ref_inner(right, types, interner, ctx)?),
            })
        }
        InterfaceSpaceRef::Binary { left, op, right } => Ok(radix_types::SpaceRef::Binary {
            left: Box::new(import_space_ref_inner(left, types, interner, ctx)?),
            op: *op,
            right: Box::new(import_space_ref_inner(right, types, interner, ctx)?),
        }),
    }
}

pub fn validate_space_predicate_for_domain(
    expr: &SpacePredicateExpr,
    domain: &SpaceDomainSpec,
    types: &TypeTable,
) -> bool {
    validate_space_predicate_against_axes(expr, domain.axes.len(), types, &|index| {
        domain.axes.get(index).map(|axis| &axis.domain)
    })
}

/// Validate every nested space/mapping reference inside `domain`'s coordinate axes.
///
/// When `allow_deferred` is `true` (Phase 2, before every namespace's domains and mappings
/// are installed), unresolved nominal targets are permitted until Phase 2c revalidation.
pub fn validate_space_domain_references(
    domain: &SpaceDomainSpec,
    types: &mut TypeTable,
    allow_deferred: bool,
) -> bool {
    let mut active = handroll::FxHashSet::default();
    active.insert(domain.space_def_id);
    domain.axes.iter().all(|axis| match &axis.domain {
        SpaceAxisDomain::Values(_) | SpaceAxisDomain::IntRange { .. } => true,
        SpaceAxisDomain::Space(source) => {
            validate_space_ref_inner(source, types, allow_deferred, true, &mut active, 0)
        }
    })
}

/// Validate one installed mapping space's operands, alias chain, and nested references.
///
/// When `allow_deferred` is `true`, unresolved nominal targets are permitted until Phase 2c
/// revalidation.
pub fn validate_space_mapping_ref(
    space_def_id: DefId,
    types: &mut TypeTable,
    allow_deferred: bool,
) -> bool {
    let mut active = handroll::FxHashSet::default();
    validate_space_ref_inner(
        &radix_types::SpaceRef::Named(space_def_id),
        types,
        allow_deferred,
        false,
        &mut active,
        0,
    )
}

fn validate_space_ref_inner(
    source: &radix_types::SpaceRef,
    types: &mut TypeTable,
    allow_deferred: bool,
    require_monomorphic_mapping: bool,
    active: &mut handroll::FxHashSet<DefId>,
    depth: usize,
) -> bool {
    if depth >= 128 {
        return false;
    }
    match source {
        radix_types::SpaceRef::Apply { .. } | radix_types::SpaceRef::Binder { .. } => false,
        radix_types::SpaceRef::Named(def_id) => {
            if let Some(spec) = types.space_mapping(*def_id).cloned() {
                if require_monomorphic_mapping && !spec.type_param_names.is_empty() {
                    return false;
                }
                if !active.insert(*def_id) {
                    return false;
                }
                let ok = if !spec.type_param_names.is_empty() {
                    // Generic mapping declarations remain valid definitions when their own
                    // operand references resolve without cycles; specialized uses are checked
                    // separately via `SpaceRef::Specialize`.
                    if let Some(alias) = &spec.alias {
                        validate_space_ref_inner(
                            alias,
                            types,
                            allow_deferred,
                            false,
                            active,
                            depth + 1,
                        )
                    } else {
                        validate_space_ref_inner(
                            &spec.domain,
                            types,
                            allow_deferred,
                            false,
                            active,
                            depth + 1,
                        ) && validate_space_ref_inner(
                            &spec.codomain,
                            types,
                            allow_deferred,
                            false,
                            active,
                            depth + 1,
                        )
                    }
                } else {
                    match radix_types::space_mapping::mapping_operands(source, types) {
                        Ok(Some(operands)) => {
                            (!require_monomorphic_mapping || operands.refinements.is_empty())
                                && validate_space_ref_inner(
                                    &operands.domain,
                                    types,
                                    allow_deferred,
                                    false,
                                    active,
                                    depth + 1,
                                )
                                && validate_space_ref_inner(
                                    &operands.codomain,
                                    types,
                                    allow_deferred,
                                    false,
                                    active,
                                    depth + 1,
                                )
                        }
                        Ok(None) | Err(_) => false,
                    }
                };
                active.remove(def_id);
                ok
            } else if let Some(relation) = types.space_relation(*def_id).cloned() {
                if !is_distinct_relation_target(&relation, types, allow_deferred, *def_id) {
                    return false;
                }
                if !active.insert(*def_id) {
                    return false;
                }
                let ok = validate_space_ref_inner(
                    &relation,
                    types,
                    allow_deferred,
                    false,
                    active,
                    depth + 1,
                );
                active.remove(def_id);
                ok
            } else if let Some(spec) = types.space_domain(*def_id).cloned() {
                if !active.insert(*def_id) {
                    return false;
                }
                let ok = spec.axes.iter().all(|axis| match &axis.domain {
                    SpaceAxisDomain::Values(_) | SpaceAxisDomain::IntRange { .. } => true,
                    SpaceAxisDomain::Space(nested) => validate_space_ref_inner(
                        nested,
                        types,
                        allow_deferred,
                        true,
                        active,
                        depth + 1,
                    ),
                });
                active.remove(def_id);
                ok
            } else {
                allow_deferred
            }
        }
        radix_types::SpaceRef::Mapping { domain, codomain } => {
            validate_space_ref_inner(domain, types, allow_deferred, false, active, depth + 1)
                && validate_space_ref_inner(
                    codomain,
                    types,
                    allow_deferred,
                    false,
                    active,
                    depth + 1,
                )
        }
        radix_types::SpaceRef::Specialize { base, .. } => {
            if types.is_relation_ref(base) {
                return validate_space_ref_inner(
                    base,
                    types,
                    allow_deferred,
                    false,
                    active,
                    depth + 1,
                );
            }
            if radix_types::space_mapping::is_mapping_ref(base, types) {
                match radix_types::space_mapping::mapping_operands(source, types) {
                    Ok(Some(operands)) => {
                        (!require_monomorphic_mapping || operands.refinements.is_empty())
                            && validate_space_ref_inner(
                                &operands.domain,
                                types,
                                allow_deferred,
                                false,
                                active,
                                depth + 1,
                            )
                            && validate_space_ref_inner(
                                &operands.codomain,
                                types,
                                allow_deferred,
                                false,
                                active,
                                depth + 1,
                            )
                    }
                    Ok(None) | Err(_) => false,
                }
            } else {
                validate_space_ref_inner(base, types, allow_deferred, false, active, depth + 1)
            }
        }
        radix_types::SpaceRef::Refine { base, span } => {
            if !validate_space_ref_inner(base, types, allow_deferred, false, active, depth + 1) {
                return false;
            }
            if let Some(predicate) = types.space_refinement(*span).cloned()
                && let Ok(Some(domain)) = types.resolve_space_ref_domain_readonly(base)
                && !validate_space_predicate_for_domain(&predicate, &domain, types)
            {
                return false;
            }
            true
        }
        radix_types::SpaceRef::Binary { left, right, .. } => {
            validate_space_ref_inner(left, types, allow_deferred, false, active, depth + 1)
                && validate_space_ref_inner(right, types, allow_deferred, false, active, depth + 1)
        }
        radix_types::SpaceRef::Relation { left, right } => {
            (allow_deferred
                || (space_ref_refinements_present(left, types)
                    && space_ref_refinements_present(right, types)))
                && validate_space_ref_inner(left, types, allow_deferred, false, active, depth + 1)
                && validate_space_ref_inner(right, types, allow_deferred, false, active, depth + 1)
        }
    }
}

fn validate_space_predicate_against_axes<'a>(
    expr: &SpacePredicateExpr,
    rank: usize,
    types: &TypeTable,
    axis_domain_at: &impl Fn(usize) -> Option<&'a SpaceAxisDomain>,
) -> bool {
    match expr {
        SpacePredicateExpr::Value(_) => true,
        SpacePredicateExpr::Axis(index) => (*index as usize) < rank,
        SpacePredicateExpr::Projection { axis, steps, .. } => {
            let Some(axis_domain) = axis_domain_at(*axis as usize) else {
                return false;
            };
            validate_space_projection_steps(steps, axis_domain, types)
        }
        SpacePredicateExpr::Unary { operand, .. } => {
            validate_space_predicate_against_axes(operand, rank, types, axis_domain_at)
        }
        SpacePredicateExpr::Binary { lhs, rhs, .. } => {
            validate_space_predicate_against_axes(lhs, rank, types, axis_domain_at)
                && validate_space_predicate_against_axes(rhs, rank, types, axis_domain_at)
        }
        SpacePredicateExpr::InRange {
            value, start, end, ..
        } => {
            validate_space_predicate_against_axes(value, rank, types, axis_domain_at)
                && validate_space_predicate_against_axes(start, rank, types, axis_domain_at)
                && validate_space_predicate_against_axes(end, rank, types, axis_domain_at)
        }
        SpacePredicateExpr::InList {
            value, elements, ..
        } => {
            validate_space_predicate_against_axes(value, rank, types, axis_domain_at)
                && elements.iter().all(|element| {
                    validate_space_predicate_against_axes(element, rank, types, axis_domain_at)
                })
        }
    }
}

fn validate_space_projection_steps(
    steps: &[SpacePredicateProjectionStep],
    axis_domain: &SpaceAxisDomain,
    types: &TypeTable,
) -> bool {
    if steps.is_empty() {
        return false;
    }
    let SpaceAxisDomain::Space(source_ref) = axis_domain else {
        return false;
    };
    if radix_types::space_mapping::is_mapping_ref(source_ref, types) {
        return false;
    }
    let mut current_domain = match types.resolve_space_ref_domain_readonly(source_ref) {
        Ok(Some(domain)) => domain,
        // Forward cross-namespace import ordering may defer inner domain installation;
        // `Resolver::set_file_interfaces_from_snapshots_with_locale` re-validates once installed.
        Ok(None) => return true,
        Err(_) => return false,
    };
    for (idx, step) in steps.iter().enumerate() {
        let step_ty = match step {
            SpacePredicateProjectionStep::Axis { order, name } => {
                let Some(inner_axis) = current_domain.axes.iter().find(|axis| axis.order == *order)
                else {
                    return false;
                };
                if inner_axis.name != *name {
                    return false;
                }
                inner_axis.ty
            }
            SpacePredicateProjectionStep::Method { order, name } => {
                let Some(inner_method) = current_domain
                    .methods
                    .iter()
                    .find(|method| method.order == *order)
                else {
                    return false;
                };
                if inner_method.name != *name {
                    return false;
                }
                inner_method.return_ty
            }
        };
        if idx + 1 < steps.len() {
            let (_, payload) = types.peel_access_marker(step_ty);
            let Type::Point(next_ref) = types.get(payload) else {
                return false;
            };
            if radix_types::space_mapping::is_mapping_ref(next_ref, types) {
                return false;
            }
            match types.resolve_space_ref_domain_readonly(next_ref) {
                Ok(Some(next_domain)) => current_domain = next_domain,
                Ok(None) => return true,
                Err(_) => return false,
            }
        }
    }
    true
}

/// Resolve nominal identity before considering compatibility lookup by short name.
///
/// Canonical lookup is authoritative. Only syntax-built snapshots marked `kind_guessed` may try
/// other nominal categories there; the final local-symbol lookup always checks the exact requested
/// kind.
fn import_nominal_type(
    nominal: &InterfaceNominalType,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: Option<&Resolver>,
) -> FileInterfaceResult<TypeId> {
    let Some(resolver) = resolver else {
        return Err(FileInterfaceError::NominalTypeUnsupported { kind: nominal.kind });
    };
    let name = interner.intern(&nominal.name);
    // Canonical keys distinguish same-named declarations from different home modules. Only an
    // explicit syntax-builder kind guess permits sibling categories: semantic snapshots know the
    // declaration kind and must not silently bind a different category.
    if let Some(identity) = nominal.identity.as_ref() {
        if nominal.kind_guessed {
            for candidate in [
                nominal.kind,
                InterfaceNominalKind::Enum,
                InterfaceNominalKind::Struct,
                InterfaceNominalKind::Interface,
                InterfaceNominalKind::Space,
            ] {
                if let Some(type_id) =
                    resolver.imported_nominal_type_by_identity(candidate, Some(identity), name)
                {
                    return Ok(type_id);
                }
            }
        } else if let Some(type_id) =
            resolver.imported_nominal_type_by_identity(nominal.kind, Some(identity), name)
        {
            return Ok(type_id);
        }
        // A canonical miss must not become a short-name hit in another module. Legacy name lookup
        // is available only when the snapshot carries no home-module identity at all.
        return Err(FileInterfaceError::NominalIdentityUnknown {
            kind: nominal.kind,
            name: nominal.name.clone(),
        });
    }
    if resolver.imported_nominal_type_is_ambiguous(nominal.kind, name) {
        return Err(FileInterfaceError::NominalTypeAmbiguous {
            kind: nominal.kind,
            name: nominal.name.clone(),
        });
    }
    if let Some(type_id) = resolver.imported_nominal_type(nominal.kind, name) {
        return Ok(type_id);
    }
    // Kind-flexible legacy fallback: identity-less snapshots from the AST
    // export builder carry a guessed kind for names the exporting module does
    // not declare locally. Never pick an ambiguous name-keyed entry (that
    // would silently bind a colliding short name from another namespace).
    if nominal.kind_guessed {
        for candidate in [
            InterfaceNominalKind::Enum,
            InterfaceNominalKind::Struct,
            InterfaceNominalKind::Interface,
            InterfaceNominalKind::Space,
        ] {
            if candidate == nominal.kind
                || resolver.imported_nominal_type_is_ambiguous(candidate, name)
            {
                continue;
            }
            if let Some(type_id) = resolver.imported_nominal_type(candidate, name) {
                return Ok(type_id);
            }
        }
    }
    let Some(def_id) = resolver.lookup_type(name) else {
        return Err(FileInterfaceError::NominalTypeUnsupported { kind: nominal.kind });
    };
    let Some(symbol) = resolver.get_symbol(def_id) else {
        return Err(FileInterfaceError::NominalTypeUnsupported { kind: nominal.kind });
    };
    match (nominal.kind, symbol.kind) {
        (InterfaceNominalKind::Struct, SymbolKind::Struct) => Ok(symbol
            .ty
            .unwrap_or_else(|| types.intern(Type::Struct(def_id)))),
        (InterfaceNominalKind::Enum, SymbolKind::Enum) => Ok(symbol
            .ty
            .unwrap_or_else(|| types.intern(Type::Enum(def_id)))),
        (InterfaceNominalKind::Interface, SymbolKind::Interface) => Ok(symbol
            .ty
            .unwrap_or_else(|| types.intern(Type::Interface(def_id)))),
        (InterfaceNominalKind::Space, SymbolKind::Space) => Ok(symbol
            .ty
            .unwrap_or_else(|| types.intern(Type::Space(def_id)))),
        _ => Err(FileInterfaceError::NominalTypeUnsupported { kind: nominal.kind }),
    }
}

#[path = "file_interface_callable.rs"]
mod callable;
use callable::{import_interface_callable_inner, snapshot_interface_callable_inner};
pub use callable::{
    import_interface_callable_with_identity, import_interface_callable_with_resolver,
    snapshot_interface_callable_with_identity, snapshot_interface_callable_with_resolver,
    snapshot_interface_generic_params_with_identity,
    snapshot_interface_type_param_constraint_with_identity,
};

/// Copy an index tree, admitting only runtime origins expressed in formal-parameter coordinates.
///
/// Evaluate arithmetic to reject known invalid dimensions before exposing an export. Symbolic terms
/// remain structural. Local binding/expression/call-argument origins cannot be remapped from
/// another file and are refused with the same error as unresolved index inference.
fn snapshot_interface_index(
    index_id: IndexId,
    types: &TypeTable,
    interner: &Interner,
) -> FileInterfaceResult<InterfaceIndexSnapshot> {
    match types.get_index(index_id) {
        IndexExpr::Literal(value) => Ok(InterfaceIndexSnapshot::Literal(*value)),
        IndexExpr::Param(name) => Ok(InterfaceIndexSnapshot::Param(
            interner.resolve(*name).to_owned(),
        )),
        IndexExpr::LengthRange {
            min,
            max,
            inclusive,
        } => Ok(InterfaceIndexSnapshot::LengthRange {
            min: *min,
            max: *max,
            inclusive: *inclusive,
        }),
        IndexExpr::Affine { base, offset } => {
            radix_types::evaluate_index_dimension(index_id, types)
                .map_err(FileInterfaceError::InvalidIndexArithmetic)?;
            Ok(InterfaceIndexSnapshot::Affine {
                base: Box::new(snapshot_interface_index(*base, types, interner)?),
                offset: *offset,
            })
        }
        IndexExpr::Divide { numerator, divisor } => {
            radix_types::evaluate_index_dimension(index_id, types)
                .map_err(FileInterfaceError::InvalidIndexArithmetic)?;
            Ok(InterfaceIndexSnapshot::Divide {
                numerator: Box::new(snapshot_interface_index(*numerator, types, interner)?),
                divisor: *divisor,
            })
        }
        IndexExpr::Scale { base, factor } => {
            radix_types::evaluate_index_dimension(index_id, types)
                .map_err(FileInterfaceError::InvalidIndexArithmetic)?;
            Ok(InterfaceIndexSnapshot::Scale {
                base: Box::new(snapshot_interface_index(*base, types, interner)?),
                factor: *factor,
            })
        }
        IndexExpr::Add { lhs, rhs } => {
            radix_types::evaluate_index_dimension(index_id, types)
                .map_err(FileInterfaceError::InvalidIndexArithmetic)?;
            Ok(InterfaceIndexSnapshot::Add {
                lhs: Box::new(snapshot_interface_index(*lhs, types, interner)?),
                rhs: Box::new(snapshot_interface_index(*rhs, types, interner)?),
            })
        }
        IndexExpr::Subtract { lhs, rhs } => {
            radix_types::evaluate_index_dimension(index_id, types)
                .map_err(FileInterfaceError::InvalidIndexArithmetic)?;
            Ok(InterfaceIndexSnapshot::Subtract {
                lhs: Box::new(snapshot_interface_index(*lhs, types, interner)?),
                rhs: Box::new(snapshot_interface_index(*rhs, types, interner)?),
            })
        }
        IndexExpr::Tuple(dims) => dims
            .iter()
            .map(|dim| snapshot_interface_index(*dim, types, interner))
            .collect::<FileInterfaceResult<Vec<_>>>()
            .map(InterfaceIndexSnapshot::Tuple),
        IndexExpr::Infer(_) => Err(FileInterfaceError::IndexInferenceUnsupported),
        IndexExpr::Runtime(source) => match source {
            radix_types::RuntimeExtentId::ScalarParameter { parameter } => {
                Ok(InterfaceIndexSnapshot::RuntimeScalarParameter {
                    parameter: *parameter,
                })
            }
            radix_types::RuntimeExtentId::FunctionParameterAxis { parameter, axis } => {
                Ok(InterfaceIndexSnapshot::RuntimeTensorParameterAxis {
                    parameter: *parameter,
                    axis: *axis,
                })
            }
            radix_types::RuntimeExtentId::FunctionParameterFieldAxis {
                parameter,
                fields,
                axis,
            } => Ok(InterfaceIndexSnapshot::RuntimeTensorParameterFieldAxis {
                parameter: *parameter,
                fields: fields
                    .iter()
                    .map(|field| interner.resolve(*field).to_owned())
                    .collect(),
                axis: *axis,
            }),
            radix_types::RuntimeExtentId::FunctionParameterElementAxis { parameter, axis } => {
                Ok(InterfaceIndexSnapshot::RuntimeListElementParameterAxis {
                    parameter: *parameter,
                    axis: *axis,
                })
            }
            radix_types::RuntimeExtentId::ScalarBinding(_)
            | radix_types::RuntimeExtentId::TensorBindingElementAxis { .. }
            | radix_types::RuntimeExtentId::TensorBindingAxis { .. }
            | radix_types::RuntimeExtentId::TensorFieldAxis { .. }
            | radix_types::RuntimeExtentId::ScalarExpression { .. }
            | radix_types::RuntimeExtentId::ExpressionAxis { .. }
            | radix_types::RuntimeExtentId::ExpressionFieldAxis { .. }
            | radix_types::RuntimeExtentId::CallArgumentAxis { .. }
            | radix_types::RuntimeExtentId::CallArgumentElementAxis { .. }
            | radix_types::RuntimeExtentId::CallArgumentFieldAxis { .. } => {
                Err(FileInterfaceError::IndexInferenceUnsupported)
            }
        },
        IndexExpr::Unspecified => Ok(InterfaceIndexSnapshot::Unspecified),
    }
}

/// Rebuild an index in the consumer arena, rechecking arithmetic through the shared constructors.
///
/// Formal parameter/axis positions are copied as coordinates, not resolved to local definitions
/// here. Owned field-path names are re-interned; the consumer's later callable analysis interprets
/// them.
pub(crate) fn import_interface_index(
    snapshot: &InterfaceIndexSnapshot,
    types: &mut TypeTable,
    interner: &mut Interner,
) -> FileInterfaceResult<IndexId> {
    match snapshot {
        InterfaceIndexSnapshot::Literal(value) => {
            Ok(types.intern_index(IndexExpr::Literal(*value)))
        }
        InterfaceIndexSnapshot::Param(name) => {
            Ok(types.intern_index(IndexExpr::Param(interner.intern(name))))
        }
        InterfaceIndexSnapshot::LengthRange {
            min,
            max,
            inclusive,
        } => Ok(types.intern_index(IndexExpr::LengthRange {
            min: *min,
            max: *max,
            inclusive: *inclusive,
        })),
        InterfaceIndexSnapshot::Affine { base, offset } => {
            let base = import_interface_index(base, types, interner)?;
            radix_types::add_index_constant(types, base, *offset)
                .map_err(FileInterfaceError::InvalidIndexArithmetic)
        }
        InterfaceIndexSnapshot::Divide { numerator, divisor } => {
            let numerator = import_interface_index(numerator, types, interner)?;
            radix_types::divide_index_exact(types, numerator, *divisor)
                .map_err(FileInterfaceError::InvalidIndexArithmetic)
        }
        InterfaceIndexSnapshot::Scale { base, factor } => {
            let base = import_interface_index(base, types, interner)?;
            radix_types::scale_index(types, base, *factor)
                .map_err(FileInterfaceError::InvalidIndexArithmetic)
        }
        InterfaceIndexSnapshot::Add { lhs, rhs } => {
            let lhs = import_interface_index(lhs, types, interner)?;
            let rhs = import_interface_index(rhs, types, interner)?;
            radix_types::add_index_terms(types, lhs, rhs)
                .map_err(FileInterfaceError::InvalidIndexArithmetic)
        }
        InterfaceIndexSnapshot::Subtract { lhs, rhs } => {
            let lhs = import_interface_index(lhs, types, interner)?;
            let rhs = import_interface_index(rhs, types, interner)?;
            radix_types::subtract_index_terms(types, lhs, rhs)
                .map_err(FileInterfaceError::InvalidIndexArithmetic)
        }
        InterfaceIndexSnapshot::RuntimeTensorParameterAxis { parameter, axis } => Ok(types
            .intern_index(IndexExpr::Runtime(
                radix_types::RuntimeExtentId::FunctionParameterAxis {
                    parameter: *parameter,
                    axis: *axis,
                },
            ))),
        InterfaceIndexSnapshot::RuntimeListElementParameterAxis { parameter, axis } => Ok(types
            .intern_index(IndexExpr::Runtime(
                radix_types::RuntimeExtentId::FunctionParameterElementAxis {
                    parameter: *parameter,
                    axis: *axis,
                },
            ))),
        InterfaceIndexSnapshot::RuntimeTensorParameterFieldAxis {
            parameter,
            fields,
            axis,
        } => Ok(types.intern_index(IndexExpr::Runtime(
            radix_types::RuntimeExtentId::FunctionParameterFieldAxis {
                parameter: *parameter,
                fields: fields.iter().map(|field| interner.intern(field)).collect(),
                axis: *axis,
            },
        ))),
        InterfaceIndexSnapshot::RuntimeScalarParameter { parameter } => Ok(types.intern_index(
            IndexExpr::Runtime(radix_types::RuntimeExtentId::ScalarParameter {
                parameter: *parameter,
            }),
        )),
        InterfaceIndexSnapshot::Tuple(dims) => dims
            .iter()
            .map(|dim| import_interface_index(dim, types, interner))
            .collect::<FileInterfaceResult<Vec<_>>>()
            .map(IndexExpr::Tuple)
            .map(|tuple| types.intern_index(tuple)),
        InterfaceIndexSnapshot::Unspecified => Ok(types.unspecified_shape()),
    }
}

fn snapshot_space_member_origin(
    member: DefId,
    existing: &Option<radix_types::space::SpaceMemberOrigin>,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> Option<radix_types::space::SpaceMemberOrigin> {
    if existing.is_some() {
        return existing.clone();
    }
    let owner = resolver.space_member_owner(member)?;
    // An imported member without recorded provenance must not acquire the
    // re-exporting module's identity: that could equate unrelated sources.
    if resolver
        .imported_space_surfaces()
        .iter()
        .any(|surface| surface.space_def_id == owner)
    {
        return None;
    }
    let identity = resolver
        .nominal_module_identity(owner)
        .or_else(|| module_identity.cloned())?;
    Some(radix_types::space::SpaceMemberOrigin {
        provider: identity.provider,
        package: identity.package,
        module_path: identity.module_path,
        space: interner
            .resolve(resolver.get_symbol(owner)?.name)
            .to_owned(),
        member: interner
            .resolve(resolver.get_symbol(member)?.name)
            .to_owned(),
    })
}

/// Snapshot a checked [`SpaceDomainSpec`] into a portable [`InterfaceSpaceDomain`].
///
/// Replaces producer `DefId`, `TypeId`, `IndexId`, and interned symbol handles with owned
/// portable snapshots.
///
/// # Errors
/// Returns [`FileInterfaceError`] if an axis type, return type, index extent, or enum variant
/// reference cannot be represented in the file interface.
pub fn snapshot_space_domain_with_identity(
    spec: &SpaceDomainSpec,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceSpaceDomain> {
    let mut axis_order_by_def: BTreeMap<u32, u32> = BTreeMap::new();
    for axis in &spec.axes {
        axis_order_by_def.insert(axis.def_id.0, axis.order);
    }
    let type_param_names = spec
        .type_param_names
        .iter()
        .map(|name| interner.resolve(*name).to_owned())
        .collect();
    let axes = spec
        .axes
        .iter()
        .map(|axis| {
            Ok(InterfaceSpaceDomainAxis {
                name: interner.resolve(axis.name).to_owned(),
                origin: snapshot_space_member_origin(
                    axis.def_id,
                    &axis.origin,
                    interner,
                    resolver,
                    module_identity,
                ),
                ty: snapshot_interface_type_inner(
                    axis.ty,
                    types,
                    interner,
                    Some(resolver),
                    module_identity,
                )?,
                domain: snapshot_space_axis_domain(
                    &axis.domain,
                    types,
                    interner,
                    resolver,
                    module_identity,
                )?,
                extent: snapshot_interface_index(axis.extent, types, interner)?,
                requires_runtime_uniqueness_check: axis.requires_runtime_uniqueness_check,
            })
        })
        .collect::<FileInterfaceResult<Vec<_>>>()?;
    let methods = spec
        .methods
        .iter()
        .map(|method| {
            let axis_deps = method
                .axis_deps
                .iter()
                .filter_map(|dep| axis_order_by_def.get(&dep.0).copied())
                .collect();
            Ok(InterfaceSpaceDomainMethod {
                name: interner.resolve(method.name).to_owned(),
                origin: snapshot_space_member_origin(
                    method.def_id,
                    &method.origin,
                    interner,
                    resolver,
                    module_identity,
                ),
                return_ty: snapshot_interface_type_inner(
                    method.return_ty,
                    types,
                    interner,
                    Some(resolver),
                    module_identity,
                )?,
                axis_deps,
                size_bindings: method
                    .size_bindings
                    .iter()
                    .map(|(name, index)| {
                        Ok((
                            interner.resolve(*name).to_owned(),
                            snapshot_interface_index(*index, types, interner)?,
                        ))
                    })
                    .collect::<FileInterfaceResult<Vec<_>>>()?,
            })
        })
        .collect::<FileInterfaceResult<Vec<_>>>()?;
    let predicate =
        snapshot_space_predicate_expr(&spec.predicate, types, interner, resolver, module_identity)?;
    Ok(InterfaceSpaceDomain {
        type_param_names,
        axes,
        methods,
        predicate,
    })
}

fn snapshot_space_axis_value(
    value: &SpaceAxisValue,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceSpaceAxisValue> {
    match value {
        SpaceAxisValue::Int(v) => Ok(InterfaceSpaceAxisValue::Int(*v)),
        SpaceAxisValue::SizeExpr(index_id) => snapshot_interface_index(*index_id, types, interner)
            .map(InterfaceSpaceAxisValue::SizeExpr),
        SpaceAxisValue::FloatBits(bits) => Ok(InterfaceSpaceAxisValue::FloatBits(*bits)),
        SpaceAxisValue::Bool(b) => Ok(InterfaceSpaceAxisValue::Bool(*b)),
        SpaceAxisValue::Text(sym) => Ok(InterfaceSpaceAxisValue::Text(
            interner.resolve(*sym).to_owned(),
        )),
        SpaceAxisValue::EnumVariant(variant_def) => {
            let Some(enum_def) = resolver.variant_parent(*variant_def) else {
                return Err(FileInterfaceError::NominalTypeUnsupported {
                    kind: InterfaceNominalKind::Enum,
                });
            };
            let Some(variant_sym) = resolver.get_symbol(*variant_def) else {
                return Err(FileInterfaceError::NominalTypeUnsupported {
                    kind: InterfaceNominalKind::Enum,
                });
            };
            let enum_type = snapshot_nominal_descriptor(
                enum_def,
                InterfaceNominalKind::Enum,
                interner,
                Some(resolver),
                module_identity,
            )?;
            Ok(InterfaceSpaceAxisValue::EnumVariant(
                InterfaceSpaceEnumVariant {
                    enum_type,
                    variant_name: interner.resolve(variant_sym.name).to_owned(),
                },
            ))
        }
        SpaceAxisValue::Nil => Ok(InterfaceSpaceAxisValue::Nil),
        SpaceAxisValue::Point(point) => {
            let space = snapshot_space_ref(
                &point.space,
                types,
                interner,
                Some(resolver),
                module_identity,
            )?;
            let coordinates = point
                .coordinates
                .iter()
                .map(|coord| {
                    snapshot_space_axis_value(coord, types, interner, resolver, module_identity)
                })
                .collect::<FileInterfaceResult<Vec<_>>>()?;
            Ok(InterfaceSpaceAxisValue::Point { space, coordinates })
        }
    }
}

fn snapshot_space_axis_domain(
    domain: &SpaceAxisDomain,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceSpaceAxisDomain> {
    match domain {
        SpaceAxisDomain::Values(values) => values
            .iter()
            .map(|value| {
                snapshot_space_axis_value(value, types, interner, resolver, module_identity)
            })
            .collect::<FileInterfaceResult<Vec<_>>>()
            .map(InterfaceSpaceAxisDomain::Values),
        SpaceAxisDomain::IntRange {
            start,
            end,
            inclusive,
            step,
        } => Ok(InterfaceSpaceAxisDomain::IntRange {
            start: snapshot_space_axis_value(start, types, interner, resolver, module_identity)?,
            end: snapshot_space_axis_value(end, types, interner, resolver, module_identity)?,
            inclusive: *inclusive,
            step: *step,
        }),
        SpaceAxisDomain::Space(source) => {
            snapshot_space_ref(source, types, interner, Some(resolver), module_identity)
                .map(InterfaceSpaceAxisDomain::Space)
        }
    }
}

fn snapshot_space_predicate_expr(
    expr: &SpacePredicateExpr,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceSpacePredicateExpr> {
    match expr {
        SpacePredicateExpr::Value(value) => {
            snapshot_space_axis_value(value, types, interner, resolver, module_identity)
                .map(InterfaceSpacePredicateExpr::Value)
        }
        SpacePredicateExpr::Axis(order) => Ok(InterfaceSpacePredicateExpr::Axis(*order)),
        SpacePredicateExpr::Projection { axis, steps, ty } => {
            if steps.is_empty() {
                return Err(FileInterfaceError::SpaceRefinementInvalid);
            }
            let steps = steps
                .iter()
                .map(|step| match step {
                    SpacePredicateProjectionStep::Axis { order, name } => {
                        InterfaceSpacePredicateProjectionStep::Axis {
                            order: *order,
                            name: interner.resolve(*name).to_owned(),
                        }
                    }
                    SpacePredicateProjectionStep::Method { order, name } => {
                        InterfaceSpacePredicateProjectionStep::Method {
                            order: *order,
                            name: interner.resolve(*name).to_owned(),
                        }
                    }
                })
                .collect();
            let ty = snapshot_interface_type_inner(
                *ty,
                types,
                interner,
                Some(resolver),
                module_identity,
            )?;
            Ok(InterfaceSpacePredicateExpr::Projection {
                axis: *axis,
                steps,
                ty,
            })
        }
        SpacePredicateExpr::Unary { op, operand } => Ok(InterfaceSpacePredicateExpr::Unary {
            op: *op,
            operand: Box::new(snapshot_space_predicate_expr(
                operand,
                types,
                interner,
                resolver,
                module_identity,
            )?),
        }),
        SpacePredicateExpr::Binary { op, lhs, rhs } => Ok(InterfaceSpacePredicateExpr::Binary {
            op: *op,
            lhs: Box::new(snapshot_space_predicate_expr(
                lhs,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            rhs: Box::new(snapshot_space_predicate_expr(
                rhs,
                types,
                interner,
                resolver,
                module_identity,
            )?),
        }),
        SpacePredicateExpr::InRange {
            value,
            start,
            end,
            inclusive,
            step,
            negated,
        } => Ok(InterfaceSpacePredicateExpr::InRange {
            value: Box::new(snapshot_space_predicate_expr(
                value,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            start: Box::new(snapshot_space_predicate_expr(
                start,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            end: Box::new(snapshot_space_predicate_expr(
                end,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            inclusive: *inclusive,
            step: *step,
            negated: *negated,
        }),
        SpacePredicateExpr::InList {
            value,
            elements,
            negated,
        } => Ok(InterfaceSpacePredicateExpr::InList {
            value: Box::new(snapshot_space_predicate_expr(
                value,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            elements: elements
                .iter()
                .map(|elem| {
                    snapshot_space_predicate_expr(elem, types, interner, resolver, module_identity)
                })
                .collect::<FileInterfaceResult<Vec<_>>>()?,
            negated: *negated,
        }),
    }
}

pub struct ImportedSpaceDomainAxis {
    pub name: radix_lexer::Symbol,
    pub origin: Option<radix_types::space::SpaceMemberOrigin>,
    pub order: u32,
    pub ty: TypeId,
    pub domain: SpaceAxisDomain,
    pub extent: IndexId,
    pub requires_runtime_uniqueness_check: bool,
}

pub struct ImportedSpaceDomainMethod {
    pub name: radix_lexer::Symbol,
    pub origin: Option<radix_types::space::SpaceMemberOrigin>,
    pub order: u32,
    pub return_ty: TypeId,
    pub axis_deps: Vec<u32>,
    pub size_bindings: Vec<(radix_lexer::Symbol, IndexId)>,
}

pub struct ImportedSpaceDomainParts {
    pub type_param_names: Vec<radix_lexer::Symbol>,
    pub axes: Vec<ImportedSpaceDomainAxis>,
    pub methods: Vec<ImportedSpaceDomainMethod>,
    pub predicate: SpacePredicateExpr,
}

#[doc(hidden)]
pub fn import_space_domain_parts(
    snapshot: &InterfaceSpaceDomain,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
) -> FileInterfaceResult<ImportedSpaceDomainParts> {
    import_space_domain_parts_with_identity(snapshot, types, interner, resolver, None)
}

pub fn import_space_domain_parts_with_identity(
    snapshot: &InterfaceSpaceDomain,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
    interface_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<ImportedSpaceDomainParts> {
    let type_param_names = snapshot
        .type_param_names
        .iter()
        .map(|name| interner.intern(name))
        .collect();
    let mut axes = Vec::with_capacity(snapshot.axes.len());
    for (idx, axis) in snapshot.axes.iter().enumerate() {
        let order = u32::try_from(idx).unwrap_or(u32::MAX);
        axes.push(ImportedSpaceDomainAxis {
            name: interner.intern(&axis.name),
            origin: axis.origin.clone(),
            order,
            ty: import_interface_type_with_identity(
                &axis.ty,
                types,
                interner,
                resolver,
                interface_identity,
            )?,
            domain: import_space_axis_domain(
                &axis.domain,
                types,
                interner,
                resolver,
                interface_identity,
            )?,
            extent: import_interface_index(&axis.extent, types, interner)?,
            requires_runtime_uniqueness_check: axis.requires_runtime_uniqueness_check,
        });
    }
    let mut methods = Vec::with_capacity(snapshot.methods.len());
    for (idx, method) in snapshot.methods.iter().enumerate() {
        let order = u32::try_from(idx).unwrap_or(u32::MAX);
        methods.push(ImportedSpaceDomainMethod {
            name: interner.intern(&method.name),
            origin: method.origin.clone(),
            order,
            return_ty: import_interface_type_with_identity(
                &method.return_ty,
                types,
                interner,
                resolver,
                interface_identity,
            )?,
            axis_deps: method.axis_deps.clone(),
            size_bindings: method
                .size_bindings
                .iter()
                .map(|(name, index)| {
                    Ok((
                        interner.intern(name),
                        import_interface_index(index, types, interner)?,
                    ))
                })
                .collect::<FileInterfaceResult<Vec<_>>>()?,
        });
    }
    for axis in &axes {
        if let SpaceAxisDomain::Space(source) = &axis.domain {
            let mut active = handroll::FxHashSet::default();
            if !validate_space_ref_inner(source, types, true, true, &mut active, 0) {
                return Err(FileInterfaceError::SpaceRefinementInvalid);
            }
        }
    }
    let predicate = import_space_predicate_expr(
        &snapshot.predicate,
        types,
        interner,
        resolver,
        interface_identity,
    )?;
    if !validate_space_predicate_against_axes(&predicate, axes.len(), types, &|index| {
        axes.get(index).map(|axis| &axis.domain)
    }) {
        return Err(FileInterfaceError::SpaceRefinementInvalid);
    }
    Ok(ImportedSpaceDomainParts {
        type_param_names,
        axes,
        methods,
        predicate,
    })
}

fn import_space_axis_value(
    value: &InterfaceSpaceAxisValue,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
    interface_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<SpaceAxisValue> {
    match value {
        InterfaceSpaceAxisValue::Int(v) => Ok(SpaceAxisValue::Int(*v)),
        InterfaceSpaceAxisValue::SizeExpr(index) => {
            import_interface_index(index, types, interner).map(SpaceAxisValue::SizeExpr)
        }
        InterfaceSpaceAxisValue::FloatBits(bits) => Ok(SpaceAxisValue::FloatBits(*bits)),
        InterfaceSpaceAxisValue::Bool(b) => Ok(SpaceAxisValue::Bool(*b)),
        InterfaceSpaceAxisValue::Text(text) => Ok(SpaceAxisValue::Text(interner.intern(text))),
        InterfaceSpaceAxisValue::EnumVariant(variant) => {
            let enum_ty = import_nominal_type(&variant.enum_type, types, interner, Some(resolver))?;
            let Type::Enum(enum_def) = *types.get(enum_ty) else {
                return Err(FileInterfaceError::NominalTypeUnsupported {
                    kind: InterfaceNominalKind::Enum,
                });
            };
            let variant_sym = interner.intern(&variant.variant_name);
            let Some(variant_def) = resolver.variant_child(enum_def, variant_sym) else {
                return Err(FileInterfaceError::NominalTypeUnsupported {
                    kind: InterfaceNominalKind::Enum,
                });
            };
            Ok(SpaceAxisValue::EnumVariant(variant_def))
        }
        InterfaceSpaceAxisValue::Nil => Ok(SpaceAxisValue::Nil),
        InterfaceSpaceAxisValue::Point { space, coordinates } => {
            let space = import_space_ref_with_identity(
                space,
                types,
                interner,
                Some(resolver),
                interface_identity,
            )?;
            let coordinates = coordinates
                .iter()
                .map(|coord| {
                    import_space_axis_value(coord, types, interner, resolver, interface_identity)
                })
                .collect::<FileInterfaceResult<Vec<_>>>()?;
            Ok(SpaceAxisValue::Point(radix_types::SpacePointValue {
                space,
                coordinates,
            }))
        }
    }
}

fn import_space_axis_domain(
    domain: &InterfaceSpaceAxisDomain,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
    interface_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<SpaceAxisDomain> {
    match domain {
        InterfaceSpaceAxisDomain::Values(values) => values
            .iter()
            .map(|value| {
                import_space_axis_value(value, types, interner, resolver, interface_identity)
            })
            .collect::<FileInterfaceResult<Vec<_>>>()
            .map(SpaceAxisDomain::Values),
        InterfaceSpaceAxisDomain::IntRange {
            start,
            end,
            inclusive,
            step,
        } => Ok(SpaceAxisDomain::IntRange {
            start: import_space_axis_value(start, types, interner, resolver, interface_identity)?,
            end: import_space_axis_value(end, types, interner, resolver, interface_identity)?,
            inclusive: *inclusive,
            step: *step,
        }),
        InterfaceSpaceAxisDomain::Space(source) => import_space_ref_with_identity(
            source,
            types,
            interner,
            Some(resolver),
            interface_identity,
        )
        .map(SpaceAxisDomain::Space),
    }
}

fn import_space_predicate_expr(
    expr: &InterfaceSpacePredicateExpr,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
    interface_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<SpacePredicateExpr> {
    match expr {
        InterfaceSpacePredicateExpr::Value(value) => {
            import_space_axis_value(value, types, interner, resolver, interface_identity)
                .map(SpacePredicateExpr::Value)
        }
        InterfaceSpacePredicateExpr::Axis(order) => Ok(SpacePredicateExpr::Axis(*order)),
        InterfaceSpacePredicateExpr::Projection { axis, steps, ty } => {
            if steps.is_empty() {
                return Err(FileInterfaceError::SpaceRefinementInvalid);
            }
            let steps = steps
                .iter()
                .map(|step| match step {
                    InterfaceSpacePredicateProjectionStep::Axis { order, name } => {
                        SpacePredicateProjectionStep::Axis {
                            order: *order,
                            name: interner.intern(name),
                        }
                    }
                    InterfaceSpacePredicateProjectionStep::Method { order, name } => {
                        SpacePredicateProjectionStep::Method {
                            order: *order,
                            name: interner.intern(name),
                        }
                    }
                })
                .collect();
            let ty = import_interface_type_with_identity(
                ty,
                types,
                interner,
                resolver,
                interface_identity,
            )?;
            Ok(SpacePredicateExpr::Projection {
                axis: *axis,
                steps,
                ty,
            })
        }
        InterfaceSpacePredicateExpr::Unary { op, operand } => Ok(SpacePredicateExpr::Unary {
            op: *op,
            operand: Box::new(import_space_predicate_expr(
                operand,
                types,
                interner,
                resolver,
                interface_identity,
            )?),
        }),
        InterfaceSpacePredicateExpr::Binary { op, lhs, rhs } => Ok(SpacePredicateExpr::Binary {
            op: *op,
            lhs: Box::new(import_space_predicate_expr(
                lhs,
                types,
                interner,
                resolver,
                interface_identity,
            )?),
            rhs: Box::new(import_space_predicate_expr(
                rhs,
                types,
                interner,
                resolver,
                interface_identity,
            )?),
        }),
        InterfaceSpacePredicateExpr::InRange {
            value,
            start,
            end,
            inclusive,
            step,
            negated,
        } => Ok(SpacePredicateExpr::InRange {
            value: Box::new(import_space_predicate_expr(
                value,
                types,
                interner,
                resolver,
                interface_identity,
            )?),
            start: Box::new(import_space_predicate_expr(
                start,
                types,
                interner,
                resolver,
                interface_identity,
            )?),
            end: Box::new(import_space_predicate_expr(
                end,
                types,
                interner,
                resolver,
                interface_identity,
            )?),
            inclusive: *inclusive,
            step: *step,
            negated: *negated,
        }),
        InterfaceSpacePredicateExpr::InList {
            value,
            elements,
            negated,
        } => Ok(SpacePredicateExpr::InList {
            value: Box::new(import_space_predicate_expr(
                value,
                types,
                interner,
                resolver,
                interface_identity,
            )?),
            elements: elements
                .iter()
                .map(|elem| {
                    import_space_predicate_expr(elem, types, interner, resolver, interface_identity)
                })
                .collect::<FileInterfaceResult<Vec<_>>>()?,
            negated: *negated,
        }),
    }
}
