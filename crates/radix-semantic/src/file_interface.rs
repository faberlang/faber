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
use radix_types::{BuiltinTensorEdgePolicy, FloatPolicy, PolicyDomain};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Owned import surface for one file, independent of its semantic arenas.
///
/// Builders may extract this from syntax or analyzed HIR; presence alone is not proof that analysis
/// succeeded. Empty maps describe a file with no corresponding exports, gates, or served routes.
/// Public fields permit assembly by callers; they must keep map keys and contained names
/// consistent.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FileInterface {
    /// Stable provider/package/module identity for locale projection.
    ///
    /// Import binding aliases are deliberately not part of this identity. A
    /// missing identity keeps canonical-name locale behavior and provides no module key for nominal
    /// registration. Nested nominal snapshots carry their own independent identity fields.
    pub identity: Option<InterfaceLibraryIdentity>,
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
}

/// The `@ nondum [target] ["reason"]` gate of one exported function.
///
/// `target: None` means the function is unavailable on every target.
#[derive(Debug, Clone, PartialEq, Eq)]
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
#[derive(Debug, Clone, Default, PartialEq, Eq)]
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

    /// Convert to the FHIR wire representation.
    #[cfg(feature = "hir-fhir")]
    #[must_use]
    pub fn to_wire(&self) -> radix_hir_fhir::DeprecationWire {
        radix_hir_fhir::DeprecationWire {
            since: self.since.clone(),
            note: self.note.clone(),
            replace: self.replace.clone(),
            retired: self.retired.clone(),
        }
    }

    /// Reconstruct from the FHIR wire representation.
    #[cfg(feature = "hir-fhir")]
    #[must_use]
    pub fn from_wire(wire: &radix_hir_fhir::DeprecationWire) -> Self {
        Self {
            since: wire.since.clone(),
            note: wire.note.clone(),
            replace: wire.replace.clone(),
            retired: wire.retired.clone(),
        }
    }
}

/// Delivery shape recorded for an `@ ad` route handler; this enum does not execute it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd)]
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
#[derive(Debug, Clone, PartialEq)]
pub struct RouteExport {
    /// Exact route spelling, also used as the key in `FileInterface::routes`.
    pub route: String,
    /// Handler function name in its defining module (no export required).
    pub handler: String,
    /// Caller-sent type; `None` means no opener parameter (the `nihil` opener).
    pub opener: Option<InterfaceTypeSnapshot>,
    /// Declared reply type; `None` means `vacuum` or no return annotation, delivering only `done`.
    pub reply: Option<InterfaceTypeSnapshot>,
    /// Synchronous/asynchronous and single-item/generator posture of the handler.
    pub kind: RouteHandlerKind,
    /// Whether the handler declares a `⇥ E` failure channel.
    pub failable: bool,
    /// Source byte span of the `@ ad` annotation in the defining file, not a consumer-local span.
    pub span: radix_lexer::Span,
}

/// Portable identity for one library module's public interface.
///
/// This identity is independent of the consumer's local import binding and
/// therefore remains stable when a module is imported under another alias.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
pub struct InterfaceLibraryIdentity {
    /// Stable provider identifier, independent of a consumer's import alias.
    pub provider: String,
    /// Package component, or `None` when the provider has no package layer.
    pub package: Option<String>,
    /// Ordered module path components; empty identifies the provider/package root.
    pub module_path: Vec<String>,
}

impl InterfaceLibraryIdentity {
    /// Join provider, optional package, and module path with `::` for display.
    ///
    /// Components are neither escaped nor validated. An absent package contributes no component;
    /// this is a readable key, not a collision-resistant serialization of arbitrary strings.
    #[must_use]
    pub fn display_key(&self) -> String {
        let mut parts = vec![self.provider.clone()];
        if let Some(package) = &self.package {
            parts.push(package.clone());
        }
        parts.extend(self.module_path.iter().cloned());
        parts.join("::")
    }
}

/// Public member category used by locale projection rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Ord, PartialOrd, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterfaceMemberKind {
    /// A top-level callable export.
    Function,
    /// A nominal declaration or type alias.
    Type,
    /// An exported constant.
    Const,
    /// A callable member of a type.
    Method,
    /// A named data member of a type.
    Field,
    /// A named enum or union alternative.
    Variant,
}

/// One top-level public export from a file interface.
#[derive(Debug, Clone, PartialEq)]
pub struct FileExport {
    /// Export spelling used as the key by `FileInterface::insert`.
    pub name: String,
    /// Portable declaration payload; no producer-local definition ID is retained.
    pub kind: FileExportKind,
}

/// Public declaration kinds that can appear in a file interface.
#[derive(Debug, Clone, PartialEq)]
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
}

/// Folded compile-time value of an exported constant: the scalar or text the
/// exporter's initializer evaluates to (the `statica` fold domain), or an
/// ordered list literal whose elements all fold to scalars or text.
#[derive(Debug, Clone, PartialEq)]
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
#[derive(Debug, Clone, PartialEq)]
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
#[derive(Debug, Clone, PartialEq)]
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
#[derive(Debug, Clone, PartialEq)]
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
#[derive(Debug, Clone, PartialEq, Eq)]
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
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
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
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterfaceAnnotationContractField {
    /// Annotation payload field name.
    pub name: String,
    /// Scalar type spelling (`textus`, `numerus`, `fractus`, `bivalens`).
    pub ty: String,
    /// Whether an annotation application may omit this field.
    pub optional: bool,
}

/// Construction and access contract for one struct, shared, or variant-payload field.
#[derive(Debug, Clone, PartialEq)]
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
#[derive(Debug, Clone, PartialEq)]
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
#[derive(Debug, Clone, PartialEq)]
pub struct InterfaceEnumVariant {
    /// Variant spelling within its owning enum or union.
    pub name: String,
    /// Payload fields in declaration order; empty for unit variants.
    pub fields: Vec<InterfaceStructField>,
}

/// Receiver-call contract and availability for one named member.
#[derive(Debug, Clone, PartialEq)]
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
#[derive(Debug, Clone, PartialEq)]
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
}

/// Portable compile-time policy argument in an interface snapshot.
#[derive(Debug, Clone, PartialEq, Eq)]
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
#[derive(Debug, Clone, PartialEq)]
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
#[derive(Debug, Clone, PartialEq, Eq)]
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
#[derive(Debug, Clone, PartialEq)]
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
                    _ => false,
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
}

/// Versioned body-eligibility assertion for an ordinary callable, not a runtime permission.
///
/// The analyzed export builder in `radix-program` uses
/// [`crate::passes::kernel_eligibility::scalar_f32_helpers`] or
/// [`crate::passes::kernel_eligibility::pure_static_helpers`] to establish the body/dependency proof
/// before attaching this record. Public fields do not enforce that provenance. Consumers must also
/// check the enclosing [`InterfaceCallable::eligibility_contract_valid`]; neither the assertion nor
/// that shape check grants a device role, launchability, or permission at a particular call site.
#[derive(Debug, Clone, PartialEq, Eq)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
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
#[derive(Debug, Clone, PartialEq)]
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
#[derive(Debug, Clone, PartialEq, Eq)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InterfaceDeviceRole {
    /// `@ nucleum` compute function; an entry candidate when public and backed by a usable body.
    Kernel,
}

/// Launch visibility carried by an exported device callable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
#[derive(Debug, Clone, PartialEq, Eq)]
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
#[derive(Debug, Clone, PartialEq, Eq)]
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
#[derive(Debug, Clone, PartialEq)]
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
}

/// Snapshot form of a generic parameter's declaration-time default.
///
/// Producers must match the variant to the parameter's `GenericParamKind`; import copies it without
/// checking that correspondence.
#[derive(Debug, Clone, PartialEq)]
pub enum InterfaceGenericParamDefault {
    /// Type-valued default, recursively remapped on import.
    Typus(Box<InterfaceTypeSnapshot>),
    /// Natural-number size default, including zero.
    Magnitudo(u64),
    /// Bare policy-member default.
    Via(String),
}

/// Supported generic restrictions; semantic `Implet` bounds have no portable variant here.
#[derive(Debug, Clone, PartialEq)]
pub enum InterfaceTypeParamConstraint {
    /// No type restriction.
    Any,
    /// Allowed type alternatives in stored order. Empty is preserved as an empty alternative set,
    /// not converted to `Any`; this transport does not check satisfiability.
    OneOf(Vec<InterfaceTypeSnapshot>),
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
#[derive(Debug, Clone, PartialEq)]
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
}

/// Name and home-module identity of a nominal type, never a producer-local `DefId`.
///
/// Identity-bearing imports use the consumer's canonical nominal table and fail on a miss rather
/// than binding to another module's same-named type. Identity-less snapshots retain the legacy
/// name-keyed path with ambiguity checks, followed by exact-kind local type lookup.
#[derive(Debug, Clone, PartialEq, Eq)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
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
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum InterfaceNominalKind {
    /// Struct or class nominal identity.
    Struct,
    /// Enum or union nominal identity.
    Enum,
    /// Contract nominal identity.
    Interface,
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

/// Recursively remove arena references while propagating nominal-resolution context to every child.
///
/// This walk follows aliases rather than exporting alias definition IDs. It assumes finite,
/// coherent type/index graphs and does not memoize nodes; repeated subtypes produce repeated owned
/// snapshots.
fn snapshot_interface_type_inner(
    type_id: TypeId,
    types: &TypeTable,
    interner: &Interner,
    resolver: Option<&Resolver>,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceTypeSnapshot> {
    match types.get(type_id) {
        Type::Primitive(primitive) => Ok(InterfaceTypeSnapshot::Primitive(*primitive)),
        Type::TensorEdgePolicy(policy) => Ok(InterfaceTypeSnapshot::TensorEdgePolicy(*policy)),
        Type::Array(element) => Ok(InterfaceTypeSnapshot::Array(Box::new(
            snapshot_interface_type_inner(*element, types, interner, resolver, module_identity)?,
        ))),
        Type::BoundedArray { element, capacity } => Ok(InterfaceTypeSnapshot::BoundedArray(
            Box::new(snapshot_interface_type_inner(
                *element,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            snapshot_interface_index(*capacity, types, interner)?,
        )),
        Type::RangedArray { element, min, max } => Ok(InterfaceTypeSnapshot::RangedArray {
            element: Box::new(snapshot_interface_type_inner(
                *element,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            min: *min,
            max: *max,
        }),
        Type::BoundedBytes { capacity } => Ok(InterfaceTypeSnapshot::BoundedArray(
            Box::new(InterfaceTypeSnapshot::Bits(radix_types::BitsWidth::B8)),
            snapshot_interface_index(*capacity, types, interner)?,
        )),
        Type::Queue(element) => Ok(InterfaceTypeSnapshot::Queue(Box::new(
            snapshot_interface_type_inner(*element, types, interner, resolver, module_identity)?,
        ))),
        Type::BoundedQueue { element, capacity } => Ok(InterfaceTypeSnapshot::BoundedQueue(
            Box::new(snapshot_interface_type_inner(
                *element,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            snapshot_interface_index(*capacity, types, interner)?,
        )),
        Type::Stack(element) => Ok(InterfaceTypeSnapshot::Stack(Box::new(
            snapshot_interface_type_inner(*element, types, interner, resolver, module_identity)?,
        ))),
        Type::BoundedStack { element, capacity } => Ok(InterfaceTypeSnapshot::BoundedStack(
            Box::new(snapshot_interface_type_inner(
                *element,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            snapshot_interface_index(*capacity, types, interner)?,
        )),
        Type::Ledger(key, value) => Ok(InterfaceTypeSnapshot::Ledger(
            Box::new(snapshot_interface_type_inner(
                *key,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            Box::new(snapshot_interface_type_inner(
                *value,
                types,
                interner,
                resolver,
                module_identity,
            )?),
        )),
        Type::Map(key, value) => Ok(InterfaceTypeSnapshot::Map(
            Box::new(snapshot_interface_type_inner(
                *key,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            Box::new(snapshot_interface_type_inner(
                *value,
                types,
                interner,
                resolver,
                module_identity,
            )?),
        )),
        Type::Record(fields) => fields
            .iter()
            .map(|(name, field_ty)| {
                Ok((
                    interner.resolve(*name).to_owned(),
                    snapshot_interface_type_inner(
                        *field_ty,
                        types,
                        interner,
                        resolver,
                        module_identity,
                    )?,
                ))
            })
            .collect::<FileInterfaceResult<BTreeMap<_, _>>>()
            .map(InterfaceTypeSnapshot::Record),
        Type::Set(element) => Ok(InterfaceTypeSnapshot::Set(Box::new(
            snapshot_interface_type_inner(*element, types, interner, resolver, module_identity)?,
        ))),
        Type::Promise(inner) => Ok(InterfaceTypeSnapshot::Promissum(Box::new(
            snapshot_interface_type_inner(*inner, types, interner, resolver, module_identity)?,
        ))),
        Type::PromiseFailable(success, alternate) => Ok(InterfaceTypeSnapshot::PromissumFailable(
            Box::new(snapshot_interface_type_inner(
                *success,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            Box::new(snapshot_interface_type_inner(
                *alternate,
                types,
                interner,
                resolver,
                module_identity,
            )?),
        )),
        Type::Cursor(inner) => Ok(InterfaceTypeSnapshot::Cursor(Box::new(
            snapshot_interface_type_inner(*inner, types, interner, resolver, module_identity)?,
        ))),
        Type::AsyncCursor(item, alternate) => Ok(InterfaceTypeSnapshot::AsyncCursor(
            Box::new(snapshot_interface_type_inner(
                *item,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            Box::new(snapshot_interface_type_inner(
                *alternate,
                types,
                interner,
                resolver,
                module_identity,
            )?),
        )),
        Type::Tensor(element, shape) => Ok(InterfaceTypeSnapshot::Tensor(
            Box::new(snapshot_interface_type_inner(
                *element,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            snapshot_interface_index(*shape, types, interner)?,
        )),
        Type::Vector(element, width) => Ok(InterfaceTypeSnapshot::Vector(
            Box::new(snapshot_interface_type_inner(
                *element,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            snapshot_interface_index(*width, types, interner)?,
        )),
        Type::Matrix(element, shape) => Ok(InterfaceTypeSnapshot::Matrix(
            Box::new(snapshot_interface_type_inner(
                *element,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            snapshot_interface_index(*shape, types, interner)?,
        )),
        Type::Sparse(element, shape) => Ok(InterfaceTypeSnapshot::Sparsa(
            Box::new(snapshot_interface_type_inner(
                *element,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            snapshot_interface_index(*shape, types, interner)?,
        )),
        Type::Atomic(element) => Ok(InterfaceTypeSnapshot::Atomic(Box::new(
            snapshot_interface_type_inner(*element, types, interner, resolver, module_identity)?,
        ))),
        Type::Complex(element) => Ok(InterfaceTypeSnapshot::Complex(Box::new(
            snapshot_interface_type_inner(*element, types, interner, resolver, module_identity)?,
        ))),
        Type::Range(bound, _) => Ok(InterfaceTypeSnapshot::Intervallum(Box::new(
            snapshot_interface_type_inner(*bound, types, interner, resolver, module_identity)?,
        ))),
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
        Type::Option(inner) => Ok(InterfaceTypeSnapshot::Option(Box::new(
            snapshot_interface_type_inner(*inner, types, interner, resolver, module_identity)?,
        ))),
        Type::Ref(mutability, inner) => Ok(InterfaceTypeSnapshot::Ref(
            *mutability,
            Box::new(snapshot_interface_type_inner(
                *inner,
                types,
                interner,
                resolver,
                module_identity,
            )?),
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
        Type::Alias(_, aliased) => {
            snapshot_interface_type_inner(*aliased, types, interner, resolver, module_identity)
        }
        Type::Func(sig) => Ok(InterfaceTypeSnapshot::Func(
            snapshot_interface_callable_inner(sig, types, interner, resolver, module_identity)?,
        )),
        Type::Param(name) => Ok(InterfaceTypeSnapshot::Param(
            interner.resolve(*name).to_owned(),
        )),
        Type::Applied(base, args) => Ok(InterfaceTypeSnapshot::Applied(
            Box::new(snapshot_interface_type_inner(
                *base,
                types,
                interner,
                resolver,
                module_identity,
            )?),
            args.iter()
                .map(|arg| match arg {
                    radix_types::AppliedArg::Type(id) => snapshot_interface_type_inner(
                        *id,
                        types,
                        interner,
                        resolver,
                        module_identity,
                    )
                    .map(InterfaceAppliedArg::Type),
                    radix_types::AppliedArg::Size(index) => {
                        snapshot_interface_index(*index, types, interner)
                            .map(InterfaceAppliedArg::Size)
                    }
                    radix_types::AppliedArg::Policy(policy) => {
                        Ok(InterfaceAppliedArg::Via(match policy {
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
                        }))
                    }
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
            .map(|member| {
                snapshot_interface_type_inner(*member, types, interner, resolver, module_identity)
            })
            .collect::<FileInterfaceResult<Vec<_>>>()
            .map(InterfaceTypeSnapshot::Union),
        Type::Intersection(members) => members
            .iter()
            .map(|member| {
                snapshot_interface_type_inner(*member, types, interner, resolver, module_identity)
            })
            .collect::<FileInterfaceResult<Vec<_>>>()
            .map(InterfaceTypeSnapshot::Intersection),
        Type::Tuple(elements) => elements
            .iter()
            .map(|element| {
                snapshot_interface_type_inner(*element, types, interner, resolver, module_identity)
            })
            .collect::<FileInterfaceResult<Vec<_>>>()
            .map(InterfaceTypeSnapshot::Tuple),
        Type::Error => Err(FileInterfaceError::ErrorTypeUnsupported),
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
    let ty = import_interface_type_inner(snapshot, types, interner, Some(resolver))?;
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
fn snapshot_nominal_type(
    def_id: DefId,
    kind: InterfaceNominalKind,
    interner: &Interner,
    resolver: Option<&Resolver>,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceTypeSnapshot> {
    let Some(resolver) = resolver else {
        return Err(FileInterfaceError::NominalTypeUnsupported { kind });
    };
    if let Some(builtin) = resolver.builtin_nominal_for_def_id(kind, def_id) {
        return Ok(InterfaceTypeSnapshot::BuiltinNominal(builtin));
    }
    let Some(symbol) = resolver.get_symbol(def_id) else {
        return Err(FileInterfaceError::NominalTypeUnsupported { kind });
    };
    let identity = resolver
        .nominal_module_identity(def_id)
        .or_else(|| module_identity.cloned());
    Ok(InterfaceTypeSnapshot::Nominal(InterfaceNominalType {
        kind,
        name: interner.resolve(symbol.name).to_owned(),
        identity,
        kind_guessed: false,
    }))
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
pub fn import_interface_type(
    snapshot: &InterfaceTypeSnapshot,
    types: &mut TypeTable,
    interner: &mut Interner,
) -> FileInterfaceResult<TypeId> {
    import_interface_type_inner(snapshot, types, interner, None)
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
    import_interface_type_inner(snapshot, types, interner, Some(resolver))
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
    resolver: Option<&Resolver>,
) -> FileInterfaceResult<TypeId> {
    match snapshot {
        InterfaceTypeSnapshot::Primitive(primitive) => Ok(types.primitive(*primitive)),
        InterfaceTypeSnapshot::TensorEdgePolicy(policy) => Ok(types.tensor_edge_policy(*policy)),
        InterfaceTypeSnapshot::Array(element) => {
            let element = import_interface_type_inner(element, types, interner, resolver)?;
            Ok(types.array(element))
        }
        InterfaceTypeSnapshot::BoundedArray(element, capacity) => {
            let element = import_interface_type_inner(element, types, interner, resolver)?;
            let capacity = import_interface_index(capacity, types, interner)?;
            Ok(types.bounded_array(element, capacity))
        }
        InterfaceTypeSnapshot::RangedArray { element, min, max } => {
            let element = import_interface_type_inner(element, types, interner, resolver)?;
            Ok(types.ranged_array(element, *min, *max))
        }
        InterfaceTypeSnapshot::Queue(element) => {
            let element = import_interface_type_inner(element, types, interner, resolver)?;
            Ok(types.queue(element))
        }
        InterfaceTypeSnapshot::BoundedQueue(element, capacity) => {
            let element = import_interface_type_inner(element, types, interner, resolver)?;
            let capacity = import_interface_index(capacity, types, interner)?;
            Ok(types.bounded_queue(element, capacity))
        }
        InterfaceTypeSnapshot::Stack(element) => {
            let element = import_interface_type_inner(element, types, interner, resolver)?;
            Ok(types.stack(element))
        }
        InterfaceTypeSnapshot::BoundedStack(element, capacity) => {
            let element = import_interface_type_inner(element, types, interner, resolver)?;
            let capacity = import_interface_index(capacity, types, interner)?;
            Ok(types.bounded_stack(element, capacity))
        }
        InterfaceTypeSnapshot::Map(key, value) => {
            let key = import_interface_type_inner(key, types, interner, resolver)?;
            let value = import_interface_type_inner(value, types, interner, resolver)?;
            Ok(types.map(key, value))
        }
        InterfaceTypeSnapshot::Ledger(key, value) => {
            let key = import_interface_type_inner(key, types, interner, resolver)?;
            let value = import_interface_type_inner(value, types, interner, resolver)?;
            Ok(types.ledger(key, value))
        }
        InterfaceTypeSnapshot::Record(fields) => {
            let mut remapped = Vec::with_capacity(fields.len());
            for (name, field_ty) in fields {
                remapped.push((
                    interner.intern(name),
                    import_interface_type_inner(field_ty, types, interner, resolver)?,
                ));
            }
            Ok(types.record(remapped))
        }
        InterfaceTypeSnapshot::Set(element) => {
            let element = import_interface_type_inner(element, types, interner, resolver)?;
            Ok(types.set(element))
        }
        InterfaceTypeSnapshot::Promissum(inner) => {
            let inner = import_interface_type_inner(inner, types, interner, resolver)?;
            Ok(types.promissum(inner))
        }
        InterfaceTypeSnapshot::PromissumFailable(success, alternate) => {
            let success = import_interface_type_inner(success, types, interner, resolver)?;
            let alternate = import_interface_type_inner(alternate, types, interner, resolver)?;
            Ok(types.promissum_failable(success, alternate))
        }
        InterfaceTypeSnapshot::Cursor(inner) => {
            let inner = import_interface_type_inner(inner, types, interner, resolver)?;
            Ok(types.cursor(inner))
        }
        InterfaceTypeSnapshot::AsyncCursor(item, alternate) => {
            let item = import_interface_type_inner(item, types, interner, resolver)?;
            let alternate = import_interface_type_inner(alternate, types, interner, resolver)?;
            Ok(types.async_cursor(item, alternate))
        }
        InterfaceTypeSnapshot::Tensor(element, shape) => {
            let element = import_interface_type_inner(element, types, interner, resolver)?;
            let shape = import_interface_index(shape, types, interner)?;
            Ok(types.tensor_with_shape(element, shape))
        }
        InterfaceTypeSnapshot::Vector(element, width) => {
            let element = import_interface_type_inner(element, types, interner, resolver)?;
            let width = import_interface_index(width, types, interner)?;
            Ok(types.vector_with_width(element, width))
        }
        InterfaceTypeSnapshot::Matrix(element, shape) => {
            let element = import_interface_type_inner(element, types, interner, resolver)?;
            let shape = import_interface_index(shape, types, interner)?;
            Ok(types.matrix_with_shape(element, shape))
        }
        InterfaceTypeSnapshot::Sparsa(element, shape) => {
            let element = import_interface_type_inner(element, types, interner, resolver)?;
            let shape = import_interface_index(shape, types, interner)?;
            Ok(types.sparsa_with_shape(element, shape))
        }
        InterfaceTypeSnapshot::Atomic(element) => {
            let element = import_interface_type_inner(element, types, interner, resolver)?;
            Ok(types.atomic(element))
        }
        InterfaceTypeSnapshot::Complex(element) => {
            let element = import_interface_type_inner(element, types, interner, resolver)?;
            Ok(types.complex(element))
        }
        InterfaceTypeSnapshot::Intervallum(bound) => {
            let bound = import_interface_type_inner(bound, types, interner, resolver)?;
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
            let inner = import_interface_type_inner(inner, types, interner, resolver)?;
            Ok(types.option(inner))
        }
        InterfaceTypeSnapshot::Ref(mutability, inner) => {
            let inner = import_interface_type_inner(inner, types, interner, resolver)?;
            Ok(types.reference(*mutability, inner))
        }
        InterfaceTypeSnapshot::Func(callable) => {
            let sig = import_interface_callable_inner(callable, types, interner, resolver)?;
            Ok(types.intern(Type::Func(sig)))
        }
        InterfaceTypeSnapshot::Param(name) => Ok(types.intern(Type::Param(interner.intern(name)))),
        InterfaceTypeSnapshot::Applied(base, args) => {
            let base = import_interface_type_inner(base, types, interner, resolver)?;
            let args = args
                .iter()
                .map(|arg| match arg {
                    InterfaceAppliedArg::Type(ty) => {
                        import_interface_type_inner(ty, types, interner, resolver)
                            .map(radix_types::AppliedArg::Type)
                    }
                    InterfaceAppliedArg::Size(index) => {
                        import_interface_index(index, types, interner)
                            .map(radix_types::AppliedArg::Size)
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
                })
                .collect::<FileInterfaceResult<Vec<_>>>()?;
            Ok(types.intern(Type::Applied(base, args)))
        }
        InterfaceTypeSnapshot::Union(members) => {
            let members = members
                .iter()
                .map(|member| import_interface_type_inner(member, types, interner, resolver))
                .collect::<FileInterfaceResult<Vec<_>>>()?;
            Ok(types.intern(Type::Union(members)))
        }
        InterfaceTypeSnapshot::Intersection(members) => {
            let members = members
                .iter()
                .map(|member| import_interface_type_inner(member, types, interner, resolver))
                .collect::<FileInterfaceResult<Vec<_>>>()?;
            Ok(types.intern(Type::Intersection(members)))
        }
        InterfaceTypeSnapshot::Tuple(elements) => {
            let elements = elements
                .iter()
                .map(|element| import_interface_type_inner(element, types, interner, resolver))
                .collect::<FileInterfaceResult<Vec<_>>>()?;
            Ok(types.tuple(elements))
        }
        InterfaceTypeSnapshot::BuiltinNominal(builtin) => {
            let Some(resolver) = resolver else {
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
            };
            Ok(types.intern(ty))
        }
        InterfaceTypeSnapshot::Nominal(nominal) => {
            import_nominal_type(nominal, types, interner, resolver)
        }
    }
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
        _ => Err(FileInterfaceError::NominalTypeUnsupported { kind: nominal.kind }),
    }
}

// CALLABLE CONTRACT

/// Rebuild the semantic portion of a callable in the consumer's arenas.
///
/// Preserves generic/value parameter order, defaults, modes, and flags. Reconstructs absent return
/// wrappers from async/generator flags, moving a separate error type into a newly created async
/// wrapper. Axis markers, tensor-policy requirements, eligibility proofs, and device contracts are
/// not fields of `FuncSig` and must be installed separately by declaration-aware consumers. An
/// attached eligibility contract must pass `eligibility_contract_valid` before signature import;
/// its body is not reanalyzed. The resolver and arenas must be coherent, with nominal shells
/// registered. Allocations are not rolled back on error.
///
/// # Errors
///
/// Returns `EligibilityContractInvalid` before importing signature types if the attached proof's
/// signature or channel is invalid. Also returns `FileInterfaceError` when any parameter, return,
/// alternate-exit, constraint alternative, or type-valued default fails type import, including
/// nominal, index-arithmetic, and nested eligibility-contract failures.
///
/// # Panics
///
/// Can panic if resolver-held type IDs do not belong to the supplied type table.
pub fn import_interface_callable_with_resolver(
    callable: &InterfaceCallable,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: &Resolver,
) -> FileInterfaceResult<FuncSig> {
    import_interface_callable_inner(callable, types, interner, Some(resolver))
}

/// Supply return wrappers absent from syntax-built snapshots without double-wrapping semantic ones.
///
/// A new async cursor consumes `err`, defaulting its alternate type to `numquam`; a new promise
/// consumes `err` only when present. A synchronous generator becomes an array and keeps a separate
/// error channel. Existing matching wrappers leave both `ret` and `err` unchanged: wrapper/error
/// consistency is assumed from the producer, not repaired here.
fn import_callable_return_shape(
    callable: &InterfaceCallable,
    mut ret: TypeId,
    mut err: Option<TypeId>,
    types: &mut TypeTable,
) -> (TypeId, Option<TypeId>) {
    if callable.is_async
        && callable.is_generator
        && !matches!(types.get(ret), Type::AsyncCursor(_, _))
    {
        let alternate = err
            .take()
            .unwrap_or_else(|| types.primitive(Primitive::Never));
        ret = types.async_cursor(ret, alternate);
    } else if callable.is_async
        && !callable.is_generator
        && !matches!(
            types.get(ret),
            Type::Promise(_) | Type::PromiseFailable(_, _)
        )
    {
        ret = if let Some(err_ty) = err.take() {
            types.promissum_failable(ret, err_ty)
        } else {
            types.promissum(ret)
        };
    }
    if callable.is_generator && !callable.is_async && !matches!(types.get(ret), Type::Array(_)) {
        ret = types.array(ret);
    }
    (ret, err)
}

/// Import semantic signature fields, normalizing the return shape before rebuilding parameter rows.
///
/// Declaration-only metadata deliberately stays outside `FuncSig`. Defaults are copied by their own
/// variant without verifying that they match the declared parameter sort; producers own that
/// invariant. Eligibility is checked before arena mutation so an inconsistent attached proof cannot
/// be silently discarded when the signature is reduced to `FuncSig`.
fn import_interface_callable_inner(
    callable: &InterfaceCallable,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: Option<&Resolver>,
) -> FileInterfaceResult<FuncSig> {
    if !callable.eligibility_contract_valid() {
        return Err(FileInterfaceError::EligibilityContractInvalid);
    }
    let ret = import_interface_type_inner(&callable.ret, types, interner, resolver)?;
    let err = callable
        .err
        .as_ref()
        .map(|err| import_interface_type_inner(err, types, interner, resolver))
        .transpose()?;
    let (ret, err) = import_callable_return_shape(callable, ret, err, types);
    Ok(FuncSig {
        type_params: callable
            .type_params
            .iter()
            .map(|param| {
                Ok(GenericParamDescriptor {
                    name: interner.intern(&param.name),
                    sort: match param.kind {
                        GenericParamKind::Type => GenericParamSort::Type,
                        GenericParamKind::Size => GenericParamSort::Size,
                        GenericParamKind::Policy => GenericParamSort::Policy,
                    },
                    constraint: import_type_param_constraint(
                        &param.constraint,
                        types,
                        interner,
                        resolver,
                    )?,
                    default: param
                        .default
                        .as_ref()
                        .map(|default| match default {
                            InterfaceGenericParamDefault::Typus(snapshot) => {
                                import_interface_type_inner(snapshot, types, interner, resolver)
                                    .map(SemanticGenericParamDefault::Type)
                            }
                            InterfaceGenericParamDefault::Magnitudo(value) => {
                                Ok(SemanticGenericParamDefault::Size(*value))
                            }
                            InterfaceGenericParamDefault::Via(member) => Ok(
                                SemanticGenericParamDefault::PolicyName(interner.intern(member)),
                            ),
                        })
                        .transpose()?,
                    domain: param.domain.as_ref().map(|members| PolicyDomain {
                        members: members
                            .iter()
                            .map(|member| interner.intern(member))
                            .collect(),
                    }),
                })
            })
            .collect::<FileInterfaceResult<Vec<_>>>()?,
        params: callable
            .params
            .iter()
            .map(|param| {
                Ok(ParamType {
                    ty: import_interface_type_inner(&param.ty, types, interner, resolver)?,
                    mode: param.mode,
                    optional: param.optional,
                    sponte: param.sponte,
                })
            })
            .collect::<FileInterfaceResult<Vec<_>>>()?,
        ret,
        err,
        is_async: callable.is_async,
        is_generator: callable.is_generator,
        is_capturing: callable.is_capturing,
        is_pure: callable.is_pure,
        is_readonly: callable.is_readonly,
        is_static: callable.is_static,
    })
}

/// Snapshot a semantic callable with nominal names and resolver-known imported identities.
///
/// Generic and value parameter order, constraints, defaults, return/error types, and
/// async/generator flags are copied from `sig`. Tensor-policy requirements start empty, parameter
/// `axis` flags start false, and `eligibility` and `device` are `None`; a declaration-aware builder
/// must attach these separately. The signature, resolver, arenas, and symbols must come from one
/// analysis; inputs are not mutated. No exporting-module identity fallback is supplied for local
/// nominals.
///
/// # Errors
///
/// Returns `FileInterfaceError` if any signature type, constraint alternative, or type-valued
/// default cannot be snapshotted. `Implet` generic bounds are unsupported rather than exported as
/// unbounded.
///
/// # Panics
///
/// Panics if a visited type/index ID or symbol is outside the supplied arenas. IDs and names from a
/// different analysis are not checked for ownership; callers must supply coherent companion state.
pub fn snapshot_interface_callable_with_resolver(
    sig: &FuncSig,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
) -> FileInterfaceResult<InterfaceCallable> {
    snapshot_interface_callable_inner(sig, types, interner, Some(resolver), None)
}

/// Snapshot a semantic callable with a fallback home-module identity for nested nominals.
///
/// Generic and value parameter order, constraints, defaults, return/error types, and
/// async/generator flags are copied from `sig`. Tensor-policy requirements start empty, parameter
/// `axis` flags start false, and `eligibility` and `device` are `None`; a declaration-aware builder
/// must attach these separately. The signature, resolver, arenas, and symbols must come from one
/// analysis; inputs are not mutated. `module_identity` has the same fallback semantics as
/// `snapshot_interface_type_with_identity`; `None` leaves local nominals identity-less when the
/// resolver supplies no identity.
///
/// # Errors
///
/// Returns `FileInterfaceError` if any signature type, constraint alternative, or type-valued
/// default cannot be snapshotted. `Implet` generic bounds are unsupported rather than exported as
/// unbounded.
///
/// # Panics
///
/// Panics if a visited type/index ID or symbol is outside the supplied arenas. IDs and names from a
/// different analysis are not checked for ownership; callers must supply coherent companion state.
pub fn snapshot_interface_callable_with_identity(
    sig: &FuncSig,
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceCallable> {
    snapshot_interface_callable_inner(sig, types, interner, Some(resolver), module_identity)
}

/// Snapshot a type declaration's generic parameter descriptors (names, kinds,
/// optional defaults, and optional scoped policy domains) into portable
/// [`InterfaceGenericParam`] entries.
///
/// # Errors
///
/// Returns `FileInterfaceError` if a type-valued default cannot be snapshotted.
pub fn snapshot_interface_generic_params_with_identity(
    descriptors: &[GenericParamDescriptor],
    types: &TypeTable,
    interner: &Interner,
    resolver: &Resolver,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<Vec<InterfaceGenericParam>> {
    descriptors
        .iter()
        .map(|param| {
            Ok(InterfaceGenericParam {
                name: interner.resolve(param.name).to_owned(),
                kind: match param.sort {
                    GenericParamSort::Type => GenericParamKind::Type,
                    GenericParamSort::Size => GenericParamKind::Size,
                    GenericParamSort::Policy => GenericParamKind::Policy,
                },
                default: param
                    .default
                    .as_ref()
                    .map(|default| {
                        snapshot_generic_param_default(
                            default,
                            types,
                            interner,
                            Some(resolver),
                            module_identity,
                        )
                    })
                    .transpose()?,
                domain: param.domain.as_ref().map(|domain| {
                    domain
                        .members
                        .iter()
                        .map(|member| interner.resolve(*member).to_owned())
                        .collect()
                }),
            })
        })
        .collect()
}

fn canonicalize_snapshot_policy_member(word: &str) -> String {
    match word {
        "asc" => radix_lexer::KeywordId::Ascendens.canonical_key().to_owned(),
        "desc" => radix_lexer::KeywordId::Descendens
            .canonical_key()
            .to_owned(),
        _ => word.to_owned(),
    }
}

fn snapshot_generic_param_default(
    default: &SemanticGenericParamDefault,
    types: &TypeTable,
    interner: &Interner,
    resolver: Option<&Resolver>,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceGenericParamDefault> {
    match default {
        SemanticGenericParamDefault::Type(ty) => {
            snapshot_interface_type_inner(*ty, types, interner, resolver, module_identity)
                .map(|snapshot| InterfaceGenericParamDefault::Typus(Box::new(snapshot)))
        }
        SemanticGenericParamDefault::Size(value) => {
            Ok(InterfaceGenericParamDefault::Magnitudo(*value))
        }
        SemanticGenericParamDefault::PolicyName(member) => Ok(InterfaceGenericParamDefault::Via(
            canonicalize_snapshot_policy_member(interner.resolve(*member)),
        )),
        SemanticGenericParamDefault::Policy(
            radix_types::GenericPolicyArg::Policy(member)
            | radix_types::GenericPolicyArg::Param(member),
        ) => Ok(InterfaceGenericParamDefault::Via(
            canonicalize_snapshot_policy_member(interner.resolve(*member)),
        )),
        // A policy default is a spelled member; a hole has no witness.
        SemanticGenericParamDefault::Policy(radix_types::GenericPolicyArg::Infer(_)) => {
            Err(FileInterfaceError::InferenceTypeUnsupported)
        }
    }
}

/// Copy only facts present in `FuncSig`, carrying nominal context through all signature types.
///
/// Do not infer declaration metadata from semantic passing modes or return types: producers with
/// HIR and side tables augment the resulting callable after this conversion.
fn snapshot_interface_callable_inner(
    sig: &FuncSig,
    types: &TypeTable,
    interner: &Interner,
    resolver: Option<&Resolver>,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceCallable> {
    Ok(InterfaceCallable {
        mutates_receiver: None,
        type_params: sig
            .type_params
            .iter()
            .map(|param| {
                Ok(InterfaceCallableParam {
                    name: interner.resolve(param.name).to_owned(),
                    kind: match param.sort {
                        GenericParamSort::Type => GenericParamKind::Type,
                        GenericParamSort::Size => GenericParamKind::Size,
                        GenericParamSort::Policy => GenericParamKind::Policy,
                    },
                    constraint: snapshot_type_param_constraint(
                        &param.constraint,
                        types,
                        interner,
                        resolver,
                        module_identity,
                    )?,
                    default: param
                        .default
                        .as_ref()
                        .map(|default| {
                            snapshot_generic_param_default(
                                default,
                                types,
                                interner,
                                resolver,
                                module_identity,
                            )
                        })
                        .transpose()?,
                    domain: param.domain.as_ref().map(|domain| {
                        domain
                            .members
                            .iter()
                            .map(|member| {
                                canonicalize_snapshot_policy_member(interner.resolve(*member))
                            })
                            .collect()
                    }),
                })
            })
            .collect::<FileInterfaceResult<Vec<_>>>()?,
        tensor_edge_policy_requirements: Vec::new(),
        params: sig
            .params
            .iter()
            .map(|param| {
                Ok(InterfaceParam {
                    ty: snapshot_interface_type_inner(
                        param.ty,
                        types,
                        interner,
                        resolver,
                        module_identity,
                    )?,
                    mode: param.mode,
                    optional: param.optional,
                    sponte: param.sponte,
                    // Producers with source access overwrite this from the
                    // declaration's `axis` marker (`set_axis_params`); a
                    // `FuncSig` alone cannot carry the marker.
                    axis: false,
                })
            })
            .collect::<FileInterfaceResult<Vec<_>>>()?,
        ret: Box::new(snapshot_interface_type_inner(
            sig.ret,
            types,
            interner,
            resolver,
            module_identity,
        )?),
        err: sig
            .err
            .map(|err| {
                snapshot_interface_type_inner(err, types, interner, resolver, module_identity)
                    .map(Box::new)
            })
            .transpose()?,
        is_async: sig.is_async,
        is_generator: sig.is_generator,
        is_capturing: sig.is_capturing,
        is_pure: sig.is_pure,
        is_readonly: sig.is_readonly,
        is_static: sig.is_static,
        // A semantic `FuncSig` carries neither a body proof nor an authored device role.
        // Export builders with analyzed bodies attach proofs separately from role/body channels;
        // inferring either here would turn a matching signature into an unjustified body claim.
        eligibility: None,
        device: None,
    })
}

/// Remap each allowed alternative without changing its order or interpreting an empty list as
/// `Any`.
fn import_type_param_constraint(
    constraint: &InterfaceTypeParamConstraint,
    types: &mut TypeTable,
    interner: &mut Interner,
    resolver: Option<&Resolver>,
) -> FileInterfaceResult<TypeParamConstraint> {
    match constraint {
        InterfaceTypeParamConstraint::Any => Ok(TypeParamConstraint::Any),
        InterfaceTypeParamConstraint::OneOf(options) => options
            .iter()
            .map(|option| import_interface_type_inner(option, types, interner, resolver))
            .collect::<FileInterfaceResult<Vec<_>>>()
            .map(TypeParamConstraint::OneOf),
        InterfaceTypeParamConstraint::Float => Ok(TypeParamConstraint::Float),
        InterfaceTypeParamConstraint::Signed => Ok(TypeParamConstraint::Signed),
        InterfaceTypeParamConstraint::Unsigned => Ok(TypeParamConstraint::Unsigned),
        InterfaceTypeParamConstraint::Bits => Ok(TypeParamConstraint::Bits),
        InterfaceTypeParamConstraint::Word => Ok(TypeParamConstraint::Word),
        InterfaceTypeParamConstraint::Page => Ok(TypeParamConstraint::Page),
        InterfaceTypeParamConstraint::Decimal => Ok(TypeParamConstraint::Decimal),
    }
}

/// Snapshot representable constraints without weakening unsupported contract bounds to `Any`.
fn snapshot_type_param_constraint(
    constraint: &TypeParamConstraint,
    types: &TypeTable,
    interner: &Interner,
    resolver: Option<&Resolver>,
    module_identity: Option<&InterfaceLibraryIdentity>,
) -> FileInterfaceResult<InterfaceTypeParamConstraint> {
    match constraint {
        TypeParamConstraint::Any => Ok(InterfaceTypeParamConstraint::Any),
        TypeParamConstraint::OneOf(options) => options
            .iter()
            .map(|option| {
                snapshot_interface_type_inner(*option, types, interner, resolver, module_identity)
            })
            .collect::<FileInterfaceResult<Vec<_>>>()
            .map(InterfaceTypeParamConstraint::OneOf),
        TypeParamConstraint::Float => Ok(InterfaceTypeParamConstraint::Float),
        TypeParamConstraint::Signed => Ok(InterfaceTypeParamConstraint::Signed),
        TypeParamConstraint::Unsigned => Ok(InterfaceTypeParamConstraint::Unsigned),
        TypeParamConstraint::Bits => Ok(InterfaceTypeParamConstraint::Bits),
        TypeParamConstraint::Word => Ok(InterfaceTypeParamConstraint::Word),
        TypeParamConstraint::Page => Ok(InterfaceTypeParamConstraint::Page),
        TypeParamConstraint::Decimal => Ok(InterfaceTypeParamConstraint::Decimal),
        // Without a portable contract-bound shape, rejection is safer than an unbounded export.
        TypeParamConstraint::Implements(_) => Err(FileInterfaceError::NominalTypeUnsupported {
            kind: InterfaceNominalKind::Interface,
        }),
    }
}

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
        IndexExpr::Add { .. } | IndexExpr::Subtract { .. } => {
            match radix_types::evaluate_index_dimension(index_id, types)
                .map_err(FileInterfaceError::InvalidIndexArithmetic)?
            {
                Some(value) => Ok(InterfaceIndexSnapshot::Literal(value)),
                None => Err(FileInterfaceError::InferenceTypeUnsupported),
            }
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
fn import_interface_index(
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
