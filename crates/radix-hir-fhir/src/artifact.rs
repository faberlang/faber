//! Wire records for one analyzed-HIR module and its persisted semantic side tables.
//!
//! The module driver assembles these records in `radix-module/src/hir/serialize.rs`.
//! `crate::loaded` reconstructs neutral arenas; the module driver restores compiler-only state;
//! resolver snapshot mapping lives in `radix-semantic/src/scope.rs`. Live compiler
//! passes, lookup caches, and diagnostics deliberately stay outside this data model.
//!
//! Producers must supply HIR, presentation, types, symbols, and facts from one analysis
//! snapshot. `TypeId` and `IndexId` refer to that snapshot's arenas; symbols are positions
//! in its ordered string table. Definitions and HIR nodes are module-local identities,
//! not package-global numbers. Each carried provider has its own companion arenas.
//!
//! These serde-derived carriers neither validate themselves nor perform I/O. Unit
//! `crate::decode_sexp` checks the exact version and shape, rejects trailing text,
//! and runs integrity validation before
//! returning a snapshot. Reconstruction may reject further arena-structure errors;
//! successful decoding does not rerun typechecking or establish backend support.
//!
//! Authored device roles, original typed-body eligibility proofs, and per-target kernel
//! requirements are separate facts. None grants runtime permission or proves a compiled-in
//! backend. The independently versioned package envelope lives in `crate::package`;
//! downstream source emission and HIR-to-MIR lowering consume reconstructed driver state.

use radix_lexer::{Span, Symbol};
use radix_types::{
    BuiltinTensorEdgePolicy, DefId, FuncSig, IndexId, NumericWidth, ResolvedGenericCall,
    SemanticParamMode, TypeId, TypeTableSnapshot,
};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Category of an imported nominal type in a resolver snapshot.
///
/// The resolver maps this wire enum to its semantic category; it does not identify a definition by
/// itself.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum NominalKind {
    /// A struct or genus declaration.
    Struct,
    /// An enumeration or union declaration.
    Enum,
    /// A contract/interface declaration.
    Interface,
    /// A computational space declaration.
    Space,
}

/// Persisted compiler route for a function, not evidence that a backend is available.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RadixLaneWire {
    /// Function assigned to the AIR specialization route.
    Air,
    /// Function assigned to the MIR route.
    Mir,
    /// Function assigned to direct HIR consumption.
    HirDirect,
}

/// Compiler route and optional reverse-differentiation companion for one function.
///
/// The semantic producer associates backward companions with AIR functions. This data carrier does
/// not enforce that pairing.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RadixLaneEntryWire {
    /// Function definition in the enclosing artifact's identity namespace.
    pub def_id: DefId,
    /// Compiler route recorded by analysis.
    pub lane: RadixLaneWire,
    /// Companion metadata, or `None` when no backward companion was declared.
    pub backward: Option<RadixBackwardWire>,
}

/// Identity and input selection for a generated backward companion.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RadixBackwardWire {
    /// Companion name in the enclosing artifact's interner.
    pub companion_name: Symbol,
    /// Allocated companion definition identity, distinct from its primal function.
    pub companion_def_id: DefId,
    /// Explicit parameter names in annotation order; `None` selects all tensor inputs. An empty
    /// vector records an explicitly empty selection.
    pub selected_params: Option<Vec<Symbol>>,
    /// Paired `forward_saved` companion and opaque saves bundle, when requested.
    pub forward_saved: Option<RadixForwardSavedWire>,
}

/// Wire representation of a paired `forward_saved` companion and its opaque saves type.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RadixForwardSavedWire {
    /// Generated forward-with-saves function's name in the enclosing artifact's interner.
    pub companion_name: Symbol,
    /// Forward-with-saves definition identity.
    pub companion_def_id: DefId,
    /// Opaque saves bundle nominal struct identity.
    pub saves_def_id: DefId,
    /// Optional user-facing name for the saves bundle type.
    pub saves_type: Option<Symbol>,
}

/// Imported export surface needed after the live resolver has been discarded.
///
/// Symbols and types use the importing artifact's arenas, not the exporter's original numeric IDs.
/// `Resolver::to_snapshot` in `radix-semantic/src/scope.rs` sorts map/set-derived vectors by their
/// keys. Field and method vectors retain their supplied order. Empty collections mean no recorded
/// exports or facts of that family, not a request to rediscover them from files.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FileInterfaceSnapshot {
    /// Closed scalar-f32 proof contracts keyed by consumer-visible function symbol. Each key must
    /// name a function export with the signature required by `EligibilityProofWire::ScalarF32V1`;
    /// duplicate contract keys are rejected on decode. Empty means no imported proofs are carried.
    pub eligibility_contracts: Vec<(Symbol, EligibilityContractWire)>,
    /// Authored device contracts keyed by consumer-visible function symbol. Decode rejects
    /// duplicate keys, non-function members, and empty canonical bodies. Empty means no device
    /// roles are carried.
    pub device_contracts: Vec<(Symbol, DeviceContractWire)>,
    /// Consumer-visible export names paired with callable, nominal, or resolved-type surfaces.
    /// Symbols and all nested types belong to this snapshot's importing context.
    pub exports: Vec<(Symbol, FileExportSnapshot)>,
    /// Availability gates keyed by consumer-visible member symbol; absent members have no recorded
    /// gate.
    pub unavailable: Vec<(Symbol, Vec<UnavailableWire>)>,
    /// Folded constants keyed by consumer-visible symbol; absence means no folded value is
    /// available.
    pub const_values: Vec<(Symbol, ConstValueWire)>,
    /// Sorted constant-export symbols. Constants use the `Type` export shape, so this set
    /// distinguishes them from type declarations.
    pub const_members: Vec<Symbol>,
    /// Sorted `(canonical name, consumer-visible export key)` rows for locale-projected interfaces.
    pub canonical_exports: Vec<(Symbol, Symbol)>,
    /// Generic tensor edge-policy obligations keyed by imported function symbol.
    /// The row's function identity is the resolver-local builtin key assigned
    /// during import; type identities belong to this consumer's arena.
    pub tensor_edge_policy_requirements: Vec<(Symbol, TensorEdgePolicyFunctionRequirementsWire)>,
    /// Sorted consumer-visible symbols of exported functions flagged `field_walk_template`.
    pub field_walk_templates: Vec<Symbol>,
    /// Sorted consumer-visible symbols of exported functions assigned to `RadixLane::Air`.
    pub air_callables: Vec<Symbol>,
    /// Stable library identity, or `None` if the exporter recorded none. Matching member names
    /// alone do not establish library identity.
    pub identity: Option<InterfaceLibraryIdentityWire>,
    /// Exporter-declared `@ shader_contract` roles keyed by consumer-visible function symbol.
    /// Empty means no imported shader-contract roles are carried.
    #[serde(default)]
    pub shader_contract_roles: Vec<(Symbol, String)>,
    /// Module-level deprecation attached to `regio`, if any.
    #[serde(default)]
    pub module_deprecation: Option<DeprecationWire>,
    /// Declaration deprecation metadata keyed by consumer-visible export symbol.
    #[serde(default)]
    pub deprecated: Vec<(Symbol, DeprecationWire)>,
    /// Member deprecation metadata keyed by `(owner_type_symbol, member_symbol)`.
    #[serde(default)]
    pub deprecated_members: Vec<((Symbol, Symbol), DeprecationWire)>,
}

/// Stable library coordinates retained independently of local import spellings.
///
/// These strings identify a provider surface; they are not filesystem paths or interned symbols.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct InterfaceLibraryIdentityWire {
    /// Provider identifier, such as the provider portion of a library import; must be nonempty for
    /// acceptance by the unit integrity checker.
    pub provider: String,
    /// Optional package coordinate; `None` means the identity has no package component.
    pub package: Option<String>,
    /// Source-order module-name segments within the provider/package. The unit integrity checker
    /// requires a nonempty vector; there is no accepted empty-vector root sentinel.
    pub module_path: Vec<String>,
}

/// Authored device role, launch visibility, and body channel for an imported callable.
///
/// This preserves the exported declaration's contract independently of inferred eligibility. A
/// role without a usable body cannot support composition, and public visibility alone does not
/// prove that a target can launch it. `radix-semantic/src/scope.rs` maps these records to live
/// interface contracts; this carrier does not decode or execute canonical bodies.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeviceContractWire {
    /// Compute entry or composition-helper role, not a graphics shader stage.
    pub role: DeviceRoleWire,
    /// Exporter's launch-surface visibility, independent of its device role.
    pub visibility: DeviceVisibilityWire,
    /// Body availability and, for compiled bodies, the producing compilation profile.
    pub body: DeviceBodyChannelWire,
}

/// Closed ordinary-callable proof, independent of authored device role or placement mode.
///
/// The current proof requires `DeviceBodyChannelWire::Source` and a concrete scalar-f32 function
/// signature. Integrity checks validate that contract shape, not the exporter's typed body. A
/// transported proof is neither runtime permission nor a launchability certificate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EligibilityContractWire {
    /// Versioned proof domain the producer established before exporting the callable.
    pub proof: EligibilityProofWire,
    /// Body availability; only `Source` is accepted for the current proof domain on decode.
    pub body: DeviceBodyChannelWire,
}

/// Versioned typed-body proof domains understood by imported ordinary-callable contracts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EligibilityProofWire {
    /// Closed scalar-f32 helper proof. The corresponding function export must be nongeneric,
    /// synchronous, nongenerator, without an alternate exit, with an f32 result and only required,
    /// owned f32 parameters without `sponte`. The wire signature does not retain axis flags;
    /// the semantic producer must establish the narrower body and parameter restrictions.
    ScalarF32V1,
    /// Explicit pure-static fixed-width helper proof.
    PureStaticV1,
}

/// Compute-device declaration role, separate from graphics stages and inferred body proofs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceRoleWire {
    /// Device function that can be a launch entry when public and admitted by the consumer.
    Kernel,
}

/// Launch-surface visibility of an imported device callable, not general member visibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceVisibilityWire {
    /// Exported launch-surface entry, still subject to role, body, and target checks.
    Public,
    /// Module-internal composition helper, not a consumer launch entry.
    Private,
}

/// Availability route for a callable body, separate from its exported signature.
///
/// `Source` is a marker, not embedded HIR; provider carriage is stored separately. Canonical bytes
/// remain opaque to the unit codec, which only rejects an empty canonical device template. Body
/// compatibility and availability at the eventual composition site must be checked by the consumer.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceBodyChannelWire {
    /// The exporting interface was built with a source body available to its consumer. Decoding
    /// does not look up that source or prove that it remains reachable.
    Source,
    /// Compiled body template and its producing profile. This record omits the live interface's
    /// derived content digest; resolver reconstruction recomputes it from the retained bytes.
    Canonical {
        /// Opaque serialized body bytes; must be nonempty in an imported device contract.
        template: Vec<u8>,
        /// Device compilation profile that produced the template, not the loader's current policy.
        device_mode: radix_types::DeviceMode,
    },
    /// No usable source or compatible compiled body; a signature alone cannot back composition.
    Missing,
}

/// Serializable folded constant value of a file-interface export.
///
/// The integer representation keeps the full signed 128-bit fold domain using ordinary 64-bit
/// scalar fields in either codec.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ConstValueWire {
    /// Two's-complement signed integer with upper `high` and lower `low` halves.
    Int {
        /// Signed upper 64 bits, including the integer's sign.
        high: i64,
        /// Unsigned lower 64 bits.
        low: u64,
    },
    /// Floating-point literal value, not a textual spelling.
    Float(f64),
    /// Boolean literal value.
    Bool(bool),
    /// Owned text payload, independent of the artifact interner.
    Text(String),
    /// Ordered recursive constant elements; an empty vector is an empty constant list.
    List(Vec<ConstValueWire>),
}

/// Persisted `@ nondum` gate for an imported function or method.
///
/// Loading retains the refusal rather than treating a bodyless declaration as an implementation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnavailableWire {
    /// Target spelling restricted by the gate; `None` applies to every target.
    pub target: Option<String>,
    /// Authored explanation, or `None` when no explanation was supplied.
    pub reason: Option<String>,
}

/// Persisted `@ faber deprecated` (`la`: `@ faber obsoletum`) metadata for a module, item, or member.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct DeprecationWire {
    /// Optional version introduced (`since` / `ex`).
    #[serde(default)]
    pub since: Option<String>,
    /// Optional human explanation (`note` / `ratio`).
    #[serde(default)]
    pub note: Option<String>,
    /// Optional replacement hint (`replace` / `pro`).
    #[serde(default)]
    pub replace: Option<String>,
    /// Optional target retirement edition name (`retired` / `finis`).
    #[serde(default)]
    pub retired: Option<String>,
}

/// One imported export interpreted with the enclosing artifact's type and symbol arenas.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum FileExportSnapshot {
    /// Callable signature for an exported free function. Analysis-only axis flags are not
    /// represented here.
    Function(FuncSig),
    /// A type export or a constant's value type; `FileInterfaceSnapshot::const_members`
    /// distinguishes the latter.
    Type {
        /// Resolved exported type in the enclosing type snapshot.
        ty: TypeId,
        /// Nominal definition when one exists; `None` for exports represented only by a resolved
        /// type body.
        def_id: Option<DefId>,
    },
    /// Enum identity and the imported variant/member surface needed by source emission and MIR.
    Enum {
        /// Imported enum definition in the consumer's definition namespace.
        def_id: DefId,
        /// Resolved enum type in the consumer's type snapshot.
        ty: TypeId,
        /// Variants in declaration order, including consumer-local identities and payloads.
        variants: Vec<EnumVariantSnapshot>,
        /// Shared union fields in declaration order.
        shared_fields: Vec<StructFieldSnapshot>,
    },
    /// Struct identity and the member surface required by downstream consumers.
    Struct {
        /// Imported struct definition in the consumer's definition namespace.
        def_id: DefId,
        /// Resolved struct type in the consumer's type snapshot.
        ty: TypeId,
        /// Declared generic parameter names in declaration order; empty means nongeneric.
        type_params: Vec<Symbol>,
        /// Fields in declaration order; empty for a fieldless struct.
        fields: Vec<StructFieldSnapshot>,
        /// Imported method identities and signatures in producer order; empty when none are
        /// recorded.
        methods: Vec<StructMethodSnapshot>,
        /// Whether analysis recorded the struct's JSON-conversion opt-in.
        is_json: bool,
        /// Declared contracts with arguments in this artifact's type arena; empty means no recorded
        /// contract implementations.
        implements: Vec<radix_types::ContractRef>,
    },
    /// Computational space identity and its imported axes and methods in declaration order.
    Space {
        /// Imported space definition in the consumer's definition namespace.
        def_id: DefId,
        /// Resolved space type in the consumer's type snapshot.
        ty: TypeId,
        /// Imported axes `(name, def_id)` in declaration order.
        axes: Vec<(Symbol, DefId)>,
        /// Imported methods `(name, def_id)` in declaration order.
        methods: Vec<(Symbol, DefId)>,
    },
}

/// Imported enum variant identity and payload contract.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EnumVariantSnapshot {
    /// Consumer-local variant definition used by HIR patterns and MIR lowering.
    pub def_id: DefId,
    /// Variant spelling in the enclosing artifact's interner.
    pub name: Symbol,
    /// Payload fields in declaration order.
    pub fields: Vec<StructFieldSnapshot>,
    /// True when one or more payload fields could not be remapped during import.
    pub payload_unresolved: bool,
}

/// Imported struct field contract, including any retained default initializer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructFieldSnapshot {
    /// Field name in the enclosing artifact's interner.
    pub name: Symbol,
    /// Resolved field type in the enclosing type snapshot.
    pub ty: TypeId,
    /// Whether the field was declared optional.
    pub optional: bool,
    /// Whether construction must supply this field: analyzed producers set it when the field is
    /// neither optional nor initialized.
    pub required: bool,
    /// Authored field modifier, or `None` when no modifier was supplied.
    pub modifier: Option<radix_syntax::FieldModifier>,
    /// Authored member visibility used by imported-member access checks.
    pub visibility: radix_syntax::MemberVisibility,
    /// Analyzed initializer, or `None` when none was retained. Types and symbols use the enclosing
    /// arenas; its HIR IDs are not nodes of the enclosing module tree. Consumers use it for omitted
    /// defaults and constant member reads.
    pub init: Option<radix_hir::HirExpression>,
}

/// Imported method identity and callable contract for a struct.
///
/// Canonical and surface names are separate so locale projection need not change semantic lookup.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructMethodSnapshot {
    /// Method definition in the enclosing artifact's identity namespace.
    pub def_id: DefId,
    /// Canonical method-name symbol.
    pub name: Symbol,
    /// Consumer-visible method-name symbol after surface projection.
    pub surface_name: Symbol,
    /// Callable signature using the enclosing artifact's types and definitions.
    pub sig: FuncSig,
    /// Member visibility retained for imported access checks.
    pub visibility: radix_syntax::MemberVisibility,
    /// Target-specific or universal refusal gates; empty means no recorded gate.
    pub unavailable: Vec<UnavailableWire>,
}

/// One ordered source-to-destination conversion in the resolver coherence registry.
///
/// The owning ordinary function is preserved so typed error-conversion lookup survives loading.
/// Scope-walk state is not serialized; resolver reconstruction installs rows in the global scope.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConversionRowSnapshot {
    /// Source type in the enclosing type snapshot.
    pub source: TypeId,
    /// Destination type; reversing this pair describes a different conversion.
    pub destination: TypeId,
    /// Owning ordinary function, or `None` for a compiler-supplied builtin row.
    pub fn_def_id: Option<DefId>,
    /// Source byte span used to explain the conversion's origin.
    pub span: Span,
    /// Whether the conversion was supplied by the compiler rather than a user function.
    pub builtin: bool,
}

/// Import-facing resolver facts and conversion rows, without live scope or lookup caches.
///
/// `Resolver::to_snapshot` and `Resolver::from_snapshot` in `radix-semantic/src/scope.rs` own the
/// mapping to live state. Map/set-derived rows are sorted there for reproducibility; this struct
/// and `encode` preserve supplied order without canonicalizing it. Namespace export tiers are not
/// carried: reconstruction installs those names as public for downstream consumption, not fresh
/// import resolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolverSnapshot {
    /// Namespace-binding symbols paired with sorted member symbols; visibility tiers are excluded.
    pub namespace_exports: Vec<(Symbol, Vec<Symbol>)>,

    /// Typed imported interfaces keyed by namespace-binding symbol.
    pub file_interfaces: Vec<(Symbol, FileInterfaceSnapshot)>,

    /// Namespace-binding symbols referenced by qualified type paths.
    pub used_namespaces: Vec<Symbol>,

    /// Resolved types keyed by `(nominal category, portable-name symbol)`.
    pub imported_nominal_types: Vec<((NominalKind, Symbol), TypeId)>,

    /// Names shared by multiple imported namespaces. Nested nominal provenance is not stored, so
    /// retaining ambiguity prevents reconstruction from choosing the last namespace arbitrarily.
    pub ambiguous_imported_nominal_types: Vec<(NominalKind, Symbol)>,

    /// Conversion registry rows; the semantic producer sorts by destination, source, builtin flag,
    /// and optional function identity.
    pub conversion_rows: Vec<ConversionRowSnapshot>,

    /// Sorted `(module definition, local namespace symbol)` rows connecting qualified reads to
    /// their file interfaces.
    pub module_bindings: Vec<(DefId, Symbol)>,

    /// Selective import identities and their shader-contract roles.
    pub selective_shader_contract_roles: Vec<(DefId, String)>,
}

/// Structural classification of a persisted command-line surface.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CliModeWire {
    /// No CLI entry point or mounted command surface.
    NotCli,
    /// One root entry owns the complete option and operand surface.
    SingleCommand,
    /// Root entry dispatches to declared subcommands.
    Subcommand,
}

/// Reduced CLI exit-status expression, not an arbitrary executable expression tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CliExitWire {
    /// Literal numeric exit status.
    Fixed(i64),
    /// Exit status read from the named local binding.
    Binding(String),
    /// Exit status read from `object.field`: `object` is the source name of a local binding and
    /// `field` is its member name. Both are owned text, not symbols in the artifact interner.
    Field { object: String, field: String },
    /// An expression was present but could not be reduced to a supported CLI exit contract;
    /// consumers must not invent a status for it.
    Unsupported,
}

/// CLI argument value categories, narrower than the language type system.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CliTypeWire {
    /// Text value.
    Textus,
    /// Integer value.
    Numerus,
    /// Floating-point value.
    Fractus,
    /// Boolean value.
    Bivalens,
    /// Byte-sequence value.
    Octeti,
    /// Unknown/dynamic value category retained by CLI analysis.
    Ignotum,
    /// List of text values.
    ListaTextus,
    /// List of integer values.
    ListaNumerus,
}

/// Literal CLI default or diagnostic text for a non-literal expression.
///
/// `Expr` is not serialized source that this crate evaluates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum CliDefaultWire {
    /// Text literal default.
    Text(String),
    /// Signed integer literal default.
    Integer(i64),
    /// Floating-point literal default.
    Float(f64),
    /// Boolean literal default.
    Bool(bool),
    /// Explicit null default, distinct from an absent default field.
    Nil,
    /// Debug text for a non-literal expression, retained for inspection and later support checks.
    Expr(String),
}

/// Normalized named CLI option, without its diagnostic-only source span.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CliOptionWire {
    /// Binding name receiving the parsed value.
    pub binding: String,
    /// Same binding in the artifact interner; used as the CLI argument record's field key.
    pub binding_symbol: Symbol,
    /// Normalized argument value category.
    pub ty: CliTypeWire,
    /// Single-character short flag without `-`, or `None` when absent.
    pub short: Option<String>,
    /// Long flag without `--`, or `None` when absent.
    pub long: Option<String>,
    /// Help text, or `None` when not declared.
    pub description: Option<String>,
    /// Whether the option is available across commands.
    pub global: bool,
    /// Declared or synthesized default; `None` means no default, unlike
    /// `Some(CliDefaultWire::Nil)`.
    pub default: Option<CliDefaultWire>,
    /// Whether this is a boolean flag rather than a value-taking option; serialized under the field
    /// name `flag`.
    #[serde(rename = "flag")]
    pub is_flag: bool,
}

/// Normalized positional CLI operand, without its diagnostic-only source span.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CliOperandWire {
    /// Binding name receiving the parsed value.
    pub binding: String,
    /// Interned binding used as the CLI argument record's field key.
    pub binding_symbol: Symbol,
    /// Normalized argument value category.
    pub ty: CliTypeWire,
    /// Whether this operand captures remaining positional arguments; serialized under the field
    /// name `rest`.
    #[serde(rename = "rest")]
    pub is_rest: bool,
    /// Help text, or `None` when not declared.
    pub description: Option<String>,
    /// Whether the operand belongs to the global command surface.
    pub global: bool,
    /// Declared default, or `None` when absent; an explicit null uses `CliDefaultWire::Nil`.
    pub default: Option<CliDefaultWire>,
}

/// Normalized subcommand route and the function implementing it.
///
/// Routing paths and operand vectors preserve semantic producer order. Diagnostic spans are
/// deliberately omitted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CliCommandWire {
    /// Normalized route segments in routing order.
    pub path: Vec<String>,
    /// Imported command module's path segments, or `None` for a local command.
    pub module_path: Option<Vec<String>>,
    /// Implementation function's source name.
    pub function: String,
    /// Implementation function's symbol in the enclosing artifact interner.
    pub function_symbol: Symbol,
    /// Command's argument-record binding, or `None` when it declares none.
    pub args_binding: Option<String>,
    /// Alternate route spellings; empty means no aliases.
    pub aliases: Vec<String>,
    /// Command help text, or `None` when absent.
    pub description: Option<String>,
    /// Options local to this command; empty means no local options.
    pub options: Vec<CliOptionWire>,
    /// Positional operands local to this command, in argument order.
    pub operands: Vec<CliOperandWire>,
}

/// Normalized CLI contract used to rebuild argument parsing and command dispatch.
///
/// The semantic model lives in `radix-semantic/src/cli.rs`; the module driver maps it to and from
/// these wire records. Diagnostic spans are omitted, but binding symbols must be retained because
/// they key typed argument records.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CliProgramWire {
    /// User-facing command name.
    pub name: String,
    /// Root entry's argument-record binding name.
    pub entry_args: String,
    /// Single-command, subcommand, or non-CLI classification.
    pub mode: CliModeWire,
    /// Declared version text, or `None` when absent.
    pub version: Option<String>,
    /// Root help text, or `None` when absent.
    pub description: Option<String>,
    /// Options available to every command; empty means none.
    pub global_options: Vec<CliOptionWire>,
    /// Global positional operands in argument order; empty means none.
    pub global_operands: Vec<CliOperandWire>,
    /// Root-local single-command options; empty means none.
    pub options: Vec<CliOptionWire>,
    /// Root-local positional operands in argument order; empty means none.
    pub operands: Vec<CliOperandWire>,
    /// Declared subcommands in producer order; empty for a surface without subcommands.
    pub commands: Vec<CliCommandWire>,
    /// Reduced root exit expression; `None` means no expression was recorded, not an unsupported
    /// expression.
    pub exit: Option<CliExitWire>,
}

/// Producer-supplied source provenance, not proof of source authenticity.
///
/// The module assembler copies the caller's strings. Unit encoding/decoding neither reads source
/// files nor recomputes the hash or enforces path relativity; callers must supply portable paths
/// rather than absolute build-host paths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SourceIdentity {
    /// Source content digest, conventionally hex-encoded SHA-256 of the source bytes; not
    /// recomputed here.
    pub content_hash: String,
    /// Source path relative to the project root by producer contract; not a path to open during
    /// unit decoding.
    pub relative_path: String,
}

/// Strongest access demanded by nested closures for a captured definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CaptureModeWire {
    /// Shared/read-only use.
    Read,
    /// Mutating use, stronger than a read.
    Mutate,
    /// Move/consumption demand, stronger than mutation.
    Consume,
}

/// Aggregate capture demand for one name referenced by nested closures.
///
/// This is a fact about the enclosing function, not a separate environment layout for each closure.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptureFactWire {
    /// Referenced definition in the enclosing artifact's identity namespace.
    pub def_id: DefId,
    /// Strongest demand recorded across referencing closures.
    pub mode: CaptureModeWire,
}

/// Analyzed effects, calls, and closure captures for one function, method, or entry.
///
/// The module serializer sorts map/set-derived call and parameter rows. Vectors avoid a dependency
/// on a hash-map wire layout, but do not enforce their own uniqueness or consistency with HIR. See
/// `radix-semantic/src/function_facts.rs` for effect propagation.
#[expect(
    clippy::struct_excessive_bools,
    reason = "wire DTO mirrors independent semantic fact flags"
)]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionFactWire {
    /// Direct unsuppressed throw in the body; serialized as `direct_failure`.
    #[serde(rename = "direct_failure")]
    pub has_direct_failure: bool,
    /// Declared alternate exit, unsuppressed failure/callee, or direct host materialization
    /// requires failure handling. Entry facts exclude host-materialization seeding.
    pub may_fail: bool,
    /// Declared async posture or an analyzed await requirement.
    pub is_async: bool,
    /// Declared generator posture; false for the synthetic entry.
    pub is_generator: bool,
    /// Await observed by analysis, including handled regions; function rows clear it for declared
    /// generators.
    pub requires_await: bool,
    /// Sorted unsuppressed direct path and resolvable local-method callees. Empty is not proof the
    /// body makes no calls: indirect or unresolved calls have no edge here.
    pub call_edges: Vec<DefId>,
    /// Aggregate nested-closure demands, normally sorted by definition; empty for the entry row or
    /// a body without captures.
    pub captures: Vec<CaptureFactWire>,
    /// Sorted `(parameter definition, access mode)` rows; empty for entry facts or a parameterless
    /// function.
    pub param_modes: Vec<(DefId, SemanticParamMode)>,
    /// Declared alternate-exit type, or `None` when no channel was declared. `None` does not imply
    /// `may_fail == false`.
    pub err_ty: Option<TypeId>,
}

/// Function/method rows and separate synthetic entry facts for one analyzed module.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionFactTableWire {
    /// Rows keyed by function or method definition, sorted by the module serializer. Missing rows
    /// are absent facts, not implicitly pure functions.
    pub entries: Vec<(DefId, FunctionFactWire)>,
    /// Entry-body facts; `None` when the producer recorded no entry body.
    pub entry: Option<FunctionFactWire>,
}

/// Proof state for an original typed-HIR body, independent of authored role or placement mode.
///
/// Only `Proven` is a positive fact. `Conditional` must not be treated as proven merely because
/// later specialization could discharge its generic condition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EligibilityStatusWire {
    /// The producer proved its supported body subset and closed all dependencies; no reasons.
    Proven,
    /// Generic parameters are the only remaining local uncertainty; reasons are nonempty and
    /// exclusively `EligibilityReasonWire::Generic`, and all dependencies must be proven.
    Conditional,
    /// Shared device-legality checks found an error, retained as a structured reason.
    Rejected,
    /// No complete proof: unsupported forms, missing bodies/analysis, recursion, or dependencies
    /// can leave an otherwise valid host callable in this state.
    Unproven,
}

/// Portable identity and arguments of a device-legality diagnostic, without rendered prose.
///
/// Stored as evidence for an eligibility refusal rather than emitted during decoding. The unit
/// integrity checker requires a nonempty code; it does not resolve the diagnostic catalog entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EligibilityDiagnosticWire {
    /// Diagnostic catalog code copied from the semantic error; must be nonempty.
    pub code: String,
    /// More specific issue key, or `None` when the semantic error supplied no issue.
    pub issue: Option<String>,
    /// Primary source byte span in the analyzed module, not a location in the artifact bytes.
    pub span: radix_lexer::Span,
    /// Owned `(argument name, value)` rows in producer order; empty means no named arguments.
    pub args: Vec<(String, String)>,
}

/// Why an original callable body lacks an unconditional device proof.
///
/// These are retained semantic facts, not codec errors. Definitions use the enclosing module's
/// identity context, except that an explicitly unresolved dependency may have no registry entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum EligibilityReasonWire {
    /// Shared device-legality failure with stable diagnostic identity and named arguments.
    Legality(EligibilityDiagnosticWire),
    /// Declaration has no body, including bodyless interface methods.
    MissingBody,
    /// Definition was synthesized after the original typed-body proof and inherits no proof.
    MissingAnalysis,
    /// Direct callee has no local proof row. The same identity must appear in `dependencies`;
    /// it may deliberately be absent from the artifact's definition registry.
    UnresolvedDependency(DefId),
    /// Generic parameters prevent an unconditional proof before specialization.
    Generic,
    /// Source byte span of a signature or body form outside the producer's supported proof subset.
    OutsideSupportedSubset(radix_lexer::Span),
    /// Source byte span of a call for which the producer could not establish a supported target.
    UnknownCall(radix_lexer::Span),
    /// Callable belongs to a direct or mutual call cycle.
    Recursion,
    /// Callee's proof is not unconditional; names an existing definition in the artifact context.
    Dependency(DefId),
}

/// Original typed-body proof and direct dependency inventory for one named callable.
///
/// `Proven` requires empty reasons; every other status requires at least one reason. `Conditional`
/// permits only generic reasons. Proven and conditional rows require proven dependencies and must
/// not lie on a call cycle. The integrity checker enforces these record/graph constraints but does
/// not repeat the body proof or rebuild the call graph from HIR. The semantic producer must retain
/// every direct edge, even in bodies outside its supported subset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionEligibilityWire {
    /// Producer's proof state, not a backend availability or execution-permission flag.
    pub status: EligibilityStatusWire,
    /// Refusal or missing-proof evidence in producer order; empty exactly for a proven row.
    pub reasons: Vec<EligibilityReasonWire>,
    /// Complete direct callee identities, sorted and deduplicated by the semantic producer. Empty
    /// means no recorded direct edges, not an implicit proof. An absent callee row requires a
    /// matching `UnresolvedDependency` reason.
    pub dependencies: Vec<DefId>,
}

/// Original typed-HIR eligibility facts for named callables in one root module.
///
/// The serializer sorts rows by definition. Decode rejects duplicate keys and requires a row for
/// every top-level function, struct method, and interface method, including bodyless declarations.
/// Synthesized callables without an original proof carry `Unproven` / `MissingAnalysis`; absent
/// facts never confer eligibility. This is separate from per-target kernel requirements and is not
/// persisted in the reduced `ProviderUnitWire` carrier.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelEligibilityWire {
    /// Definition-keyed rows using the artifact's identity context. An empty/default table is
    /// accepted only if the root HIR contains none of the required named callables.
    pub functions: Vec<(DefId, FunctionEligibilityWire)>,
}

// Resolved uses carry neutral identities rather than live resolver indexes. The module serializer
// and loader map these rows to the semantic index in `radix-semantic/src/resolved_use.rs`.

/// Local definition key or portable nonlocal identity used to group resolved uses.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResolvedUseKeyWire {
    /// Definition in the enclosing artifact's local identity namespace.
    Local(DefId),
    /// Portable qualified-name string for a nonlocal identity, not a numeric definition ID.
    Portable(String),
}

/// Syntactic role of a resolved-use site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ResolvedUseKindWire {
    /// Value-path reference.
    Path,
    /// Direct function-call reference.
    Call,
    /// Method-call reference.
    MethodCall,
    /// Type-position reference.
    TypeRef,
    /// Import binding declaration, not itself evidence the import was used.
    ImportBinding,
}

/// One resolved use with its enclosing and unit-local identities.
///
/// The loader rebuilds lookup indexes from these rows rather than resolving imports again.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedUseWire {
    /// Identity used to group the referenced target.
    pub key: ResolvedUseKeyWire,
    /// Role of this use site.
    pub kind: ResolvedUseKindWire,
    /// Enclosing function/method definition, or `None` for entry-body and declaration-level uses.
    pub enclosing: Option<DefId>,
    /// Unit-local target definition, or `None` when none was recorded, including import bindings.
    /// Keeping it separate from a portable key prevents rebuilding the local-use index as though
    /// every import binding were used.
    pub local: Option<DefId>,
}

/// Portable GPU builtin assigned to a declaring definition.
///
/// These are coordinate/value identities, not a claim that any device backend is compiled in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GpuBuiltinWire {
    /// Global invocation coordinate along the x axis.
    GlobalInvocationX,
    /// Global invocation coordinate along the y axis.
    GlobalInvocationY,
    /// Global invocation coordinate along the z axis.
    GlobalInvocationZ,
    /// Full global invocation coordinate vector.
    GlobalInvocationId,
    /// Workgroup coordinate along the x axis.
    WorkgroupIdX,
    /// Workgroup coordinate along the y axis.
    WorkgroupIdY,
    /// Workgroup coordinate along the z axis.
    WorkgroupIdZ,
    /// Full workgroup coordinate vector.
    WorkgroupId,
    /// Invocation coordinate within its workgroup along the x axis.
    LocalInvocationIdX,
    /// Invocation coordinate within its workgroup along the y axis.
    LocalInvocationIdY,
    /// Invocation coordinate within its workgroup along the z axis.
    LocalInvocationIdZ,
    /// Full invocation coordinate vector within its workgroup.
    LocalInvocationId,
    /// Workgroup extent along the x axis.
    WorkgroupSizeX,
    /// Workgroup extent along the y axis.
    WorkgroupSizeY,
    /// Workgroup extent along the z axis.
    WorkgroupSizeZ,
}

/// Origin of a returned borrow, reduced from flow-sensitive analysis.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReturnedBorrowWire {
    /// Return value is not a borrow; this is a settled result, not a missing analysis marker.
    None,
    /// Borrow originates in the identified parameter definition.
    Parameter(DefId),
    /// Borrow may originate in any of these parameter definitions.
    Parameters(Vec<DefId>),
    /// Borrow originates in another existing definition.
    Definition(DefId),
    /// Borrow originates in the implicit receiver's owner.
    Receiver(DefId),
    /// Borrow may originate in the receiver or the listed parameters.
    ReceiverAndParameters {
        receiver: DefId,
        parameters: Vec<DefId>,
    },
}

/// Required outlives relation between existing boundary definitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RegionRelationshipWire {
    /// Definition whose validity must outlive `to`.
    pub from: DefId,
    /// Definition requiring the longer-lived source.
    pub to: DefId,
}

/// Durable last-use fact without the analysis control-flow graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LastUseWire {
    /// Borrow binding to which the region analysis attributed this fact.
    pub borrower: DefId,
    /// Last-use HIR identity in the enclosing module, not a CFG location.
    pub site: radix_hir::HirId,
}

/// Reduced borrow provenance for one body-bearing function or method.
///
/// Only boundary relationships and HIR last uses are persisted; analysis CFGs and temporary region
/// layouts stay outside the format.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FunctionProvenanceWire {
    /// Function or method definition whose body was analyzed.
    pub function: DefId,
    /// Settled return provenance, including the non-borrow case.
    pub returned_borrow: ReturnedBorrowWire,
    /// Outlives requirements in semantic authority order; empty means no recorded requirements.
    pub required_regions: Vec<RegionRelationshipWire>,
    /// Last use per borrow binding in producer order; empty means no recorded borrow last uses.
    pub last_uses: Vec<LastUseWire>,
}

/// Durable provenance summaries for a single analyzed module.
#[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FunctionProvenanceTableWire {
    /// One row per analyzed body-bearing function/method; empty means no summaries are carried.
    pub functions: Vec<FunctionProvenanceWire>,
}

/// Exact unit-artifact schema version accepted by this build.
///
/// Both older and newer versions fail closed with `HirArtifactError::UnsupportedSchemaVersion`;
/// no compatibility decoder migrates them. The text header carries the version and
/// `crate::wire_shape_hash()`; both are checked before interpreting the payload.
/// The bundle manifest has its own independent version in `crate::package`.
///
/// Breaking changes include fields or enum variants anywhere in the directly serialized HIR,
/// presentation, type/index snapshot, or persisted side tables, not just this module's records.
/// Such changes require a version increment. The derived shape hash is an additional guard for
/// reflected structural changes, not a substitute for versioning or an artifact-content checksum.
///
/// The current schema carries original typed-body eligibility facts for local named callables,
/// imported authored device contracts with their body channels, closed scalar-f32 source proof
/// contracts for imported ordinary callables, test-hook presentation facts alongside their
/// hook-expanded semantic test bodies, word-origin division routes per binary site, affine
/// range bounds, the renamed await HIR variants `Await` and `ReturnAwait`, implied-start range semantics
/// carried by the `Intervallum` node, and family predicate HIR patterns (`Record`/`Tensor`, optional binding
/// and resolved member), float, fixed-width signed/unsigned integer and raw-bits generic
/// constraints, lockstep reduction sources and binders, synthetic walk-coordinate bindings,
/// exported AIR-lane callable markers, and the `thread lane` directive carried as data (an
/// `Itera` lane-domain id, a `Reduction` bool, and no `Scan` field) instead of a binder pair,
/// the ranged kernel numeric policy split out from the unbounded saturating word,
/// compile-time `<via V>` policy generic parameters and applied policy arguments, and
/// type-only `HirConversionTarget` after retiring interval clamping on `↦`, and
/// first-class complex floating-point types (`Type::Complex`, `cf32`/`cf64`), and
/// the ordered reduction prelude with its distinct raw-element binding, and
/// the presentation witness pinning each nonempty prelude's ordered `Local` statements,
/// dedicated widthless `HirLiteral::Infinity` and `HirLiteral::NaN` variants, and
/// grouped `HirPresentation` sub-tables with typed expression/def mark enums,
/// `HirEntryPresentation`, `HirDiscardAwait`, and resolved scoped policy domains on
/// generic parameters, parameterized sort directions and reduction operators, and
/// English names for the syntax enums embedded in HIR declarations and imports,
/// including numeric JSON literal variants, authored readonly callable qualifiers,
/// the authored thread mode alongside each loop domain, interface associated size
/// rows (`HirInterface::sizes`) with row identities and annotations, the shader-contract
/// roles carried by file interfaces and selective import bindings,
/// `Type::SymbolicSigned`/`Type::SymbolicUnsigned` plus `Primitive::Signed`/`Primitive::Unsigned`,
/// the `GenericPolicyArg::Infer` `via _` policy inference hole,
/// loop-head converted-binder presentation witnesses, compile-time
/// `PolicyDispatch`/`PolicyTest` HIR expression variants, internal
/// `HirExpressionKind::ShapedCompare`, capture-free-by-default callable
/// `is_capturing` fields (`prior work`), generic `TokenKind::RetiredGlyph`,
/// authored allocation-free callable `is_static` fields (`prior work`),
/// parameterized `bits[W]` (`BitsWidth::Width`, `Type::SymbolicBits`,
/// and additive `IndexExpr::Add`/`Subtract`), per-binder raw-element bindings
/// on lockstep reductions (`HirReductionLockstep::raw_binding`, `prior work`),
/// parameterized fixed-point decimals (`NumericWidth::DecimalBits`,
/// `Primitive::Decimal`, `Type::SymbolicDecimal`,
/// `HirTypeParamConstraint::Decimal`, `prior work`), wide static integer/bits widths
/// up to 65535 (`u16` payloads on `NumericWidth::SignedBits`,
/// `NumericWidth::UnsignedBits`, `BitsWidth::Width`, `prior work`),
/// construction-field `=` marks, and unification of `words[N]` with `bits[32 * N]`
/// (removing `Type::Words`, adding `IndexExpr::Scale` and
/// `TypeFormLevel::WORDS_SHORT`/`WORDS_LONG`, `prior work`), and block discipline flags,
/// and `KernelRequirementWire::carried_intermediates` re-keyed from source spans
/// to expression `HirId`s, the unpromoted-payload flag on `HirAnnotation`,
/// and `ResolvedGenericCall::call_id` identifying the checked call expression
/// beside `call_span`, presentation-independent discard initializer identities,
/// the pure-static eligibility proof, yield-await and arrow-await presentation marks,
/// the `MapFields` expression kind, multiple returned-borrow parameter origins,
/// authored over-128-bit integer provenance in type snapshots, range step facts, and
/// settled callable discipline and authored wide-integer provenance, and carried provider lane
/// and kernel eligibility facts, and generic conversion policy verdicts.
/// Version 150 adds returned-borrow receiver origins.
/// Version 151 adds distinct shaped conversion and assignment expressions with glyph spans.
/// Version 152 adds the authored closure `then` presentation mark.
/// Version 153 adds associated-size supply presentation marks.
/// Version 154 adds the lockstep walk's thread-lane directive.
// Version 155 carries the authored collective thread directive on reductions and scans.
/// Version 156 adds the parenthesized-call presentation mark.
/// Version 157 carries witness-dependent local constant facts for the unit and its providers.
/// Version 158 adds `MatchDefault` mark and `IntLiteralText` presentation payload.
/// Version 159 adds `HirLiteral::IntText` so pattern integer spellings survive lowering.
/// Version 160 carries the authored math-atom provenance of a decimal literal (`math-atom`).
/// Version 161 carries the dedicated rational type in the type table.
/// Version 162 removes the standalone while expression.
/// Version 163 removes HirExpressionKind::Loop and the Do*Loop breakable markers.
/// Version 164 adds is_async and hook_bodies to the sexp test node.
/// Version 165 removes the legacy output expression.
/// Version 166 adds `RouteText` presentation payload for authored route aliases.
/// Version 167 records contextual countdown direction on ranges.
/// Version 168 adds `proven_slices`, `proven_ats`, and `suffix_slices` to `ShapeObligationTableWire`
/// and retires `Primitive::Char`.
/// Version 169 adds `is_arena` to `HirFunction` flags in the FHIR sexp wire format.
/// Version 170 serializes space declarations, space expressions, `PointConstruct`, and `Type::Space` / `Type::Point`.
/// Version 172 carries space map positional bindings and the checked traversal marker.
/// Version 173 adds `HirTypeFormArg::Space` to preserve authored inline space refinements in point type annotations.
/// Version 174 adds finite function-space syntax nodes.
/// Version 175 adds semantic mapping space references.
/// Version 176 adds the `DeprecatedDebugOutput` presentation mark.
/// Version 177 adds `SpaceSpecialize` loop source expressions.
/// Version 178 adds ordered finite relation expressions and space references.
/// Version 179 adds domain-indexed field types and their authored presentation.
/// Version 180 adds space family parameters and value applications.
/// Version 181 adds dependent sum and product space binders.
/// Version 182 adds reverse membership binary operators (`Contains` / `NotContains`).
/// Version 183 adds triangle-keyed sort expressions (`SortKeys`) with trailing observation ranges.
/// Version 184 adds labeled coordinate witnesses (`HirLabeledCoordinate`) to `HirLoopPresentation`.
/// Version 185 makes `HirLabeledCoordinate::stmt_id` optional for reductions and adds `HirGroupKeyCandidate` (#4946).
pub const SCHEMA_VERSION: u32 = 185;

/// Runtime boundary at which a retained shape equality must be enforced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShapeRelationBoundaryWire {
    /// After evaluating arguments and before entering the callee.
    Call,
    /// At function entry against formal carrier axes.
    FunctionEntry,
    /// Before returning an expression-produced value.
    FunctionReturn,
    /// At a declaration store tying opaque initializer axes to annotated size terms.
    Store,
}

/// Retained runtime equality between two dimension expressions.
///
/// Both sides are `IndexId`s in the enclosing type snapshot's index arena, not concrete extents.
/// Semantic analysis retains equations it could not discharge statically; lowering must preserve
/// their recoverable error route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShapeRelationWire {
    /// Left dimension-expression identity.
    pub left: IndexId,
    /// Right dimension-expression identity.
    pub right: IndexId,
    /// Source byte span that introduced the equality.
    pub span: Span,
    /// Point at which the equality is checked.
    pub boundary: ShapeRelationBoundaryWire,
}

/// Runtime equalities attached to one call expression.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShapeCallObligationsWire {
    /// Call expression's HIR identity in the enclosing module.
    pub call: radix_hir::HirId,
    /// Equalities checked before entering the callee; empty means no equations in this row.
    pub relations: Vec<ShapeRelationWire>,
}

/// Compiler-recognized contract identities that cannot be re-derived from local HIR alone.
///
/// Imported ordering, closing, and sinking contracts need these roles after loading so consumers do
/// not mistake them for ordinary user contracts.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContractRolesWire {
    /// Ordering contract definition, or `None` if no identity was recorded.
    pub ordering: Option<DefId>,
    /// Sorted selective-import bindings naming the ordering contract; empty means none.
    pub ordering_bindings: Vec<DefId>,
    /// Closing contract definition, or `None` if no identity was recorded.
    pub closing: Option<DefId>,
    /// Sinking contract definition, or `None` if no identity was recorded.
    pub sinking: Option<DefId>,
    /// Sorted selective-import bindings naming the sinking contract; empty means none.
    pub sinking_bindings: Vec<DefId>,
}

/// Runtime equalities retained for a declaration store.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShapeStoreObligationsWire {
    /// Initializer HIR identity used as the store-obligation key.
    pub initializer: radix_hir::HirId,
    /// Equalities pinning initializer axes to the annotation; empty means no equations in this row.
    pub relations: Vec<ShapeRelationWire>,
}

/// Runtime entry/return equalities retained for one function boundary.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShapeFunctionObligationsWire {
    /// Owning function definition.
    pub function: DefId,
    /// Entry and return equations, distinguished by each relation's boundary; empty means none.
    pub relations: Vec<ShapeRelationWire>,
}

/// Runtime source for a generic size parameter, separate from its specialization key.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeSizeBindingWire {
    /// Zero-based ordinal in the complete generic descriptor list, including both type and size
    /// parameters.
    pub parameter: u32,
    /// Runtime-origin dimension expression in the enclosing type snapshot's index arena.
    pub witness: IndexId,
    /// Source byte span of the declaration or call supplying the witness.
    pub span: Span,
}

/// Runtime generic-size witnesses for one invocation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CallSizeBindingsWire {
    /// Call expression's HIR identity.
    pub call: radix_hir::HirId,
    /// Descriptor-to-witness rows; empty means no runtime size bindings at this call.
    pub bindings: Vec<RuntimeSizeBindingWire>,
}

/// Function-generic size values witnessed by formal carrier axes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionSizeBindingsWire {
    /// Owning function definition.
    pub function: DefId,
    /// Descriptor-to-formal-witness rows; empty means no runtime formal size bindings.
    pub bindings: Vec<RuntimeSizeBindingWire>,
}

/// Portable runtime shape obligations and statically proven index accesses.
///
/// The module serializer sorts site-keyed rows and proven IDs; nested relation/binding vectors
/// retain semantic order. Empty vectors mean no facts of that family. Consumers must not infer a
/// new bounds proof for an access absent from `proven_indexes`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShapeObligationTableWire {
    /// Call-boundary equalities keyed by call HIR identity.
    pub calls: Vec<ShapeCallObligationsWire>,
    /// Runtime size witnesses keyed by call HIR identity.
    pub call_size_bindings: Vec<CallSizeBindingsWire>,
    /// Entry/return equalities keyed by function definition.
    pub functions: Vec<ShapeFunctionObligationsWire>,
    /// Declaration-store equalities keyed by initializer HIR identity.
    pub stores: Vec<ShapeStoreObligationsWire>,
    /// Formal-carrier size witnesses keyed by function definition.
    pub function_size_bindings: Vec<FunctionSizeBindingsWire>,
    /// Sorted index-expression HIR IDs whose components analysis proved in bounds. Unlisted
    /// accesses retain runtime bounds checking.
    pub proven_indexes: Vec<radix_hir::HirId>,
    /// Sorted `sectio`/`slice` call HIR IDs whose bounds analysis proved in range.
    #[serde(default)]
    pub proven_slices: Vec<radix_hir::HirId>,
    /// Sorted `apud`/`at` call HIR IDs whose index analysis proved in range.
    #[serde(default)]
    pub proven_ats: Vec<radix_hir::HirId>,
    /// Sorted text `sectio`/`slice` call HIR IDs whose end argument is `s.length()`.
    #[serde(default)]
    pub suffix_slices: Vec<radix_hir::HirId>,
}

/// Device target identity in a persisted semantic admission report.
///
/// A row names a target; it does not guarantee a compiled-in emitter or an executable product
/// route.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KernelTargetWire {
    /// AMD device target.
    MirAmd,
    /// Metal device target.
    MirMetal,
}

/// Numeric family of a kernel carrier-width requirement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KernelPrimitiveWire {
    /// Integer family.
    Numerus,
    /// Floating-point family.
    Fractus,
}

/// Store policy attached to a kernel numeric carrier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KernelNumericPolicyWire {
    /// Exact/trapping cell whose store checks the destination range.
    Exact,
    /// Modular word reduced at the store.
    Wrapping,
    /// Word clamped to the carrier bounds at the store; recording it does not establish device
    /// lowering support.
    Saturating,
    /// A bounded ranged integer (`saturating<i32, lo ‥ hi>`) clamped to its declared range at
    /// the store; its lane lowering exists and targets admit it wherever they carry the width.
    SaturatingRanged,
    /// Floating-point cell with an explicit rounding policy.
    PolicyFloat,
}

/// Numeric carrier and store policy needed by a kernel signature or body.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelWidthRequirementWire {
    /// Source byte span of the parameter, local, expression, or synthesized binder requiring the
    /// carrier.
    pub span: Span,
    /// Integer or floating-point value family.
    pub primitive: KernelPrimitiveWire,
    /// Carrier width, including signedness/format as encoded by `NumericWidth`.
    pub width: NumericWidth,
    /// Store behavior for values landing in the carrier.
    pub policy: KernelNumericPolicyWire,
}

/// Symbolic exact-integer endpoint of a kernel value range.
///
/// Shape references use the enclosing artifact's index arena. Parameter terms only make sense when
/// a launch supplies that kernel argument; this enum records expressions rather than evaluating
/// them. Integrity checks bound shape indices but do not check parameter-definition terms,
/// endpoint ordering, or arithmetic domains such as a nonzero divisor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum KernelRangeExprWire {
    /// Exact signed integer known during analysis.
    Constant(i128),
    /// Tensor axis extent supplied at launch, identified by its index-arena entry.
    Shape(IndexId),
    /// Sum of the two endpoints.
    Add(Box<Self>, Box<Self>),
    /// First endpoint minus the second.
    Subtract(Box<Self>, Box<Self>),
    /// Product of the two endpoints.
    Multiply(Box<Self>, Box<Self>),
    /// Floor quotient of the first endpoint by the second, matching language division.
    FloorDivide(Box<Self>, Box<Self>),
    /// Smaller of the two endpoints.
    Minimum(Box<Self>, Box<Self>),
    /// Larger of the two endpoints.
    Maximum(Box<Self>, Box<Self>),
    /// Kernel parameter value supplied at launch, identified by its definition.
    Parameter(DefId),
}

/// Inclusive lower and upper exact-value bounds, possibly symbolic.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelValueRangeWire {
    /// Inclusive lower-bound expression.
    pub minimum: KernelRangeExprWire,
    /// Inclusive upper-bound expression.
    pub maximum: KernelRangeExprWire,
}

/// Launch-time condition requiring an entire symbolic range to fit inclusive bounds.
///
/// The artifact retains the condition; the launcher, not this record or the codec, must enforce it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelExtentConditionWire {
    /// Source byte span of the index, store, shift, or division protected by this condition.
    pub span: Span,
    /// Symbolic value range a launch must bound.
    pub range: KernelValueRangeWire,
    /// Inclusive allowed lower bound.
    pub minimum: i128,
    /// Inclusive allowed upper bound.
    pub maximum: i128,
}

/// Implicit trapping store not statically proven to fit its destination.
///
/// Consumers need a guarded-store route; recording this row does not mean that device lowering is
/// implemented.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelTrappingStoreWire {
    /// Store's source byte span.
    pub span: Span,
    /// Destination cell width.
    pub width: NumericWidth,
}

/// Reason a device admission row refuses a kernel.
///
/// These are retained semantic/capability facts, not already-rendered diagnostics. Only the
/// semantic pass's language-error subset becomes a check-time error; other refusals remain
/// target-specific.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum KernelRequirementFailureWire {
    /// Kernel or a transitive kernel callee participates in a call cycle.
    RecursiveCall,
    /// A transitive callee is refused on this target or has no target row.
    CalleeNotAdmitted {
        /// Refused callee's definition.
        callee: DefId,
    },
    /// Target cannot carry a required integer width or integer-like lane.
    UnsupportedIntegerWidth {
        /// Source byte span of the operation or requirement causing this refusal.
        span: Span,
        /// Required carrier or destination width that the target cannot satisfy here.
        width: NumericWidth,
    },
    /// Target cannot carry a required floating-point width.
    UnsupportedFloatWidth {
        /// Source byte span of the operation or requirement causing this refusal.
        span: Span,
        /// Required carrier or destination width that the target cannot satisfy here.
        width: NumericWidth,
    },
    /// An exact intermediate's proven range exceeds the permitted computation carrier.
    IntermediateOutOfRange {
        /// Source byte span of the operation or requirement causing this refusal.
        span: Span,
        /// Proven range responsible for the refusal.
        range: KernelValueRangeWire,
    },
    /// Stored value is proven outside its destination cell's range.
    StoreOutOfRange {
        /// Source byte span of the operation or requirement causing this refusal.
        span: Span,
        /// Proven range responsible for the refusal.
        range: KernelValueRangeWire,
    },
    /// Range has neither a proof/refutation nor symbolic inputs a launch can check.
    UnsupportedIntegerRange {
        /// Source byte span of the operation or requirement causing this refusal.
        span: Span,
    },
    /// Divisor may be zero and no launch condition excludes it.
    DivideByZeroPossible {
        /// Source byte span of the operation or requirement causing this refusal.
        span: Span,
    },
    /// Shift count may be negative.
    NegativeShiftCountPossible {
        /// Source byte span of the operation or requirement causing this refusal.
        span: Span,
    },
    /// Generic edge-policy callback remains unresolved until specialization.
    TensorEdgePolicyDeferred {
        /// Source byte span of the operation or requirement causing this refusal.
        span: Span,
    },
    /// Required checked-store lowering is unavailable on this target.
    CheckedStoreLoweringUnsupported {
        /// Source byte span of the checked store.
        span: Span,
        /// Destination cell width.
        width: NumericWidth,
    },
    /// Required saturating store lowering is unavailable.
    SaturatingLoweringDeferred {
        /// Source byte span of the operation or requirement causing this refusal.
        span: Span,
        /// Required carrier or destination width that the target cannot satisfy here.
        width: NumericWidth,
    },
}

/// Admission result and supporting requirements for one kernel on one target.
///
/// The semantic producer maintains `admitted == failures.is_empty()`. The wire carrier does not
/// recompute admission, and a positive row does not prove backend availability or launch success.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelTargetRequirementWire {
    /// Device target this row describes.
    pub target: KernelTargetWire,
    /// Whether the semantic report admits the body for this target.
    pub admitted: bool,
    /// Whether the kernel or a transitive kernel callee is on a call cycle.
    pub recursive: bool,
    /// Direct and transitive kernel callees; empty means no recorded kernel callees.
    pub callees: Vec<DefId>,
    /// Carrier/store-policy requirements; empty means none were recorded.
    pub widths: Vec<KernelWidthRequirementWire>,
    /// Launch-time conditions that must hold for the recorded proofs; empty means none.
    pub extent_conditions: Vec<KernelExtentConditionWire>,
    /// Unproven stores requiring guarded lowering; empty means none.
    pub trapping_stores: Vec<KernelTrappingStoreWire>,
    /// Refusal reasons; empty is admission under the producer's report invariant.
    pub failures: Vec<KernelRequirementFailureWire>,
}

/// Per-target admission facts for one kernel definition.
///
/// Kernel tier is deliberately absent; the module loader recovers declared tiers from HIR
/// annotations.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelRequirementWire {
    /// Kernel function or method definition in the enclosing module.
    pub def_id: DefId,
    /// Resolved source name stored as text rather than a symbol.
    pub name: String,
    /// Device-target reports in semantic producer order; not a list of available backends.
    pub target_reports: Vec<KernelTargetRequirementWire>,
    /// Integer intermediates device lowering carries in 64 bits, by expression
    /// `HirId`; empty in artifacts written before the field existed.
    #[serde(default)]
    pub carried_intermediates: Vec<radix_hir::HirId>,
}

/// Persisted kernel admission reports for one analyzed module.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KernelRequirementsWire {
    /// Kernel rows in producer order; empty means no kernel reports are carried.
    pub kernels: Vec<KernelRequirementWire>,
}

/// Statically selected edge policy or a generic policy awaiting specialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResolvedTensorEdgePolicyWire {
    /// Compiler-owned shape-aware policy selector.
    Builtin(BuiltinTensorEdgePolicy),
    /// Validated ordinary methods on a custom zero-field policy class.
    Custom {
        /// Custom policy definition.
        policy_def: DefId,
        /// Validated remapping callback definition.
        remap: DefId,
        /// Optional validated value-transform callback; `None` when the policy has none.
        transform: Option<DefId>,
    },
    /// Generic policy whose concrete dispatch is not yet known; consumers must resolve it at
    /// specialization.
    Deferred {
        /// Formal policy type in the enclosing artifact's type arena.
        policy_type: TypeId,
    },
}

/// Original tensor shape and exact displacement expression for a shifted view.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorShiftContextWire {
    /// Pre-shift shape in the enclosing artifact's index arena.
    pub source_shape: IndexId,
    /// HIR identity of the offset-list expression supplied to the shift operation.
    pub shift_expression: radix_hir::HirId,
}

/// Resolved dispatch attached to one outer edge-policy call.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorEdgePolicyCallWire {
    /// Outer `limes` call's HIR identity.
    pub call: radix_hir::HirId,
    /// Selected builtin/custom policy or deferred generic selector.
    pub policy: ResolvedTensorEdgePolicyWire,
}

/// Generic function obligation to forward a statically ranked edge-policy provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorEdgePolicyRequirementWire {
    /// Formal or concrete policy type in this artifact's type arena.
    pub policy_type: TypeId,
    /// Tensor element type accepted by the operation.
    pub element_type: TypeId,
    /// Statically known tensor rank, not an extent or runtime dimension value.
    pub rank: usize,
}

/// Generic provider obligations associated with one function.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorEdgePolicyFunctionRequirementsWire {
    /// Owning function definition.
    pub function: DefId,
    /// Independent policy/element/rank obligations; empty means none in this row.
    pub requirements: Vec<TensorEdgePolicyRequirementWire>,
}

/// Concrete validated provider dispatch available to downstream consumers.
///
/// The root-artifact integrity validator rejects a deferred policy in this concrete catalog and
/// duplicate `(policy_type, element_type, rank)` identities. The reduced provider-carriage walk
/// checks references but does not apply those catalog-consistency rules; producers must still
/// supply concrete, unique entries there.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorEdgePolicyProviderImplWire {
    /// Concrete policy type, including applied generic arguments.
    pub policy_type: TypeId,
    /// Element type accepted by the checked callbacks.
    pub element_type: TypeId,
    /// Statically known tensor rank.
    pub rank: usize,
    /// Resolved builtin/custom policy and its validated callback identities; must not be deferred.
    pub policy: ResolvedTensorEdgePolicyWire,
}

/// Declared enum discriminant order retained for one ordering comparison.
///
/// The key is the left operand's HIR identity, not the comparison node. Keeping declaration-order
/// `(variant, discriminant)` rows lets lowering use the analyzed ordering rather than raw variant
/// position.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrdoOrderComparisonWire {
    /// Left-operand HIR identity of the comparison.
    pub lhs: radix_hir::HirId,
    /// One `(variant definition, declared discriminant)` pair per member, in declaration order.
    pub rows: Vec<(DefId, i64)>,
}

/// Portable resolved edge-policy facts, shifted-view provenance, and enum ordering rows.
///
/// The module serializer sorts map/set-derived rows by their site/definition keys. Nested
/// obligations and declaration-order discriminants retain semantic order; `encode` does not sort
/// caller-supplied vectors. Empty vectors mean no recorded facts in that category.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorEdgePolicyTableWire {
    /// Dispatch selectors keyed by outer `limes` call identity.
    pub calls: Vec<TensorEdgePolicyCallWire>,
    /// Expression identities whose physical carrier still has an unresolved shift.
    pub shifted_expressions: Vec<radix_hir::HirId>,
    /// Shift provenance keyed by expression identity.
    pub shifted_view_expressions: Vec<(radix_hir::HirId, TensorShiftContextWire)>,
    /// Local definitions carrying unresolved shifted views.
    pub shifted_bindings: Vec<DefId>,
    /// Shift provenance retained by local definitions.
    pub shifted_view_bindings: Vec<(DefId, TensorShiftContextWire)>,
    /// Pre-shift shape and offset expression keyed by checked `limes` call identity.
    pub limes_contexts: Vec<(radix_hir::HirId, TensorShiftContextWire)>,
    /// Generic provider obligations keyed by function definition.
    pub function_requirements: Vec<TensorEdgePolicyFunctionRequirementsWire>,
    /// Validated concrete provider catalog in semantic producer order.
    pub provider_impls: Vec<TensorEdgePolicyProviderImplWire>,
    /// Enum ordering rows per comparison site, sorted by left-operand HIR identity.
    pub ordo_order: Vec<OrdoOrderComparisonWire>,
    /// Word division/remainder routes per binary expression, sorted by expression identity.
    pub word_routes: Vec<WordRouteWire>,
}

/// A typed binary site's modular-word origin and width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WordRouteWire {
    /// Enclosing `/` or `%` expression identity.
    pub site: radix_hir::HirId,
    /// Policy and width selected from the typed operands.
    pub route: radix_hir::WordRouteFact,
}

/// First authored wide integer, or `None` inside the record when all wide widths are inferred.
/// Absence of the entire record leaves provenance unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuthoredWideIntWire {
    /// First authored wide width, if any, in this unit's type arena.
    pub first: Option<NumericWidth>,
}

/// Analyzed provider module carried with an importing artifact for source emission.
///
/// Each provider owns a separate HIR, interner, type snapshot, and resolver namespace. Never
/// interpret its numeric IDs in the root artifact's arenas. Only the emission-facing subset below
/// is persisted: presentation, diagnostics, and full root-unit metadata are absent. Nested imports
/// are carried recursively rather than rediscovered from disk. Decode checks each provider with
/// its own arena lengths and node/definition inventories, but the reduced edge-policy walk omits
/// several root-table uniqueness and partner-row checks. It does not rerun provider analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ProviderUnitWire {
    /// Provider's analyzed HIR module.
    pub hir: radix_hir::HirModule,

    /// Provider's matching type/index arena snapshot.
    pub types: TypeTableSnapshot,

    /// Wide-integer provenance owned by this type arena.
    pub authored_wide_int: Option<AuthoredWideIntWire>,

    /// Provider's checked generic binding vectors, restored to its reconstructed type table.
    pub resolved_generic_calls: Vec<ResolvedGenericCall>,

    /// Allowed policy bits keyed by surviving conversion expressions, in HirId order.
    pub conversion_policy_verdicts: Vec<(radix_hir::HirId, u16)>,

    /// Ordered provider string table; position is the provider-local symbol value.
    pub interner: Vec<String>,

    /// Provider's import interfaces and conversion rows in its own arenas.
    pub resolver: ResolverSnapshot,

    /// Compiler-owned conversation constructor in the provider arena.
    #[serde(default)]
    pub conversation_constructor: Option<DefId>,

    /// Provider's policy and shifted-view facts from the same analysis snapshot.
    pub tensor_edge_policies: TensorEdgePolicyTableWire,

    /// Provider lane requests and backward facts.
    pub radix_lanes: Vec<RadixLaneEntryWire>,

    /// Provider helper proofs from semantic analysis.
    pub kernel_eligibility: KernelEligibilityWire,

    /// Provider's runtime shape guards and proven-index facts from the same snapshot.
    pub shape_obligations: ShapeObligationTableWire,

    /// Provider's own import-path-to-carried-module map; empty means no nested carried imports.
    pub nested: BTreeMap<String, ProviderCarriageEntryWire>,

    /// Marked local constants the provider's own analysis admitted, so a
    /// specialization inside the provider re-checks its width-dependent locals
    /// with the instance's witness. Each fact names initialized locals of one
    /// function in the provider's own arenas; an empty vector records no facts.
    pub local_constant_facts: Vec<LocalConstantFactWire>,
}

/// Admission fact for one local in a witness-dependent constant closure.
///
/// Identities belong to the owning unit: `owner` is the template function,
/// `local` the marked binding, and
/// `dependencies` the marked locals of the same owner its initializer reads.
/// `deferred` marks an initializer that waits for a concrete width witness.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LocalConstantFactWire {
    /// Enclosing function definition.
    pub owner: DefId,
    /// The marked local.
    pub local: DefId,
    /// Marked locals of the same owner read directly by the initializer.
    pub dependencies: Vec<DefId>,
    /// Whether the initializer waits for a concrete width witness.
    pub deferred: bool,
}

/// Successful provider snapshot or retained failure, keyed externally by import-path spelling.
///
/// A failure is data so loading cannot turn a known provider analysis/discovery failure into a
/// misleading missing-provider fallback.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ProviderCarriageEntryWire {
    /// Analyzed provider with its own arenas. Boxing keeps the enum compact; serde encodes the
    /// boxed value transparently.
    Unit(Box<ProviderUnitWire>),
    /// Provider discovery or analysis failed; emission must preserve the refusal rather than
    /// silently dropping this import.
    Failed {
        /// Failure explanation retained for the downstream emission error.
        message: String,
    },
}

/// Program-display words from the analyzed module's code locale.
///
/// These are runtime value spellings, not diagnostic-locale selection. Persisting them prevents a
/// loaded module from silently reverting to default-language boolean, null, or tuple output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DisplayTokensWire {
    /// Word printed for a true boolean.
    pub true_: String,
    /// Word printed for a false boolean.
    pub false_: String,
    /// Word printed for the null value.
    pub none: String,
    /// Head word printed for a tuple.
    pub tuple: String,
}

/// Serializable snapshot of the persisted facts for one analyzed compilation module.
///
/// `radix-module/src/hir/serialize.rs` assembles this from coherent analyzed state and normalizes
/// presentation witnesses. `radix-module/src/hir/artifact.rs` reconstructs live arenas and derived
/// lookup state after decoding. This public struct is not a validation token: direct construction
/// or serde deserialization can supply inconsistent data. Use `crate::decode_sexp` for unit
/// format/integrity checks before reconstruction.
///
/// HIR, presentation, type/index arenas, resolver symbols, and side tables must belong to the same
/// analysis snapshot. Root IDs are module-local, not package-global; carried providers have their
/// own arenas. Empty fact vectors record no facts, not a request to reanalyze source. Diagnostics,
/// live caches, graphics-source facts, and some derived driver metadata are not persisted; a round
/// trip is not a clone of all analysis internals. Empty eligibility facts are valid only for a root
/// without named callables, as specified by `KernelEligibilityWire`. No source is read or executed
/// here.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HirArtifact {
    /// Exact unit version, required to equal `SCHEMA_VERSION`. First positional wire field;
    /// `encode` does not set it.
    pub schema_version: u32,

    /// Required `crate::wire_shape_hash()` value. Second positional wire field, checked before
    /// payload decoding; not an artifact-content checksum.
    pub shape_hash: u64,

    /// Caller-supplied content digest and project-relative source path, not verified against files
    /// by the unit codec.
    pub source_identity: SourceIdentity,

    /// Driver producer policy and reader fingerprint; empty means unknown.
    /// This is a producer assertion, not artifact authentication or source equivalence.
    pub portable_policy: String,

    /// Analyzed module tree, serialized directly with its semantic identities.
    pub hir: radix_hir::HirModule,

    /// Trivia, authored-form witnesses, and structural anchors for exactly this HIR tree; not
    /// interchangeable with another module's sidecar.
    pub presentation: radix_hir::HirPresentation,

    /// Normalized CLI surface, or `None` when the module has no recorded CLI program.
    pub cli_program: Option<CliProgramWire>,

    /// Matching type/index arena snapshot; type IDs elsewhere refer into this snapshot.
    pub types: TypeTableSnapshot,

    /// Wide-integer provenance owned by this type arena.
    pub authored_wide_int: Option<AuthoredWideIntWire>,

    /// Complete checked generic binding vectors in call-checking order, restored without rerunning
    /// inference.
    pub resolved_generic_calls: Vec<ResolvedGenericCall>,

    /// Allowed policy bits keyed by surviving conversion expressions, in HirId order.
    pub conversion_policy_verdicts: Vec<(radix_hir::HirId, u16)>,

    /// Function compiler routes and optional backward companions; empty means no explicit lane
    /// metadata.
    pub radix_lanes: Vec<RadixLaneEntryWire>,

    /// Ordered complete string table. Vector position is `Symbol` identity; reordering would
    /// invalidate all symbol references.
    pub interner: Vec<String>,

    /// Import-facing resolver state and conversion registry, without transient scope/lookup caches.
    pub resolver: ResolverSnapshot,

    /// Library import provenance and declaration registry from the same analyzed module.
    pub libraries: radix_hir::LibraryRegistry,

    /// Function/method effects, call edges, captures, and optional entry facts.
    pub function_facts: FunctionFactTableWire,

    /// Authored and settled callable discipline, independent of source presentation.
    pub callable_discipline: Vec<crate::CallableDisciplineWire>,

    /// Resolved-use rows from which the loader rebuilds local and portable lookup indexes.
    pub resolved_uses: Vec<ResolvedUseWire>,

    /// Persisted analysis coherence stamp, not a source hash or globally portable module identity.
    pub analysis_stamp: u64,

    /// Builtin assignments keyed by declaring definition; empty when no assignments were recorded.
    pub gpu_builtins: Vec<(DefId, GpuBuiltinWire)>,

    /// Durable borrow-boundary and last-use summaries, without analysis CFGs.
    pub capability_provenance: FunctionProvenanceTableWire,

    /// Import-path-keyed provider snapshots or failure markers; empty means no provider imports are
    /// carried.
    pub provider_units: BTreeMap<String, ProviderCarriageEntryWire>,

    /// The unit’s own witness-dependent local constant obligations.
    pub local_constant_facts: Vec<LocalConstantFactWire>,

    /// Runtime boundary equations, size witnesses, and proven index accesses from analysis.
    pub shape_obligations: ShapeObligationTableWire,

    /// Compiler-recognized contract identities and selective-import bindings.
    pub contract_roles: ContractRolesWire,

    /// Per-target semantic device admission reports, not proof of executable device support.
    pub kernel_requirements: KernelRequirementsWire,

    /// Mode-independent proof facts for original typed-HIR callables. Required even for bodies
    /// without an authored device role; missing rows cannot be interpreted as positive proofs.
    pub kernel_eligibility: KernelEligibilityWire,

    /// Resolved edge-policy dispatch and generic provider facts, with shifted-view provenance and
    /// enum-order comparison rows.
    pub tensor_edge_policies: TensorEdgePolicyTableWire,

    /// Program-display words from this module's code locale.
    pub display_tokens: DisplayTokensWire,

    /// Compiler-owned conversation constructor definition, or `None` if none was registered.
    /// Authored `sermo<O, R>` may have a bare struct witness after finalization; recording the
    /// exact constructor lets validation permit its authored arguments only for that carrier.
    pub conversation_constructor: Option<DefId>,

    /// Expression identities used as discard binding initializers, independent of presentation.
    pub discard_binding_exprs: Vec<radix_hir::HirId>,

    /// Per-module structured `@ faber deprecated` metadata table.
    #[serde(default)]
    pub deprecations: radix_hir::HirDeprecationTable,
}

#[cfg(test)]
#[path = "artifact_test.rs"]
mod tests;
