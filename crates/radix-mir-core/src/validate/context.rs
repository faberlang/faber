//! Semantic side tables and enum representation selection for MIR validation and consumers.
//!
//! Lowering and package linking supply a coherent type arena, symbols, definition identities,
//! signatures, and field schemas in `MirValidationContext`. MIR nodes retain references into that
//! state rather than copying declarations. Cloning a context copies metadata but shares owned
//! arenas; replacing a type table must preserve existing IDs. These constructors do not validate
//! the program or remap identities: `validate_program` and `ValidatedMir` own that boundary.
//!
//! Enum queries derive representation descriptors from the supplied schemas, layouts, and optional
//! producer-proven scalar domains. Declaration queries preserve raw payload types; direct applied
//! type queries substitute only types already interned in the arena. Returned descriptors own
//! their vectors but retain IDs into this context, not portable or target-specific byte layouts.
//! Missing or unsuitable metadata generally returns `None`, without diagnostics; failed compact
//! encoding probes instead fall back to an explicit tag. Domain claims and schema coherence remain
//! producer obligations. Arena IDs must be valid, and recursive type wrappers must terminate.
//!
//! Constructors derive layouts and queries read metadata in memory: no I/O, tool execution, or MIR
//! execution occurs. Neither construction nor representation selection proves backend support.
//! Aggregate checks live in `aggregate`; layout classification lives in `crate::layout`, and
//! `ValidatedMir` retains the program/context pair for execution consumers after validation.

use super::error::MirFunctionSignature;
use crate::{
    MirClosureEnvironment, MirClosureEnvironmentId, MirExternalFunctionIdentity,
    MirGenericBindings, MirLayoutKind, MirLayoutTable, MirScalarLayout, MirType,
    instantiate_existing_generic_type,
};
use handroll::{FxHashMap, FxHashSet};
use radix_hir::DefId;
use radix_lexer::{Interner, Span, Symbol};
use radix_types::{Primitive, Type, TypeId, TypeTable};

/// One payload field, retaining its variant identity after enum schemas are flattened.
///
/// Names and semantic types belong to the same context as the enum descriptor. This records
/// identity and type, not a byte offset; ordering is defined by the query that returns it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirEnumPayloadField {
    /// Definition of the variant that owns this field, not the parent enum.
    pub variant: DefId,
    /// Field name in the context's symbol namespace.
    pub field: Symbol,
    /// Payload type in the query's context. Declaration queries preserve the schema's layout
    /// annotation; a direct applied-type query substitutes to semantic-only identity.
    pub ty: MirType,
}

/// Producer-supplied restriction on every value of a semantic scalar type.
///
/// Representation selection trusts these facts to reserve otherwise usable scalar values for
/// a unit variant; it does not inspect assignments or insert runtime guards. Producers must
/// establish the restriction before attaching it to a `TypeId`. The claim covers all uses of
/// that exact arena ID, not just one value or one enum field; alias IDs do not inherit it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MirScalarValueDomain {
    /// Inclusive integer range: `min` is the least permitted value and `max` the greatest.
    ///
    /// A same-width sentinel is selected only if `min <= max`, both endpoints fit the payload
    /// layout, and the range leaves at least one representable integer unused. An invalid or
    /// full-width range declines this optimization rather than reporting a validation error.
    /// `min` and `max` describe permitted payload values, not the enum carrier's bounds.
    IntegerRange { min: i128, max: i128 },
    /// Floating-point values exclude NaNs, but may include infinities.
    FloatNonNan,
    /// Floating-point values exclude both NaNs and infinities.
    FloatFinite,
}

/// Enum storage descriptor selected from a context's field and scalar-domain metadata.
///
/// Tags are zero-based positions in `enum_variants`, not definition IDs. Explicit-tag payload
/// vectors follow variant-list order, with each variant's fields sorted by numeric `Symbol`,
/// not declaration order. Niche forms require exactly two variants and one total payload field;
/// the other variant is the unit case. Selection tries unit tags, pointer, boolean, integer,
/// float, a common-type tagged union, then a tagged product, in that order. Failure to find a
/// compact encoding does not reject an otherwise usable schema. The descriptor does not itself
/// allocate storage, assign payload offsets, or establish support in any execution engine.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MirEnumRepresentation {
    /// All variants are payload-free; the tag alone identifies the value.
    UnitTags {
        /// Smallest unsigned scalar layout that can hold the largest tag.
        tag_layout: MirScalarLayout,
        /// Variant definitions in tag order.
        variants: Vec<DefId>,
    },
    /// A payload with opaque-handle layout can carry the unit case in a pointer niche.
    PointerNiche {
        /// Payload-free alternative.
        unit_variant: DefId,
        /// Sole payload field; the primitive `Nihil` is excluded from this form.
        payload: MirEnumPayloadField,
    },
    /// A boolean payload leaves a non-boolean carrier state for the unit alternative.
    ///
    /// The concrete encoding of that state is not specified by this descriptor.
    BooleanPayload {
        /// Payload-free alternative.
        unit_variant: DefId,
        /// Sole payload field, classified by its `Bool` scalar layout.
        payload: MirEnumPayloadField,
    },
    /// An integer carrier holds either the payload or an out-of-domain unit sentinel.
    ///
    /// Unrestricted fixed integers through 64 bits use a wider carrier; a recorded restricted
    /// range may instead leave a sentinel in the original width. The sentinel belongs to the
    /// carrier domain only and must not be interpreted as an ordinary payload value.
    IntegerPayload {
        /// Payload-free alternative represented by `sentinel`.
        unit_variant: DefId,
        /// Sole payload field.
        payload: MirEnumPayloadField,
        /// Scalar layout of the field before encoding the unit case.
        payload_layout: MirScalarLayout,
        /// Same-width layout for a restricted range, otherwise a wider integer layout.
        carrier_layout: MirScalarLayout,
        /// Carrier value outside the permitted payload domain; never a valid payload value.
        sentinel: i128,
    },
    /// A non-NaN floating payload leaves a NaN encoding available for the unit case.
    ///
    /// Selection requires a `FloatNonNan` or `FloatFinite` domain; the descriptor does not
    /// choose the sentinel's bit pattern.
    FloatPayload {
        /// Payload-free alternative.
        unit_variant: DefId,
        /// Sole payload field with a producer-proven floating-point domain.
        payload: MirEnumPayloadField,
        /// Payload's `F32` or `F64` layout.
        payload_layout: MirScalarLayout,
    },
    /// An explicit tag and one shared payload type; each variant has at most one field.
    TaggedUnion {
        /// Unsigned layout for the zero-based variant tag.
        tag_layout: MirScalarLayout,
        /// Payload fields, excluding payload-free variants.
        fields: Vec<MirEnumPayloadField>,
        /// Identical `MirType` shared by all nonempty variants, including layout identity.
        payload_ty: MirType,
    },
    /// General explicit-tag fallback when specialized payload forms do not apply.
    ///
    /// Fields retain variant ownership; their flattened order does not require all variants'
    /// payloads to be live at once or prescribe a physical struct layout.
    TaggedProduct {
        /// Unsigned layout for the zero-based variant tag.
        tag_layout: MirScalarLayout,
        /// Flattened payload fields for all variants; no physical offsets are assigned here.
        fields: Vec<MirEnumPayloadField>,
    },
}

/// Borrowed or reference-counted type-table storage for [`MirValidationContext`].
///
/// Borrowed storage keeps the context within the arena owner's lifetime. Lowering that extends
/// an analyzed arena can instead hand over a cloned, extended table as owned storage, so the
/// validation token retains all referenced types without leaking an allocation. Either form
/// must preserve the ID namespace of the MIR and its metadata.
///
/// Dereferencing and [`Self::as_table`] expose the same immutable [`TypeTable`]. Cloning borrowed
/// storage copies a reference; cloning owned storage shares the allocation rather than the arena.
#[derive(Clone)]
pub enum MirTypeTable<'a> {
    /// Table borrowed from the phase that owns it (the analyzed unit or a
    /// test fixture).
    Borrowed(&'a TypeTable),
    /// Shared immutable arena owned by the context; cloning increments its `Rc` count.
    ///
    /// The last owner frees the table. This storage is not `Send`; thread transfer of a
    /// validated token uses `DetachedMir` rather than sharing this `Rc` across threads.
    Owned(std::rc::Rc<TypeTable>),
}

impl MirTypeTable<'_> {
    /// Borrow the immutable arena for the lifetime of this storage reference, without cloning it.
    #[must_use]
    pub fn as_table(&self) -> &TypeTable {
        match self {
            Self::Borrowed(table) => table,
            Self::Owned(table) => table,
        }
    }
}

impl std::ops::Deref for MirTypeTable<'_> {
    /// The same semantic arena exposed by `as_table`, with no mutable dereference API.
    type Target = TypeTable;

    fn deref(&self) -> &TypeTable {
        self.as_table()
    }
}

/// Optional borrowed or shared-owned symbol interner for [`MirValidationContext`].
///
/// An interner, when present, must resolve the symbols carried by MIR and the context's schemas.
/// Lowering can retain its extended interner through [`Self::Owned`]. Cloning this storage copies
/// a borrow or shares the `Arc`; it does not clone the symbol table. Absence is not an unresolved
/// symbol table: it means the context carries no name-resolution service.
#[derive(Clone)]
pub enum MirInterner<'a> {
    /// No interner carried (contexts built from bare type tables).
    Absent,
    /// Interner borrowed from the phase that owns it.
    Borrowed(&'a Interner),
    /// Shared interner kept alive by the context and any other `Arc` owners.
    Owned(std::sync::Arc<Interner>),
}

impl MirInterner<'_> {
    /// Borrow the interner without cloning it; `None` means [`Self::Absent`], not lookup failure.
    #[must_use]
    pub fn as_interner(&self) -> Option<&Interner> {
        match self {
            Self::Absent => None,
            Self::Borrowed(interner) => Some(*interner),
            Self::Owned(interner) => Some(interner.as_ref()),
        }
    }
}

/// Semantic and runtime metadata accompanying a MIR program.
///
/// `types` is authoritative for semantic IDs and assignability; `layouts` supplies physical
/// classification. Definition and field maps bridge MIR references to declarations. All IDs and
/// symbols must come from the same lowered or coherently remapped program: these public maps
/// do not enforce consistency when modified. Empty maps mean no facts were supplied, not a
/// request for validation to infer declarations.
///
/// Cloning copies maps and layouts while sharing borrowed or reference-counted arenas. The type
/// itself is not a validation proof; use [`crate::ValidatedMir`] to retain a program with the
/// context that passed validation. Display, JSON, route, and external-identity facts also travel
/// here for consumers and are not all checked by structural validation.
/// A single bounded range driving an entry-function carried reduction.
/// The bound and stride locals are evaluated by the original range setup, not by
/// device policy. Blocks and locals belong to the named entry function.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirCarriedRange {
    pub entry: crate::MirFunctionId,
    pub state: crate::MirLocalId,
    pub start: crate::MirLocalId,
    pub bound: crate::MirLocalId,
    pub stride: crate::MirLocalId,
    pub inclusive: bool,
    pub counter: crate::MirLocalId,
    pub body: crate::MirBlockId,
    pub latch: crate::MirBlockId,
    pub exit: crate::MirBlockId,
    pub replacements: Vec<crate::MirBlockId>,
    /// Private compute step extracted from an admitted device-route record fold, or `None` for
    /// an inline-only fold.
    pub step: Option<MirCarriedStep>,
}

/// A carried fold's step body extracted into a private synthetic compute function.
///
/// The step takes the incoming state and the iteration binder and returns the state to carry
/// forward: a replacement after `ReduceNext`, or the incoming state after `ReduceStop`. Every
/// reference is in the enclosing function `entry`'s numbering except `function`, the step's ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirCarriedStep {
    /// The enclosing function holding the inline fold.
    pub entry: crate::MirFunctionId,
    /// The private step function.
    pub function: crate::MirFunctionId,
    /// The step's carried state parameter local.
    pub state: crate::MirLocalId,
    /// The step's iteration input parameter locals, one per lockstep binder in
    /// source order (one for a plain range).
    pub inputs: Vec<crate::MirLocalId>,
    /// Enclosing locals the step body reads, each copied into a trailing step parameter.
    pub captures: Vec<MirCarriedCapture>,
    /// The carried state type.
    pub state_ty: crate::MirType,
    /// The enclosing fold's exit block.
    pub exit: crate::MirBlockId,
    /// The enclosing fold's innermost loop counter.
    pub innermost_loop: crate::MirLocalId,
    /// The enclosing fold's evaluated source bound. An admitted head is an exclusive
    /// unit-stride range from an implied zero start, so this local holds the actual step
    /// count, zero for an empty range.
    pub bound: crate::MirLocalId,
    /// The step's trailing mutable `u32` stop-flag parameter. The entry block reads it before
    /// any other statement and returns the incoming state without writing when it is nonzero;
    /// `ReduceStop` sets it.
    pub stop_flag: crate::MirLocalId,
    /// Whether a stop exit is reachable after the body stored or wrote its working state.
    pub can_stop_after_replacement: bool,
    /// The working copy of the state the body writes when `can_stop_after_replacement`; the
    /// continue edges return it and a stop returns the incoming parameter.
    pub shadow: Option<crate::MirLocalId>,
}

/// Proven inclusive integer interval `[min, max]` in mathematical `i128` coordinates.
///
/// Carried in memory on [`MirValidationContext::proven_int_ranges`] for immutable locals
/// and single-definition temporaries; never serialized into portable wire schemas.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MirIntRange {
    /// Inclusive lower bound.
    pub min: i128,
    /// Inclusive upper bound.
    pub max: i128,
}

/// Proven integer intervals for one function's single-definition temps and immutable locals.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MirFunctionIntRanges {
    /// Single-definition temporaries with proven finite `i128` intervals.
    pub temps: FxHashMap<crate::MirTempId, MirIntRange>,
    /// Immutable locals with proven finite `i128` intervals.
    pub locals: FxHashMap<crate::MirLocalId, MirIntRange>,
}

/// An enclosing-function local copied into a private carried step as a trailing parameter.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MirCarriedCapture {
    /// The enclosing function's local the body reads.
    pub source: crate::MirLocalId,
    /// The step's parameter local holding the copy.
    pub param: crate::MirLocalId,
}

#[derive(Clone)]
pub struct MirValidationContext<'a> {
    /// Arena interpreting every semantic `TypeId` in the program and these side tables.
    pub types: MirTypeTable<'a>,
    /// Physical classifications built against `types`; rebuild when replacing the arena.
    /// A `MirType`'s explicit layout ID takes precedence over the semantic-type lookup and
    /// must therefore refer to this table. Missing rows do not imply an opaque fallback.
    pub layouts: MirLayoutTable,
    /// Symbol resolver, or `Absent` when the caller supplies no interner.
    pub interner: MirInterner<'a>,
    /// Callable contracts keyed by source definition, used for definition-based calls.
    ///
    /// A missing entry can fall back to a matching function in the program; it is not an
    /// automatically synthesized external signature. If neither exists, definition-call
    /// validation leaves arity/result contracts unknown rather than inventing a signature.
    pub functions: FxHashMap<DefId, MirFunctionSignature>,
    /// Grid-reduction helper summaries rebuilt when a validated token is assembled.
    ///
    /// Values are parameter positions whose tensor indexes remain unproven. An empty vector
    /// means no such positions were found; an absent helper requires conservative resource
    /// reservation for every capture, including when its body still contains calls.
    pub grid_reduce_helper_indexes: FxHashMap<crate::MirFunctionId, Vec<u32>>,
    /// Definitions lowered from struct methods, whose first parameter is the receiver.
    ///
    /// MIR lowers that receiver as `Owned`, indistinguishable from an ordinary owned parameter.
    /// This set preserves the distinction for consumers that require receiver-specific handling;
    /// it is not part of the serialized MIR node model.
    pub method_defs: FxHashSet<DefId>,
    /// Contract methods declared by an `implendum` with no body of their own.
    ///
    /// A call through a `T implet C<…>` bound keeps the contract method's `DefId` until
    /// monomorphization picks the witness, so its entry in `functions` describes a signature
    /// with no program body. Package linking reserves a destination identity for every declared
    /// row here, exactly as it does for companion signatures, so a merged unit's signature
    /// travels under the identity its callers were rewritten to. An empty set declares no
    /// contract methods; this is metadata, not a dispatch target table.
    pub contract_method_defs: FxHashSet<DefId>,
    /// Canonical link identities for externally named definitions, including cross-module code.
    /// Missing entries carry no external identity; they do not imply a host-provided function.
    pub external_function_identities: FxHashMap<DefId, MirExternalFunctionIdentity>,
    /// Current package's product identity for package-aware lowering.
    ///
    /// Consumers can distinguish identities in the current product (cross-module user code)
    /// from library or host identities by comparing their `product` to this value. `None`
    /// means no package product was supplied, as in a plain single-file compilation.
    pub package_product: Option<String>,
    /// Range provenance from the entry lowering; absent for term folds and `from` sources.
    pub carried_ranges: Vec<MirCarriedRange>,
    /// In-memory proven integer intervals per function, keyed by `MirFunctionId`.
    ///
    /// Default empty (fail-closed: absent entries mean unknown range). Not serialized into
    /// portable wire schemas.
    pub proven_int_ranges: FxHashMap<crate::MirFunctionId, MirFunctionIntRanges>,
    /// Struct instance-field schemas; static fields are excluded by lowering.
    /// An empty inner map describes a fieldless struct; no entry means missing metadata.
    pub struct_fields: FxHashMap<DefId, FxHashMap<Symbol, MirType>>,
    /// Declaration order of each struct's instance fields (`struct_fields` is unordered).
    /// Display paths render fields in this order. Producers must keep the list and schema
    /// consistent; storing an order here does not validate completeness or uniqueness.
    pub struct_field_order: FxHashMap<DefId, Vec<Symbol>>,
    /// Declaration order of each variant's payload fields, with common fields first.
    ///
    /// Positional aggregate validation and display use this order; enum representation queries
    /// instead sort field symbols numerically. Entries must list each schema field exactly once.
    /// Positional validation falls back to numeric-symbol order if the entry is absent, but
    /// trusts a present list's completeness and uniqueness, including a present empty list.
    pub variant_field_order: FxHashMap<DefId, Vec<Symbol>>,
    /// Resolved construction names for structs and enum variants, such as `Pulsus` and
    /// `Nuntius.Pulsus`, used by value display. Owned text needs no symbol remap during linking.
    pub display_names: FxHashMap<DefId, String>,
    /// Trusted embedded library symbol candidates, keyed by the linked source definition.
    /// Untrusted portable artifacts never populate this process-local table.
    pub norma_symbols: FxHashMap<DefId, String>,
    /// Deduplicated display tokens and per-function selections carried with the program.
    /// An empty table supplies no function-specific display-token metadata.
    pub display_tokens: crate::display_tokens::MirDisplayTokens,
    /// Struct generic parameter names in argument order; no entry means no recorded parameters.
    pub struct_type_params: FxHashMap<DefId, Vec<Symbol>>,
    /// Declared contract conformance keyed by struct definition, from its `implet` clause.
    /// Direct `Struct`-to-`Interface` assignment consults this set; an absent or empty set
    /// establishes no such conformance.
    pub struct_contracts: FxHashMap<DefId, FxHashSet<DefId>>,
    /// Enum generic parameter names in argument order for payload-type substitution.
    /// A present empty vector describes zero recorded parameters. Without an entry, aggregate
    /// validation keeps raw field types, while a direct applied-type representation query fails.
    pub enum_type_params: FxHashMap<DefId, Vec<Symbol>>,
    /// Struct fields that may be omitted, or supplied as a literal `Nil`, in named construction.
    /// Lowering records fields with defaults or `sponte`; absent sets grant no omission rights.
    pub optional_struct_fields: FxHashMap<DefId, FxHashSet<Symbol>>,
    /// Struct fields with nullable storage posture, distinct from default-based omission.
    /// Lowering records `sponte` fields here, not every field in `optional_struct_fields`.
    /// An absent or empty set records no nullable-storage fields; default expressions alone
    /// do not establish nullable storage.
    pub nullable_struct_fields: FxHashMap<DefId, FxHashSet<Symbol>>,
    /// Struct fields declared `mut`/`varia`, distinguishing writable tensor fields under a
    /// `mut` class kernel parameter from `let`/`fixum` fields. Absent or empty sets treat fields
    /// as read-only for kernel buffer access synthesis.
    pub mutable_struct_fields: FxHashMap<DefId, FxHashSet<Symbol>>,
    /// Runtime-managed struct definitions whose payload is not ordinary aggregate storage.
    /// An empty set classifies no structs as opaque; it is not a request to infer opacity.
    pub opaque_structs: FxHashSet<DefId>,
    /// Resolver-proven conversion fault families, remapped with their enum declarations.
    pub conversion_faults: FxHashSet<DefId>,
    /// Canonical conversation handle definition used to validate sermo intrinsic receivers.
    /// `None` means that this context cannot prove membership in that handle family.
    pub sermo_def: Option<DefId>,
    /// Canonical outbound-view definition used by sermo send/flush/finish operations.
    /// `None` means no outbound-view identity was supplied, not an arbitrary struct match.
    pub meus_def: Option<DefId>,
    /// Canonical inbound-view definition used by sermo receive/cursor/finish operations.
    /// `None` means no inbound-view identity was supplied, not an arbitrary struct match.
    pub tuus_def: Option<DefId>,
    /// JSON field-key text for annotated structs, including resolved name overrides.
    /// No entry means no JSON schema was recorded; an empty schema has no instance fields.
    pub json_struct_field_keys: FxHashMap<DefId, FxHashMap<Symbol, String>>,
    /// Variant definition to owning enum definition; must agree with `enum_variants`.
    pub variant_parents: FxHashMap<DefId, DefId>,
    /// Enum definitions to variants in declaration/tag order; positions define numeric tags.
    /// Each variant must occur once and have a matching entry in `variant_parents`. Empty lists
    /// have no inhabitable variant and are refused by the declaration representation query;
    /// the direct applied-type query trusts producers to exclude them.
    pub enum_variants: FxHashMap<DefId, Vec<DefId>>,
    /// Cached variant-to-tag positions derived by [`Self::rebuild_variant_positions`].
    /// Keep this synchronized after changing `enum_variants`; tag lookup trusts a cached value
    /// after checking the parent and scans the variant list only when that variant has no entry.
    pub variant_positions: FxHashMap<DefId, usize>,
    /// Variant payload schemas, including common fields; empty maps describe unit variants.
    /// No entry means metadata is absent, not that the variant has no fields. Named aggregate
    /// validation and representation selection refuse this absence; positional aggregate
    /// validation currently checks operands without establishing payload arity or field types.
    pub variant_fields: FxHashMap<DefId, FxHashMap<Symbol, MirType>>,
    /// Proven value restrictions keyed by exact semantic type ID, used for sentinel selection.
    /// Missing entries make no domain claim; selection does not infer restrictions from MIR.
    pub scalar_value_domains: FxHashMap<TypeId, MirScalarValueDomain>,
    /// Closure-environment schemas and capture contracts keyed by program-local environment ID.
    /// Aggregate and closure-value validation reject referenced environments without an entry.
    pub closure_environments: FxHashMap<MirClosureEnvironmentId, MirClosureEnvironment>,
    /// Exact `@ ad` route text to handler source definition, merged by package linking.
    ///
    /// The MIR runner uses this for in-process dispatch. Lowering assumes semantic route
    /// legality and uniqueness checks have passed; an empty map registers no handlers.
    pub ad_routes: FxHashMap<String, DefId>,
    /// Exact authored spelling for each canonical route, for wasm32 export lowering only.
    /// This transient side table is not serialized into portable MIR.
    pub wasm_route_aliases: FxHashMap<String, String>,
}

impl<'a> MirValidationContext<'a> {
    /// Build a context borrowing `types`, with derived layouts and no other metadata.
    ///
    /// The interner is absent, the package product is `None`, and all maps/sets are empty.
    /// This does not inspect or validate a program. Populate whichever schemas, signatures,
    /// and consumer metadata that program requires before constructing a validated token.
    ///
    /// # Panics
    /// Panics if layout derivation dereferences an out-of-range type or index ID in `types`.
    #[must_use]
    pub fn new(types: &'a TypeTable) -> Self {
        Self::empty(
            MirTypeTable::Borrowed(types),
            MirLayoutTable::from_types(types),
        )
    }

    #[doc(hidden)]
    pub fn new_owned(types: TypeTable, layouts: MirLayoutTable) -> Self {
        Self::empty(MirTypeTable::Owned(std::rc::Rc::new(types)), layouts)
    }

    fn empty(types: MirTypeTable<'a>, layouts: MirLayoutTable) -> Self {
        Self {
            types,
            layouts,
            interner: MirInterner::Absent,
            functions: FxHashMap::default(),
            grid_reduce_helper_indexes: FxHashMap::default(),
            method_defs: FxHashSet::default(),
            contract_method_defs: FxHashSet::default(),
            external_function_identities: FxHashMap::default(),
            package_product: None,
            carried_ranges: Vec::new(),
            proven_int_ranges: FxHashMap::default(),
            struct_fields: FxHashMap::default(),
            struct_field_order: FxHashMap::default(),
            variant_field_order: FxHashMap::default(),
            display_names: FxHashMap::default(),
            norma_symbols: FxHashMap::default(),
            display_tokens: crate::display_tokens::MirDisplayTokens::default(),
            struct_type_params: FxHashMap::default(),
            struct_contracts: FxHashMap::default(),
            enum_type_params: FxHashMap::default(),
            optional_struct_fields: FxHashMap::default(),
            nullable_struct_fields: FxHashMap::default(),
            mutable_struct_fields: FxHashMap::default(),
            opaque_structs: FxHashSet::default(),
            conversion_faults: FxHashSet::default(),
            sermo_def: None,
            meus_def: None,
            tuus_def: None,
            json_struct_field_keys: FxHashMap::default(),
            variant_parents: FxHashMap::default(),
            enum_variants: FxHashMap::default(),
            variant_positions: FxHashMap::default(),
            variant_fields: FxHashMap::default(),
            scalar_value_domains: FxHashMap::default(),
            closure_environments: FxHashMap::default(),
            ad_routes: FxHashMap::default(),
            wasm_route_aliases: FxHashMap::default(),
        }
    }

    /// Rebuild cached zero-based tags from every variant list, discarding the old cache.
    ///
    /// Call after bulk inserts into `enum_variants` (lowerers populate that map directly).
    /// `ValidatedMir::new` runs this automatically; borrowed `validate_program` does not.
    /// This does not check parentage, uniqueness, or field schemas. Duplicate variant IDs
    /// overwrite earlier positions; invalid input shared by different enum lists has no
    /// guaranteed winner because map iteration does not define declaration order.
    pub fn rebuild_variant_positions(&mut self) {
        self.variant_positions.clear();
        for variants in self.enum_variants.values() {
            for (position, variant) in variants.iter().enumerate() {
                self.variant_positions.insert(*variant, position);
            }
        }
    }

    /// Clone metadata onto a borrowed replacement type arena and rebuild its layouts.
    ///
    /// `types` must preserve every existing type and index ID referenced by the context, as
    /// when cloning an arena and interning additional types. This does not remap IDs or check
    /// equivalence. All other facts are cloned unchanged, including cached variant positions
    /// and interner storage; custom entries in the old layout table are not copied. Explicit
    /// layout IDs in retained `MirType` values are not remapped, so callers must ensure they
    /// still denote the intended rebuilt rows. The caller must keep `types` alive for the
    /// returned context's lifetime. Derived caches other than layouts are not rebuilt here.
    ///
    /// # Panics
    /// Panics if layout derivation dereferences an out-of-range type or index ID in `types`.
    #[must_use]
    pub fn with_types<'b>(&self, types: &'b TypeTable) -> MirValidationContext<'b>
    where
        'a: 'b,
    {
        let mut context = MirValidationContext::<'b>::new(types);
        context.interner = self.interner.clone();
        context.functions.clone_from(&self.functions);
        context
            .grid_reduce_helper_indexes
            .clone_from(&self.grid_reduce_helper_indexes);
        context.method_defs.clone_from(&self.method_defs);
        context
            .contract_method_defs
            .clone_from(&self.contract_method_defs);
        context
            .external_function_identities
            .clone_from(&self.external_function_identities);
        context.package_product.clone_from(&self.package_product);
        context.carried_ranges.clone_from(&self.carried_ranges);
        context
            .proven_int_ranges
            .clone_from(&self.proven_int_ranges);
        context.struct_fields.clone_from(&self.struct_fields);
        context
            .struct_field_order
            .clone_from(&self.struct_field_order);
        context
            .variant_field_order
            .clone_from(&self.variant_field_order);
        context.display_names.clone_from(&self.display_names);
        context.norma_symbols.clone_from(&self.norma_symbols);
        context.display_tokens.clone_from(&self.display_tokens);
        context
            .struct_type_params
            .clone_from(&self.struct_type_params);
        context.struct_contracts.clone_from(&self.struct_contracts);
        context.enum_type_params.clone_from(&self.enum_type_params);
        context
            .optional_struct_fields
            .clone_from(&self.optional_struct_fields);
        context
            .nullable_struct_fields
            .clone_from(&self.nullable_struct_fields);
        context
            .mutable_struct_fields
            .clone_from(&self.mutable_struct_fields);
        context.opaque_structs.clone_from(&self.opaque_structs);
        context
            .conversion_faults
            .clone_from(&self.conversion_faults);
        context.sermo_def = self.sermo_def;
        context.meus_def = self.meus_def;
        context.tuus_def = self.tuus_def;
        context
            .json_struct_field_keys
            .clone_from(&self.json_struct_field_keys);
        context.variant_parents.clone_from(&self.variant_parents);
        context.enum_variants.clone_from(&self.enum_variants);
        context
            .variant_positions
            .clone_from(&self.variant_positions);
        context.variant_fields.clone_from(&self.variant_fields);
        context
            .scalar_value_domains
            .clone_from(&self.scalar_value_domains);
        context
            .closure_environments
            .clone_from(&self.closure_environments);
        context.ad_routes.clone_from(&self.ad_routes);
        context
            .wasm_route_aliases
            .clone_from(&self.wasm_route_aliases);
        context
    }

    /// Move metadata onto a replacement arena owned through a fresh `Rc`, rebuilding layouts.
    ///
    /// As with [`Self::with_types`], the replacement must preserve all referenced type/index
    /// identities; this method neither remaps nor validates them. Other fields move without
    /// cloning, while the old arena storage and layout table are dropped. Explicit layout IDs
    /// in moved metadata must still be valid in the rebuilt table; they are not remapped.
    /// Ownership keeps the new arena alive independently of its producer, but any borrowed
    /// interner still limits the context's lifetime.
    ///
    /// # Panics
    /// Panics if layout derivation dereferences an out-of-range type or index ID in `types`.
    #[must_use]
    pub fn with_owned_types(self, types: TypeTable) -> Self {
        let Self {
            interner,
            functions,
            grid_reduce_helper_indexes,
            method_defs,
            contract_method_defs,
            external_function_identities,
            package_product,
            carried_ranges,
            proven_int_ranges,
            struct_fields,
            struct_field_order,
            variant_field_order,
            display_names,
            norma_symbols,
            display_tokens,
            struct_type_params,
            struct_contracts,
            enum_type_params,
            optional_struct_fields,
            nullable_struct_fields,
            mutable_struct_fields,
            opaque_structs,
            conversion_faults,
            sermo_def,
            meus_def,
            tuus_def,
            json_struct_field_keys,
            variant_parents,
            enum_variants,
            variant_positions,
            variant_fields,
            scalar_value_domains,
            closure_environments,
            ad_routes,
            wasm_route_aliases,
            ..
        } = self;
        let layouts = MirLayoutTable::from_types(&types);
        Self {
            types: MirTypeTable::Owned(std::rc::Rc::new(types)),
            layouts,
            interner,
            functions,
            grid_reduce_helper_indexes,
            method_defs,
            contract_method_defs,
            external_function_identities,
            package_product,
            carried_ranges,
            proven_int_ranges,
            struct_fields,
            struct_field_order,
            variant_field_order,
            display_names,
            norma_symbols,
            display_tokens,
            struct_type_params,
            struct_contracts,
            enum_type_params,
            optional_struct_fields,
            nullable_struct_fields,
            mutable_struct_fields,
            opaque_structs,
            conversion_faults,
            sermo_def,
            meus_def,
            tuus_def,
            json_struct_field_keys,
            variant_parents,
            enum_variants,
            variant_positions,
            variant_fields,
            scalar_value_domains,
            closure_environments,
            ad_routes,
            wasm_route_aliases,
        }
    }

    /// Select a representation for an enum declaration without substituting generic arguments.
    ///
    /// Returns `None` for a missing or empty variant list, a mismatched/missing parent, or a
    /// variant without a field schema. Empty field schemas are valid unit variants. Field
    /// order is variant-list order followed by ascending numeric symbol within each variant;
    /// `variant_field_order` is deliberately not consulted. Selection emits no diagnostics.
    /// This checks each listed variant's parent/schema, but not duplicate variant IDs or
    /// unlisted variants. A descriptor can retain generic parameters from raw field schemas;
    /// use the applied-type query when concrete argument substitution is required.
    ///
    /// # Panics
    /// Panics if representation probing dereferences an out-of-range payload type ID.
    #[must_use]
    pub fn enum_representation(&self, enum_def: DefId) -> Option<MirEnumRepresentation> {
        let variants = self.enum_variants.get(&enum_def)?;
        if variants.is_empty() {
            return None;
        }
        let tag_layout = compact_enum_tag_layout(variants.len());

        // Hash-map iteration must not choose a backend's payload order. Sort by symbol ID,
        // independently of the declaration-order table used to bind positional operands.
        let mut payload_fields = Vec::new();
        for variant in variants {
            if self.variant_parents.get(variant).copied() != Some(enum_def) {
                return None;
            }
            let variant_fields = self.variant_fields.get(variant)?;
            let mut variant_fields = variant_fields
                .iter()
                .map(|(field, ty)| MirEnumPayloadField {
                    variant: *variant,
                    field: *field,
                    ty: *ty,
                })
                .collect::<Vec<_>>();
            variant_fields.sort_by_key(|field| field.field.0);
            payload_fields.extend(variant_fields);
        }

        Some(self.enum_representation_from_fields(variants, tag_layout, payload_fields))
    }

    /// Select a representation for a semantic enum type, substituting direct applied types.
    ///
    /// A direct `Applied(Enum, args)` requires a parameter entry of matching arity, type-only
    /// arguments, variant schemas, and every substituted payload type already interned in the
    /// arena. Missing facts or substitution failure return `None`, without diagnostics or new
    /// types. Other forms peel aliases, references, and applications to find a declaration and
    /// use [`Self::enum_representation`]; wrappers around an application do not retain its args.
    /// Direct applied substitution drops schema layout annotations, so encoding probes use
    /// the instantiated semantic types' layout rows. This differs from the declaration query,
    /// which can retain explicit field layouts. Neither path interns types or updates caches
    /// in the context's public metadata maps.
    ///
    /// Callers must supply coherent, nonempty variant lists and parent maps: the direct applied
    /// path does not repeat the declaration query's empty-list and parent checks. All referenced
    /// arena IDs must be valid; cycles in peeled wrappers are not detected here.
    ///
    /// # Panics
    /// Panics if type inspection or substitution dereferences an out-of-range arena ID.
    pub fn enum_representation_for_type(&self, ty: MirType) -> Option<MirEnumRepresentation> {
        let Type::Applied(base, args) = self.types.get(ty.semantic_id()) else {
            return self
                .enum_def_from_type(ty)
                .and_then(|def_id| self.enum_representation(def_id));
        };
        let Type::Enum(enum_def) = self.types.get(*base) else {
            return self
                .enum_def_from_type(ty)
                .and_then(|def_id| self.enum_representation(def_id));
        };
        let params = self.enum_type_params.get(enum_def)?;
        if params.len() != args.len() {
            return None;
        }
        let type_args = args
            .iter()
            .map(|arg| match arg {
                radix_types::AppliedArg::Type(id) => Some(*id),
                radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
            })
            .collect::<Option<Vec<_>>>()?;
        let bindings = params
            .iter()
            .copied()
            .zip(type_args.into_iter().map(MirType::semantic))
            .collect::<MirGenericBindings>();
        let variants = self.enum_variants.get(enum_def)?;
        let tag_layout = compact_enum_tag_layout(variants.len());
        let mut payload_fields = Vec::new();
        for variant in variants {
            let fields = self.variant_fields.get(variant)?;
            let mut fields = fields
                .iter()
                .map(|(field, field_ty)| {
                    instantiate_existing_generic_type(
                        self.types.as_table(),
                        *field_ty,
                        &bindings,
                        Span::default(),
                    )
                    .ok()
                    .map(|ty| MirEnumPayloadField {
                        variant: *variant,
                        field: *field,
                        ty,
                    })
                })
                .collect::<Option<Vec<_>>>()?;
            fields.sort_by_key(|field| field.field.0);
            payload_fields.extend(fields);
        }
        Some(self.enum_representation_from_fields(variants, tag_layout, payload_fields))
    }

    /// Choose the first applicable compact encoding, falling back to an explicit tagged product.
    ///
    /// Ordered precedence makes the choice deterministic: unit tags, pointer niche, boolean,
    /// integer, float, common-type tagged union, then tagged product. Failed layout/domain
    /// probes decline an optimization rather than rejecting the whole descriptor.
    fn enum_representation_from_fields(
        &self,
        variants: &[DefId],
        tag_layout: MirScalarLayout,
        payload_fields: Vec<MirEnumPayloadField>,
    ) -> MirEnumRepresentation {
        if payload_fields.is_empty() {
            MirEnumRepresentation::UnitTags {
                tag_layout,
                variants: variants.to_vec(),
            }
        } else if let Some((unit_variant, payload)) =
            self.pointer_niche_payload(variants, &payload_fields)
        {
            MirEnumRepresentation::PointerNiche {
                unit_variant,
                payload,
            }
        } else if let Some((unit_variant, payload)) =
            self.boolean_payload(variants, &payload_fields)
        {
            MirEnumRepresentation::BooleanPayload {
                unit_variant,
                payload,
            }
        } else if let Some((unit_variant, payload, payload_layout, carrier_layout, sentinel)) =
            self.integer_payload(variants, &payload_fields)
        {
            MirEnumRepresentation::IntegerPayload {
                unit_variant,
                payload,
                payload_layout,
                carrier_layout,
                sentinel,
            }
        } else if let Some((unit_variant, payload, payload_layout)) =
            self.float_payload(variants, &payload_fields)
        {
            MirEnumRepresentation::FloatPayload {
                unit_variant,
                payload,
                payload_layout,
            }
        } else if let Some(payload_ty) = tagged_union_payload_ty(variants, &payload_fields) {
            MirEnumRepresentation::TaggedUnion {
                tag_layout,
                fields: payload_fields,
                payload_ty,
            }
        } else {
            MirEnumRepresentation::TaggedProduct {
                tag_layout,
                fields: payload_fields,
            }
        }
    }

    /// Recover a nominal enum through applications, aliases, and references, or return `None`.
    ///
    /// This deliberately discards application arguments; callers needing substitution handle
    /// the direct applied case before using this fallback. Wrapper cycles are not guarded.
    fn enum_def_from_type(&self, ty: MirType) -> Option<DefId> {
        match self.types.get(ty.semantic_id()) {
            Type::Enum(def_id) => Some(*def_id),
            Type::Applied(base, _) | Type::Alias(_, base) | Type::Ref(_, base) => {
                self.enum_def_from_type(MirType::semantic(*base))
            }
            _ => None,
        }
    }

    /// Find a variant's zero-based declaration-order tag within `enum_def`.
    ///
    /// Returns `None` for a mismatched parent or an absent variant when no cached position
    /// exists. A cached position is trusted after the parent check; callers that mutate variant
    /// lists must rebuild the index to avoid stale tags. No diagnostic is produced.
    #[must_use]
    pub fn enum_variant_tag(&self, enum_def: DefId, variant: DefId) -> Option<usize> {
        if self.variant_parents.get(&variant).copied() != Some(enum_def) {
            return None;
        }
        if let Some(&position) = self.variant_positions.get(&variant) {
            return Some(position);
        }
        // Fallback when callers filled `enum_variants` without rebuilding the index.
        self.enum_variants
            .get(&enum_def)?
            .iter()
            .position(|candidate| *candidate == variant)
    }

    /// Flatten declaration payload fields in representation order without generic substitution.
    ///
    /// `Some` with an empty vector means a valid payload-free enum; `None` means the declaration
    /// query could not select a representation. A niche form contributes its single payload.
    /// Explicit-tag forms preserve variant order and numeric-symbol order within each variant.
    ///
    /// # Panics
    /// Panics on invalid payload type IDs as described by [`Self::enum_representation`].
    #[must_use]
    pub fn enum_payload_fields(&self, enum_def: DefId) -> Option<Vec<MirEnumPayloadField>> {
        match self.enum_representation(enum_def)? {
            MirEnumRepresentation::PointerNiche { payload, .. }
            | MirEnumRepresentation::BooleanPayload { payload, .. }
            | MirEnumRepresentation::IntegerPayload { payload, .. }
            | MirEnumRepresentation::FloatPayload { payload, .. } => Some(vec![payload]),
            MirEnumRepresentation::TaggedProduct { fields, .. }
            | MirEnumRepresentation::TaggedUnion { fields, .. } => Some(fields),
            MirEnumRepresentation::UnitTags { .. } => Some(Vec::new()),
        }
    }

    /// Return the explicit tag layout for a declaration, if its representation has one.
    ///
    /// `None` means either representation selection failed or a pointer/boolean/integer/float
    /// payload encodes the unit case without a separate tag. Use [`Self::enum_representation`]
    /// when those cases must be distinguished.
    ///
    /// # Panics
    /// Panics on invalid payload type IDs as described by [`Self::enum_representation`].
    #[must_use]
    pub fn enum_tag_layout(&self, enum_def: DefId) -> Option<MirScalarLayout> {
        match self.enum_representation(enum_def)? {
            MirEnumRepresentation::UnitTags { tag_layout, .. }
            | MirEnumRepresentation::TaggedUnion { tag_layout, .. }
            | MirEnumRepresentation::TaggedProduct { tag_layout, .. } => Some(tag_layout),
            MirEnumRepresentation::PointerNiche { .. }
            | MirEnumRepresentation::BooleanPayload { .. }
            | MirEnumRepresentation::IntegerPayload { .. }
            | MirEnumRepresentation::FloatPayload { .. } => None,
        }
    }

    /// Recognize a two-variant, one-field enum whose payload exposes an opaque-handle niche.
    /// Returns the other, payload-free variant and the field, or `None` for another shape.
    fn pointer_niche_payload(
        &self,
        variants: &[DefId],
        payload_fields: &[MirEnumPayloadField],
    ) -> Option<(DefId, MirEnumPayloadField)> {
        if variants.len() != 2 || payload_fields.len() != 1 {
            return None;
        }
        let payload = payload_fields[0];
        let unit_variant = variants
            .iter()
            .copied()
            .find(|variant| *variant != payload.variant)?;
        if !self.payload_has_pointer_niche(payload.ty) {
            return None;
        }
        Some((unit_variant, payload))
    }

    /// Admit opaque-handle layouts except primitive `Nihil`, which cannot supply a spare nil case.
    /// Layout lookup failure simply declines the niche candidate.
    fn payload_has_pointer_niche(&self, ty: MirType) -> bool {
        if matches!(
            self.types.get(ty.semantic_id()),
            Type::Primitive(Primitive::None)
        ) {
            return false;
        }
        self.layouts
            .layout_for_type(ty)
            .is_ok_and(|layout| matches!(layout.kind, MirLayoutKind::OpaqueHandle))
    }

    /// Recognize a two-variant, one-field enum with boolean scalar layout; otherwise return `None`.
    fn boolean_payload(
        &self,
        variants: &[DefId],
        payload_fields: &[MirEnumPayloadField],
    ) -> Option<(DefId, MirEnumPayloadField)> {
        if variants.len() != 2 || payload_fields.len() != 1 {
            return None;
        }
        let payload = payload_fields[0];
        let unit_variant = variants
            .iter()
            .copied()
            .find(|variant| *variant != payload.variant)?;
        if !self.payload_has_boolean_domain(payload.ty) {
            return None;
        }
        Some((unit_variant, payload))
    }

    /// Classify by physical boolean layout rather than matching only a primitive semantic type.
    /// Missing layout information declines this encoding.
    fn payload_has_boolean_domain(&self, ty: MirType) -> bool {
        self.layouts
            .layout_for_type(ty)
            .is_ok_and(|layout| matches!(layout.kind, MirLayoutKind::Scalar(MirScalarLayout::Bool)))
    }

    /// Find an integer encoding for exactly one payload field and one unit alternative.
    ///
    /// Prefer a producer-proven spare value in the original layout; otherwise widen a supported
    /// integer layout to carry its full range and an extra sentinel. Unsupported layouts or
    /// missing layout data return `None`, leaving explicit-tag forms available.
    fn integer_payload(
        &self,
        variants: &[DefId],
        payload_fields: &[MirEnumPayloadField],
    ) -> Option<(
        DefId,
        MirEnumPayloadField,
        MirScalarLayout,
        MirScalarLayout,
        i128,
    )> {
        if variants.len() != 2 || payload_fields.len() != 1 {
            return None;
        }
        let payload = payload_fields[0];
        let unit_variant = variants
            .iter()
            .copied()
            .find(|variant| *variant != payload.variant)?;
        let layout = self.layouts.layout_for_type(payload.ty).ok()?;
        let MirLayoutKind::Scalar(payload_layout) = layout.kind else {
            return None;
        };
        if let Some((carrier_layout, sentinel)) =
            self.range_restricted_integer_payload_carrier(payload.ty, payload_layout)
        {
            return Some((
                unit_variant,
                payload,
                payload_layout,
                carrier_layout,
                sentinel,
            ));
        }
        let (carrier_layout, sentinel) = integer_payload_carrier(payload_layout)?;
        Some((
            unit_variant,
            payload,
            payload_layout,
            carrier_layout,
            sentinel,
        ))
    }

    /// Reserve an in-layout integer outside an explicitly supplied inclusive range.
    /// Only the exact payload type ID's domain is consulted; absent, invalid, full-range, or
    /// non-integer domains return `None` so the caller can try a widened carrier.
    fn range_restricted_integer_payload_carrier(
        &self,
        payload_ty: MirType,
        payload_layout: MirScalarLayout,
    ) -> Option<(MirScalarLayout, i128)> {
        let domain = self.scalar_value_domains.get(&payload_ty.semantic_id())?;
        let MirScalarValueDomain::IntegerRange { min, max } = *domain else {
            return None;
        };
        let sentinel = range_restricted_integer_sentinel(payload_layout, min, max)?;
        Some((payload_layout, sentinel))
    }

    /// Recognize one `F32`/`F64` payload plus a unit case only with a proven non-NaN domain.
    ///
    /// Finite domains also exclude NaNs, so either floating-domain claim permits the encoding.
    /// Unrestricted floats, other widths, or layout lookup failures return `None`.
    fn float_payload(
        &self,
        variants: &[DefId],
        payload_fields: &[MirEnumPayloadField],
    ) -> Option<(DefId, MirEnumPayloadField, MirScalarLayout)> {
        if variants.len() != 2 || payload_fields.len() != 1 {
            return None;
        }
        let payload = payload_fields[0];
        let unit_variant = variants
            .iter()
            .copied()
            .find(|variant| *variant != payload.variant)?;
        if !matches!(
            self.scalar_value_domains.get(&payload.ty.semantic_id()),
            Some(MirScalarValueDomain::FloatNonNan | MirScalarValueDomain::FloatFinite)
        ) {
            return None;
        }
        let layout = self.layouts.layout_for_type(payload.ty).ok()?;
        let MirLayoutKind::Scalar(payload_layout @ (MirScalarLayout::F32 | MirScalarLayout::F64)) =
            layout.kind
        else {
            return None;
        };
        Some((unit_variant, payload, payload_layout))
    }
}

/// Unit sentinel just above the full `I8` payload range, encoded in an `I16` carrier.
pub const INTEGER_PAYLOAD_I8_SENTINEL: i128 = 1_i128 << 7;
/// Unit sentinel just above the full `U8` payload range, encoded in a `U16` carrier.
pub const INTEGER_PAYLOAD_U8_SENTINEL: i128 = 1_i128 << 8;
/// Unit sentinel just above the full `I16` payload range, encoded in an `I32` carrier.
pub const INTEGER_PAYLOAD_I16_SENTINEL: i128 = 1_i128 << 15;
/// Unit sentinel just above the full `U16` payload range, encoded in a `U32` carrier.
pub const INTEGER_PAYLOAD_U16_SENTINEL: i128 = 1_i128 << 16;
/// Unit sentinel just above the full `I32` payload range, encoded in an `I64` carrier.
pub const INTEGER_PAYLOAD_I32_SENTINEL: i128 = 1_i128 << 31;
/// Unit sentinel just above the full `U32` payload range, encoded in a `U64` carrier.
pub const INTEGER_PAYLOAD_U32_SENTINEL: i128 = 1_i128 << 32;
/// Unit sentinel just above the full `I64` payload range, encoded in an `I128` carrier.
pub const INTEGER_PAYLOAD_I64_SENTINEL: i128 = 1_i128 << 63;
/// Unit sentinel just above the full `U64` payload range, encoded in an `I128` carrier.
pub const INTEGER_PAYLOAD_U64_SENTINEL: i128 = 1_i128 << 64;

/// Widen a full-range fixed integer payload enough to add one out-of-range unit sentinel.
///
/// Signed and unsigned widths through 64 bits are supported; `U64` uses `I128` so both its
/// maximum and `2^64` fit. Other layouts return `None`, including unbounded integers.
fn integer_payload_carrier(payload: MirScalarLayout) -> Option<(MirScalarLayout, i128)> {
    match payload {
        MirScalarLayout::I8 => Some((MirScalarLayout::I16, INTEGER_PAYLOAD_I8_SENTINEL)),
        MirScalarLayout::U8 => Some((MirScalarLayout::U16, INTEGER_PAYLOAD_U8_SENTINEL)),
        MirScalarLayout::I16 => Some((MirScalarLayout::I32, INTEGER_PAYLOAD_I16_SENTINEL)),
        MirScalarLayout::U16 => Some((MirScalarLayout::U32, INTEGER_PAYLOAD_U16_SENTINEL)),
        MirScalarLayout::I32 => Some((MirScalarLayout::I64, INTEGER_PAYLOAD_I32_SENTINEL)),
        MirScalarLayout::U32 => Some((MirScalarLayout::U64, INTEGER_PAYLOAD_U32_SENTINEL)),
        MirScalarLayout::I64 => Some((MirScalarLayout::I128, INTEGER_PAYLOAD_I64_SENTINEL)),
        MirScalarLayout::U64 => Some((MirScalarLayout::I128, INTEGER_PAYLOAD_U64_SENTINEL)),
        // `Magnus` is unbounded: it has no fixed carrier to widen into.
        MirScalarLayout::Bool
        | MirScalarLayout::I128
        | MirScalarLayout::U128
        | MirScalarLayout::F16
        | MirScalarLayout::Bf16
        | MirScalarLayout::F32
        | MirScalarLayout::F64
        | MirScalarLayout::Magnus
        | MirScalarLayout::Rational
        | MirScalarLayout::WideLimbs
        | MirScalarLayout::D64 => None,
    }
}

/// Choose a same-width sentinel just below `min`, preferring that to just above `max`.
///
/// Return `None` for invalid/out-of-layout ranges or a range occupying the entire layout.
/// Strict comparisons against layout bounds keep the neighboring-value arithmetic in range.
fn range_restricted_integer_sentinel(
    payload: MirScalarLayout,
    min: i128,
    max: i128,
) -> Option<i128> {
    let (layout_min, layout_max) = integer_layout_bounds(payload)?;
    if min > max || min < layout_min || max > layout_max {
        return None;
    }
    if min > layout_min {
        return Some(min - 1);
    }
    if max < layout_max {
        return Some(max + 1);
    }
    None
}

/// Inclusive representable bounds for the fixed integer layouts supported by range niches.
/// `I128` and non-integer/unbounded layouts deliberately return `None` in this selector.
fn integer_layout_bounds(layout: MirScalarLayout) -> Option<(i128, i128)> {
    match layout {
        MirScalarLayout::I8 => Some((i128::from(i8::MIN), i128::from(i8::MAX))),
        MirScalarLayout::I16 => Some((i128::from(i16::MIN), i128::from(i16::MAX))),
        MirScalarLayout::I32 => Some((i128::from(i32::MIN), i128::from(i32::MAX))),
        MirScalarLayout::I64 => Some((i128::from(i64::MIN), i128::from(i64::MAX))),
        MirScalarLayout::U8 => Some((0, i128::from(u8::MAX))),
        MirScalarLayout::U16 => Some((0, i128::from(u16::MAX))),
        MirScalarLayout::U32 => Some((0, i128::from(u32::MAX))),
        MirScalarLayout::U64 => Some((0, i128::from(u64::MAX))),
        // `Magnus` has no layout bounds (unbounded).
        MirScalarLayout::Bool
        | MirScalarLayout::I128
        | MirScalarLayout::U128
        | MirScalarLayout::F16
        | MirScalarLayout::Bf16
        | MirScalarLayout::F32
        | MirScalarLayout::F64
        | MirScalarLayout::Magnus
        | MirScalarLayout::Rational
        | MirScalarLayout::WideLimbs
        | MirScalarLayout::D64 => None,
    }
}

/// Find a common payload type when each nonempty variant has exactly one field.
///
/// Unit variants need no field. Equality includes `MirType`'s layout ID, avoiding a shared
/// carrier claim for physically distinct types. Return `None` if no payload exists, a variant
/// has multiple fields, or any payload types differ.
fn tagged_union_payload_ty(
    variants: &[DefId],
    payload_fields: &[MirEnumPayloadField],
) -> Option<MirType> {
    let mut payload_ty = None;
    for variant in variants {
        let mut fields = payload_fields
            .iter()
            .filter(|field| field.variant == *variant);
        let Some(field) = fields.next() else {
            continue;
        };
        if fields.next().is_some() {
            return None;
        }
        match payload_ty {
            Some(existing) if existing != field.ty => return None,
            Some(_) => {}
            None => payload_ty = Some(field.ty),
        }
    }
    payload_ty
}

/// Smallest unsigned tag layout for positions `0..variant_count`.
/// Zero variants also chooses `U8` via saturating subtraction; this helper does not validate
/// whether the enum has a usable variant list.
fn compact_enum_tag_layout(variant_count: usize) -> MirScalarLayout {
    let max_tag = variant_count.saturating_sub(1);
    if u8::try_from(max_tag).is_ok() {
        MirScalarLayout::U8
    } else if u16::try_from(max_tag).is_ok() {
        MirScalarLayout::U16
    } else if u32::try_from(max_tag).is_ok() {
        MirScalarLayout::U32
    } else {
        MirScalarLayout::U64
    }
}
