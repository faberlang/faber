//! Semantic type model and shared type table.
//!
//! This module defines the compiler's semantic type vocabulary after parsing
//! has turned source type syntax into compiler data. The [`TypeTable`] is the
//! shared store passed through collection, resolution, lowering, typecheck, and
//! later analyses so every `TypeId` in a semantic result points into one table.
//!
//! OWNERSHIP AND BOUNDARY
//! ======================
//! The table is data only: it interns, compares and classifies types, but
//! never reports diagnostics, reads files or runs tools — pass policy and
//! diagnostic emission live in `radix-semantic`. A table starts empty except
//! for seeded primitives, grows only by allocation (`intern` for types,
//! `intern_index` for index expressions), and is read by MIR lowering
//! and backends through immutable probes (`find_*`, `first_*`). Facts that
//! typecheck discovers and later phases consume by name (`variant_parent`,
//! `resolved_generic_calls`, the contract markers) travel on the table. The
//! serialized form for MIR images is [`TypeTableSnapshot`], rebuilt by
//! [`TypeTable::from_snapshot`]. Index terms ([`IndexExpr`], [`IndexId`]) live
//! in `crate::index`; width markers, type-sugar lowering and the widening
//! lattices live in `crate::numeric_width`; time precision in
//! `crate::instant_precision`.
//!
//! INVARIANTS AND FAILURES
//! =======================
//! `TypeId` and `IndexId` are meaningful only inside the table that allocated
//! them. Both arenas are append-only — nothing is removed or rewritten — which
//! is what keeps the `equals` / `is_assignable` / `find_equal` memos sound for
//! the table's lifetime. Cyclic alias chains fail closed (equality returns
//! `false`, nullable peeling returns `None`) instead of recursing forever;
//! resolution is expected to have rejected such cycles earlier, so a cycle
//! here indicates a corrupt table. Panics are limited to indexing failures —
//! an out-of-bounds arena id, or a primitive missing from a table not built
//! by [`TypeTable::new`] — and `from_snapshot` rejects corrupt snapshots
//! before rebuild.
//!
//! TYPE TABLE ROLE
//! ===============
//! `TypeId` is an arena index into one [`TypeTable`]. Within a table, `intern`
//! hash-conses on derived `PartialEq` so structurally identical shapes share one
//! id. Semantic [`TypeTable::equals`] still peels aliases and applies numeric
//! coercion, so matching ids are sufficient but not necessary for `type_equal`.
//!
//! NULLABILITY AND ESCAPES
//! =======================
//! Nullable value types are represented as `Option(T)` or `Union([... Nihil])`
//! depending on the source construct and lowering path. `ignotum` is separate:
//! it is an escape hatch for unknown values, not the nullable marker.
//!
//! ASSIGNABILITY
//! =============
//! Assignment is intentionally more permissive than equality. It allows
//! integer-to-float widening, values flowing into optional destinations, union
//! membership checks, and values flowing into `ignotum`. It does not allow
//! `ignotum` to flow out into a concrete type without an explicit narrowing or
//! cast elsewhere.
//!
//! UNION MEMBER DEDUP
//! ==================
//! Union lowering at alias-resolve and HIR annotation sites deduplicates members
//! with [`TypeTable::equals`], not `TypeId` identity. Whether a nullable union
//! collapses to `Option(T)` vs `Union([...])` is decided at those lowering
//! sites; MIR and backends treat that boundary as an upstream invariant.

use crate::DefId;
use crate::HirId;
use crate::index::{IndexExpr, IndexId};
use crate::instant_precision::{InstansPrecision, is_instans_assignable};
use crate::numeric_width::{BitsWidth, NumericWidth, WidthLowerIssue, is_numeric_assignable};
use handroll::{FxHashMap, FxHashSet};
use radix_lexer::Symbol as LexSymbol;
use serde::{Deserialize, Serialize};
use std::cell::RefCell;
use std::hash::{Hash, Hasher};

/// Arena index into a [`TypeTable`].
///
/// A `TypeId` is meaningful only with the table that created it. Do not compare
/// IDs from different tables. The inner `u32` is the position in that table's
/// arena; primitives are seeded first in a fixed order, so a primitive's id is
/// the same in every table built by [`TypeTable::new`] — every other id is
/// table-local.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TypeId(pub u32);

/// Per-analysis storage for semantic types.
///
/// The table preloads primitives so passes can cheaply request well-known
/// built-ins, then appends compound and inferred types as semantic information
/// becomes available. It deliberately exposes structural [`Self::equals`] and
/// [`Self::is_assignable`] helpers so callers do not need to know whether two
/// equivalent shapes were allocated at the same index.
#[derive(Clone)]
pub struct TypeTable {
    types: Vec<Type>,
    /// Content-addressed index for O(1) [`Self::intern`] lookup (hash-cons).
    /// Key is the structural [`Type`] (derived `PartialEq` / content hash).
    intern_map: FxHashMap<Type, TypeId>,
    indices: Vec<IndexExpr>,
    /// Symbolic index backing each associated-size value path.
    pub assoc_size_value_indices: FxHashMap<DefId, (DefId, IndexId)>,
    primitives: FxHashMap<Primitive, TypeId>,
    unspecified_shape: Option<IndexId>,
    /// Memoized `IndexExpr::Literal(1)` index used as the default interval step.
    /// Keeps `intervallum<T>` on one interned step so repeated calls hash-cons.
    interval_step_one: Option<IndexId>,
    /// Monotonic source for [`IndexExpr::Infer`] vars across lowering passes.
    next_index_var: u32,
    /// Monotonic source for [`GenericPolicyArg::Infer`] holes. Interior-mutable
    /// so inference-hole allocation needs only `&self` (identity is refused
    /// before codegen, so rollback is not required).
    next_policy_var: std::cell::Cell<u32>,
    /// Settled policy witnesses for projecting old inference slots into HIR snapshots.
    policy_solutions: FxHashMap<crate::policy_inference::PolicyVar, GenericPolicyArg>,
    /// Memo for [`Self::equals`] results by ordered `(TypeId, TypeId)` pair.
    /// Interior-mutable: `equals` takes `&self` and is pure over existing entries.
    equals_memo: RefCell<FxHashMap<(TypeId, TypeId), bool>>,
    /// Memo for [`Self::is_assignable`] results by directional `(from, to)` pair.
    ///
    /// The key is NOT canonicalized to a `(min, max)` order like
    /// [`Self::equals_memo`]: `is_assignable` is directional (widening, optional,
    /// and `ignotum`-sink rules are one-way), so `is_assignable(a, b)` and
    /// `is_assignable(b, a)` are distinct queries and must not share a memo entry.
    /// Interior-mutable: `is_assignable` takes `&self` and is pure over existing
    /// entries (the arena is append-only, so results cannot go stale).
    assignable_memo: RefCell<FxHashMap<(TypeId, TypeId), bool>>,
    /// Memo for [`Self::find_equal`] results by candidate [`Type`].
    ///
    /// Caches **positive** results only: once a candidate resolves to an arena
    /// entry, the append-only arena guarantees that match can never go stale.
    /// Misses are not cached — a later [`Self::intern`] may append a matching
    /// type, so a stale negative would be unsound. Cached ids are the first
    /// *semantic* match the linear scan returns (never an `intern_map` id), so
    /// callers render the same representative as the pre-memo scan.
    find_equal_memo: RefCell<FxHashMap<Type, TypeId>>,
    /// First interned [`Type::ModularWord`] width, if any.
    ///
    /// Updated on every `intern` that inserts a `ModularWord` when unset. Snapshot
    /// restore recomputes from the types arena so the flag stays consistent.
    first_modular_word: Option<NumericWidth>,
    /// First interned [`Type::Pages`] count, if any.
    ///
    /// Updated on every `intern` that inserts a `Pages` when unset. Snapshot
    /// restore recomputes from the types arena so the flag stays consistent.
    first_authored_pages: Option<IndexId>,
    /// First interned non-native integer width (`u1`..`u63`, `i2`..`i63` excluding
    /// `{8, 16, 32}`), if any. Snapshot restore recomputes from the types arena.
    first_authored_non_native_int: Option<NumericWidth>,
    /// First interned wide integer width (`> 64` bits), if any. Snapshot restore recomputes.
    first_wide_int: Option<NumericWidth>,
    /// First wide integer width interned through [`Self::intern`], if any.
    ///
    /// [`Self::inferred_int`] records inferred widths separately so diagnostics
    /// can prefer a source-authored marker when both are present.
    first_authored_wide_int: Option<NumericWidth>,
    /// First interned wide integer width above 128 bits (`> 128`), if any.
    first_over_128_int: Option<NumericWidth>,
    /// First source-authored integer wider than 128 bits.
    first_authored_over_128_int: Option<NumericWidth>,
    /// First interned wide raw-bits width (`> 64` bits), if any.
    first_wide_bits: Option<BitsWidth>,
    /// First interned wide raw-bits width above 128 bits (`> 128`), if any.
    first_over_128_bits: Option<BitsWidth>,
    /// Raw-bits widths interned through [`Self::intern`] (bit `W - 1` for
    /// `bits[W]`, `W ∈ 1..=64`). The `lista<b8>` the `octeti` word names is seeded
    /// without setting a bit, so a module that never writes a raw-bits type has none.
    authored_bits: u64,
    authored_page_width: bool,
    /// Inferred holes left without a type slot by a bare `{ field = value }`
    /// literal, which defaults to a record shaped by its fields.
    ///
    /// The parser marks the literal's `TypeFormLevel` so the checker can tell
    /// it from an explicit `_ { … }` hole. Transient per-analysis fact; never
    /// serialized into a [`TypeTableSnapshot`].
    default_record_holes: FxHashSet<u32>,
    /// Explicit `record<*>` holes, for which an empty field list has an
    /// unambiguous empty-record type. Bare `{}` remains context-dependent.
    default_empty_record_holes: FxHashSet<u32>,

    /// Parent enum definition for each variant constructor [`DefId`].
    ///
    /// Populated during typecheck so exhaustiveness and return-path passes can
    /// resolve imported enums whose variants are not declared in the local HIR.
    pub variant_parent: FxHashMap<DefId, DefId>,

    /// Complete resolved generic vectors for checked generic calls, in call
    /// checking order.
    ///
    /// Populated during typecheck (see [`ResolvedGenericCall`]) so consumers
    /// read the binding result instead of re-running inference.
    pub resolved_generic_calls: Vec<ResolvedGenericCall>,

    /// The implendum marked `@ radix contract "ordering"` (norma's
    /// `Orderable`) when this unit declares or imports it.
    ///
    /// Populated during typecheck so MIR lowering and backends recognize
    /// ordering bounds without re-reading annotations.
    pub ordering_contract: Option<DefId>,

    /// Selective import bindings that name the ordering contract. The
    /// compiler supplies that contract, so backends emit no import for them.
    pub ordering_contract_bindings: handroll::FxHashSet<DefId>,

    /// The implendum marked `@ radix contract "closing"` (norma's
    /// `Closable`) when this unit declares or imports it. `sermo` conforms
    /// without an `implet` clause.
    pub closing_contract: Option<DefId>,

    /// The implendum marked `@ radix contract "sinking"` (norma's `Sink`) when
    /// this unit declares or imports it.
    pub sinking_contract: Option<DefId>,

    /// Selective import bindings that name the sinking contract. The compiler
    /// supplies that contract, so backends emit no import for them.
    pub sinking_contract_bindings: handroll::FxHashSet<DefId>,

    /// Mangled function names (`<template>__<witnesses>`) for synthesized
    /// `field_walk_instance` functions, applied to HIR after typechecking.
    pub field_walk_instance_names: FxHashMap<DefId, String>,

    /// Mapping from each synthesized `field_walk_instance` [`DefId`] back to
    /// its source `field_walk_template` [`DefId`] so Faber re-emission can
    /// recover the template's original name at retargeted call sites.
    pub field_walk_instance_templates: FxHashMap<DefId, DefId>,

    /// Per-expression allowed conversion policy bitmasks recorded while
    /// typechecking unbounded `<via V>` conversion templates (`HirId.0` -> bitmask
    /// of accepted `ConversionPolicy::bit()` entries).
    ///
    /// Propagated across specialization clones so post-specialization validation
    /// checks bound words against the real conversion checker's verdicts.
    /// Transient per-analysis fact; never serialized into [`TypeTableSnapshot`].
    pub conversion_policy_verdicts: FxHashMap<u32, u16>,
    /// Semantic canonicalization maps for forwarded `<via P>` policy arguments
    /// at built-in intrinsic consumers (`sort`, `sorted`, `argsort`, `topk`,
    /// `bisect`, `scatter`), keyed by the call expression's `HirId.0`.
    ///
    /// Each entry maps an authored literal member in `P`'s declared domain to
    /// its canonical `KeywordId` resolved through the owning unit's active
    /// locale pack during typechecking, so downstream MIR monomorphization and
    /// package instantiation never hard-code locale spellings.
    /// Carried in portable snapshots for deferred MIR dispatch.
    pub forwarded_builtin_policy_words: FxHashMap<u32, Vec<(String, radix_lexer::KeywordId)>>,
    /// Validated lazy block-scaled contractions keyed by the HIR id of the
    /// `scaled` view expression, so AIR lowering reuses the checker's group
    /// proof (including dominating product equalities) without re-deriving it.
    /// Transient per-analysis fact; never serialized into [`TypeTableSnapshot`].
    pub scaled_contractions: FxHashMap<u32, Box<crate::scaled_contraction::ScaledContraction>>,
    /// Checked target-to-source axis maps for `.permute<T>()` calls, keyed by the receiver
    /// expression's `HirId.0`: `map[i]` names the receiver axis read by result axis `i`.
    /// Resolved once during typechecking, before specialization substitutes sizes, and
    /// propagated across specialization clones so AIR and MIR lowering read the same map.
    /// Transient per-analysis fact; never serialized into [`TypeTableSnapshot`].
    pub tensor_permutations: FxHashMap<u32, Vec<u8>>,
    /// Checked declaration-ordered axis domains for each `spatium` declaration (`DefId`).
    /// Populated during typechecking so constraints, methods, shape/capacity queries, and
    /// specialization read one shared domain model.
    /// Transient per-analysis fact; never serialized into [`TypeTableSnapshot`].
    pub space_domains: FxHashMap<DefId, crate::space::SpaceDomainSpec>,
    /// Normalized static membership predicates for [`SpaceRef::Refine`] spans `(start, end)`.
    /// Populated during typechecking so MIR lowering and `resolve_space_ref_domain*`
    /// preserve refinements across type aliases, return types, and specialization.
    /// Transient per-analysis fact; never serialized into [`TypeTableSnapshot`].
    pub space_refinements: FxHashMap<(u32, u32), crate::space::SpacePredicateExpr>,
}

/// Opaque serialized view of a [`TypeTable`] for MIR images.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TypeTableSnapshot {
    types: Vec<Type>,
    indices: Vec<IndexExpr>,
    /// Projection identity attached to synthetic size-value paths.
    #[serde(default)]
    assoc_size_value_indices: Vec<(DefId, DefId, IndexId)>,
    unspecified_shape: Option<IndexId>,
    next_index_var: u32,
    /// Raw-bits widths the source authored (bit `W - 1` for `bits[W]`, `W ∈ 1..=64`).
    /// The arena alone cannot tell an authored `b8` from the seeded `octeti` byte
    /// list, so the fact travels beside it.
    authored_bits: u64,
    authored_page_width: bool,
    /// `None` denotes a legacy snapshot with unknown provenance.
    #[serde(default)]
    authored_over_128_int: Option<AuthoredOver128Int>,
    #[serde(skip)]
    forwarded_builtin_policy_words: Vec<(u32, Vec<(String, radix_lexer::KeywordId)>)>,
    // Text-codec metadata only; the existing binary snapshot stays unchanged.
    #[serde(skip)]
    authored_wide_int: Option<Option<NumericWidth>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct AuthoredOver128Int {
    first: Option<NumericWidth>,
}

impl TypeTableSnapshot {
    /// Per-call authored-to-canonical policy maps in stable call order.
    pub fn forwarded_builtin_policy_words(
        &self,
    ) -> &[(u32, Vec<(String, radix_lexer::KeywordId)>)] {
        &self.forwarded_builtin_policy_words
    }

    /// Attach policy maps decoded from portable HIR.
    pub fn with_forwarded_builtin_policy_words(
        mut self,
        maps: Vec<(u32, Vec<(String, radix_lexer::KeywordId)>)>,
    ) -> Self {
        self.forwarded_builtin_policy_words = maps;
        self
    }

    /// Construct an unvalidated snapshot; `TypeTable::from_snapshot` validates its references.
    #[must_use]
    pub fn from_parts(
        types: Vec<Type>,
        indices: Vec<IndexExpr>,
        unspecified_shape: Option<IndexId>,
        next_index_var: u32,
        authored_bits: u64,
        authored_page_width: bool,
    ) -> Self {
        // Parts carry no provenance; conservatively treat wide arena entries as authored.
        let first = types.iter().find_map(TypeTable::over_128_int_width);
        Self {
            types,
            indices,
            assoc_size_value_indices: Vec::new(),
            forwarded_builtin_policy_words: Vec::new(),
            unspecified_shape,
            next_index_var,
            authored_bits,
            authored_page_width,
            authored_over_128_int: Some(AuthoredOver128Int { first }),
            authored_wide_int: None,
        }
    }

    /// Set the wide-integer provenance supplied by a snapshot codec.
    #[must_use]
    pub fn with_authored_over_128_int(mut self, first: Option<NumericWidth>) -> Self {
        self.authored_over_128_int = Some(AuthoredOver128Int { first });
        self
    }

    /// Wide-integer provenance, or `None` if the snapshot predates it.
    #[must_use]
    pub fn authored_over_128_int(&self) -> Option<Option<NumericWidth>> {
        self.authored_over_128_int.as_ref().map(|value| value.first)
    }

    /// Set the portable text codec's first authored wide integer (if any).
    #[must_use]
    pub fn with_authored_wide_int(mut self, first: Option<NumericWidth>) -> Self {
        self.authored_wide_int = Some(first);
        self
    }

    /// `None` denotes a legacy snapshot without this provenance.
    #[must_use]
    pub fn authored_wide_int(&self) -> Option<Option<NumericWidth>> {
        self.authored_wide_int
    }

    /// First wide integer in the arena, regardless of provenance.
    #[must_use]
    pub fn first_over_128_int(&self) -> Option<NumericWidth> {
        self.types.iter().find_map(TypeTable::over_128_int_width)
    }

    /// Raw authored bits width mask.
    #[must_use]
    pub fn authored_bits(&self) -> u64 {
        self.authored_bits
    }

    /// Cached unspecified shape index, if present.
    #[must_use]
    pub fn unspecified_shape(&self) -> Option<IndexId> {
        self.unspecified_shape
    }

    /// Next index inference variable number.
    #[must_use]
    pub fn next_index_var(&self) -> u32 {
        self.next_index_var
    }

    /// Whether a page-width bit type was authored.
    #[must_use]
    pub fn authored_page_width(&self) -> bool {
        self.authored_page_width
    }

    /// Number of types in the snapshot arena: the count a table rebuilt from
    /// this snapshot has before any new interning.
    #[must_use]
    pub fn type_count(&self) -> usize {
        self.types.len()
    }

    /// Read-only access to the type arena for referential integrity walks.
    #[must_use]
    pub fn types(&self) -> &[Type] {
        &self.types
    }

    /// Read-only access to the index-expression arena for referential integrity walks.
    #[must_use]
    pub fn indices(&self) -> &[IndexExpr] {
        &self.indices
    }

    /// Size-value path, generic base, and symbolic index triples in path order.
    #[must_use]
    pub fn assoc_size_value_indices(&self) -> &[(DefId, DefId, IndexId)] {
        &self.assoc_size_value_indices
    }

    /// Attach decoded size-value identities; `from_snapshot` validates them.
    #[must_use]
    pub fn with_assoc_size_value_indices(mut self, rows: Vec<(DefId, DefId, IndexId)>) -> Self {
        self.assoc_size_value_indices = rows;
        self
    }

    /// Re-intern type- and index-parameter symbols through `remap`, slot-in-place.
    ///
    /// Both parameter forms live in the semantic type table but their `Symbol` values belong to
    /// the source interner. Rehoming the interner without this pass can make a generic metadata
    /// parameter resolve to an unrelated spelling in the destination interner while type IDs
    /// still point at the source symbols.
    pub fn remap_param_symbols(&mut self, mut remap: impl FnMut(LexSymbol) -> LexSymbol) {
        for ty in &mut self.types {
            if let Type::Param(symbol) = ty {
                *symbol = remap(*symbol);
            }
        }
        for index in &mut self.indices {
            if let IndexExpr::Param(symbol) = index {
                *symbol = remap(*symbol);
            }
        }
    }

    /// Re-intern `Type::Record` field-name symbols through `remap`,
    /// slot-in-place.
    ///
    /// Record field identities live in this arena (not in a side metadata
    /// map), so a cross-interner merge remaps them here: every `TypeId`
    /// keeps its slot, and a table rebuilt from the mutated snapshot
    /// resolves every pre-remap `TypeId` to the same (re-interned) type.
    /// `remap` decides per symbol; returning the input unchanged (the
    /// generated-identity-token guard) leaves the symbol untouched.
    pub fn remap_record_field_symbols(&mut self, mut remap: impl FnMut(LexSymbol) -> LexSymbol) {
        for ty in &mut self.types {
            if let Type::Record(fields) = ty {
                *fields = std::mem::take(fields)
                    .into_iter()
                    .map(|(name, field_ty)| (remap(name), field_ty))
                    .collect();
            }
        }
    }
}

/// Primitives every table seeds in [`TypeTable::new`] and requires when
/// rebuilding from a snapshot.
///
/// Order is the seeding order; primitive `TypeId`s are assigned by first
/// intern, so it also fixes their ids in a freshly built table.
const REQUIRED_PRIMITIVES: [Primitive; 18] = [
    Primitive::String,
    Primitive::Int,
    Primitive::Float,
    Primitive::Bool,
    Primitive::None,
    Primitive::Void,
    Primitive::Never,
    Primitive::Unknown,
    Primitive::Bytes,
    Primitive::Regex,
    Primitive::Match,
    Primitive::Json,
    Primitive::Value,
    Primitive::Ascii,
    Primitive::Instant,
    Primitive::Signed,
    Primitive::Unsigned,
    Primitive::Decimal,
];

impl TypeTable {
    /// Create a table with every primitive seeded and nothing else.
    ///
    /// Seeding runs in a fixed order, so the same primitive gets the same id
    /// in every table built this way; compound ids are table-local from there
    /// on.
    #[must_use]
    pub fn new() -> Self {
        let mut table = Self {
            types: Vec::new(),
            intern_map: FxHashMap::default(),
            indices: Vec::new(),
            assoc_size_value_indices: FxHashMap::default(),
            primitives: FxHashMap::default(),
            unspecified_shape: None,
            interval_step_one: None,
            next_index_var: 0,
            next_policy_var: std::cell::Cell::new(0),
            policy_solutions: FxHashMap::default(),
            equals_memo: RefCell::new(FxHashMap::default()),
            assignable_memo: RefCell::new(FxHashMap::default()),
            find_equal_memo: RefCell::new(FxHashMap::default()),
            first_modular_word: None,
            first_authored_pages: None,
            first_authored_non_native_int: None,
            first_wide_int: None,
            first_authored_wide_int: None,
            first_over_128_int: None,
            first_authored_over_128_int: None,
            first_wide_bits: None,
            first_over_128_bits: None,
            authored_bits: 0,
            authored_page_width: false,
            default_record_holes: FxHashSet::default(),
            default_empty_record_holes: FxHashSet::default(),
            variant_parent: FxHashMap::default(),
            resolved_generic_calls: Vec::new(),
            ordering_contract: None,
            ordering_contract_bindings: handroll::FxHashSet::default(),
            closing_contract: None,
            sinking_contract: None,
            sinking_contract_bindings: handroll::FxHashSet::default(),
            field_walk_instance_names: FxHashMap::default(),
            field_walk_instance_templates: FxHashMap::default(),
            conversion_policy_verdicts: FxHashMap::default(),
            forwarded_builtin_policy_words: FxHashMap::default(),
            scaled_contractions: FxHashMap::default(),
            tensor_permutations: FxHashMap::default(),
            space_domains: FxHashMap::default(),
            space_refinements: FxHashMap::default(),
        };

        for prim in REQUIRED_PRIMITIVES {
            let id = table.intern(Type::Primitive(prim));
            table.primitives.insert(prim, id);
        }

        table
    }

    /// Store a type in this table and return its local `TypeId`.
    ///
    /// Structurally equal types canonicalize to a single `TypeId` so that
    /// representation identity implies semantic equality. Lookup is O(1) via
    /// the content-addressed `Self::intern_map` (hash-cons). Identity uses
    /// derived `PartialEq` (strict structural, not [`equals`](Self::equals))
    /// because alias peeling and numeric coercion must not collapse distinct
    /// representations into one entry.
    ///
    /// Union and intersection members are sorted by `TypeId` ordinal before
    /// insertion so member-order-insensitive shapes share one arena entry.
    #[allow(clippy::cast_possible_truncation)]
    pub fn intern(&mut self, ty: Type) -> TypeId {
        if self.first_authored_wide_int.is_none()
            && let Some(width) = Self::wide_int_width(&ty)
        {
            self.first_authored_wide_int = Some(width);
        }
        if self.first_authored_over_128_int.is_none()
            && let Some(width) = Self::over_128_int_width(&ty)
        {
            self.first_authored_over_128_int = Some(width);
        }
        if let Type::Bits(width) = &ty {
            self.authored_bits |= Self::bits_mask(*width);
            self.authored_page_width |= *width == BitsWidth::Width(1024);
            if width.is_wide() && self.first_wide_bits.is_none() {
                self.first_wide_bits = Some(*width);
            }
            if width.is_over_128() && self.first_over_128_bits.is_none() {
                self.first_over_128_bits = Some(*width);
            }
        }
        self.intern_unmarked(ty)
    }

    /// Whether the page-block width was interned through the authored path.
    #[must_use]
    pub fn authored_page_width(&self) -> bool {
        self.authored_page_width
    }

    /// Intern the compiler-generated page-block carrier without marking it authored.
    pub fn page_block_carrier(&mut self) -> TypeId {
        self.intern_unmarked(Type::Bits(BitsWidth::Width(1024)))
    }

    // One `authored_bits` flag per raw-bits width `1..=64`: bit `W - 1`.
    const fn bits_mask(width: BitsWidth) -> u64 {
        let bits = width.bits();
        if bits >= 1 && bits <= 64 {
            1_u64 << (bits - 1)
        } else {
            0
        }
    }

    /// The narrowest raw-bits width a module wrote through [`Self::intern`],
    /// `None` when only the `octeti` byte list (or nothing) names one. O(1)
    /// probe used by backend rejection.
    #[must_use]
    pub fn first_authored_bits(&self) -> Option<BitsWidth> {
        if self.authored_bits != 0 {
            let width = u16::try_from(self.authored_bits.trailing_zeros() + 1).ok()?;
            return BitsWidth::from_bits(width);
        }
        self.first_wide_bits
    }

    /// The narrowest non-byte-aligned raw-bits width (`bits[1]`..`bits[63]` excluding
    /// `8`, `16`, `32`) or wide raw-bits width (`> 64`) a module wrote through [`Self::intern`],
    /// or `None` when only `b8`, `b16`, `b32`, `b64` were authored. O(1) probe.
    #[must_use]
    pub fn first_non_byte_bits(&self) -> Option<BitsWidth> {
        const BYTE_MASK: u64 = (1_u64 << 7) | (1_u64 << 15) | (1_u64 << 31) | (1_u64 << 63);
        let non_byte = self.authored_bits & !BYTE_MASK;
        if non_byte != 0 {
            let width = u16::try_from(non_byte.trailing_zeros() + 1).ok()?;
            return BitsWidth::from_bits(width);
        }
        self.first_wide_bits
    }

    /// First interned wide raw-bits width (`> 64` bits), if any.
    #[must_use]
    pub fn first_wide_bits(&self) -> Option<BitsWidth> {
        self.first_wide_bits
    }

    /// First interned wide raw-bits width above 128 bits (`> 128`), if any.
    #[must_use]
    pub fn first_over_128_bits(&self) -> Option<BitsWidth> {
        self.first_over_128_bits
    }

    /// First non-byte-aligned raw-bits width excluding `{8, 16, 32, 64, 128}` (for targets
    /// like Rust that admit `b8`, `b16`, `b32`, `b64`, and `b128`).
    #[must_use]
    pub fn first_non_byte_up_to_128_bits(&self) -> Option<BitsWidth> {
        const BYTE_MASK: u64 = (1_u64 << 7) | (1_u64 << 15) | (1_u64 << 31) | (1_u64 << 63);
        let non_byte = self.authored_bits & !BYTE_MASK;
        if non_byte != 0 {
            let width = u16::try_from(non_byte.trailing_zeros() + 1).ok()?;
            return BitsWidth::from_bits(width);
        }
        let first_wide = self.first_wide_bits?;
        if first_wide.bits_u16() < 128 {
            return Some(first_wide);
        }
        self.types.iter().find_map(|ty| match ty {
            Type::Bits(width) if width.bits_u16() > 64 && width.bits_u16() < 128 => Some(*width),
            _ => None,
        })
    }

    /// Intern without recording an authored raw-bits width.
    ///
    /// [`Self::intern`] marks `authored_bits` so device gates can tell a
    /// source-written `bN` marker from compiler-seeded bits; the seeded byte
    /// element of the `octeti` list goes through here. Also records the first
    /// interned modular-word width for the O(1) backend probe.
    #[allow(clippy::cast_possible_truncation)]
    fn intern_unmarked(&mut self, ty: Type) -> TypeId {
        let ty = Self::canonicalize_for_intern(ty);
        if let Some(&id) = self.intern_map.get(&ty) {
            return id;
        }
        if self.first_modular_word.is_none()
            && let Type::ModularWord(width) = &ty
        {
            self.first_modular_word = Some(*width);
        }
        if self.first_authored_pages.is_none()
            && let Type::Pages { count } = &ty
        {
            self.first_authored_pages = Some(*count);
        }
        if self.first_authored_non_native_int.is_none()
            && let Some(width) = Self::non_native_int_width(&ty)
        {
            self.first_authored_non_native_int = Some(width);
        }
        if self.first_wide_int.is_none()
            && let Some(width) = Self::wide_int_width(&ty)
        {
            self.first_wide_int = Some(width);
        }
        if self.first_over_128_int.is_none()
            && let Some(width) = Self::over_128_int_width(&ty)
        {
            self.first_over_128_int = Some(width);
        }
        if self.first_wide_bits.is_none()
            && let Type::Bits(width) = &ty
            && width.is_wide()
        {
            self.first_wide_bits = Some(*width);
        }
        if self.first_over_128_bits.is_none()
            && let Type::Bits(width) = &ty
            && width.is_over_128()
        {
            self.first_over_128_bits = Some(*width);
        }
        let id = TypeId(self.types.len() as u32);
        self.types.push(ty.clone());
        self.intern_map.insert(ty, id);
        id
    }

    /// Width of the first interned modular-word type, if any.
    ///
    /// O(1) probe used by backend rejection.
    #[must_use]
    pub fn first_modular_word_width(&self) -> Option<NumericWidth> {
        self.first_modular_word
    }

    /// Page count of the first interned [`Type::Pages`] type, if any.
    ///
    /// O(1) probe used by backend rejection (`pages_gate`).
    #[must_use]
    pub fn first_authored_pages(&self) -> Option<IndexId> {
        self.first_authored_pages
    }

    fn non_native_int_width(ty: &Type) -> Option<NumericWidth> {
        match ty {
            Type::SizedNumeric(Primitive::Int, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width)
            | Type::RangedInt { width, .. }
            | Type::WitnessRangedInt { width, .. }
                if width.is_non_native_int() =>
            {
                Some(*width)
            }
            _ => None,
        }
    }

    fn wide_int_width(ty: &Type) -> Option<NumericWidth> {
        match ty {
            Type::SizedNumeric(Primitive::Int, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width)
            | Type::RangedInt { width, .. }
            | Type::WitnessRangedInt { width, .. }
                if width.is_wide_int() =>
            {
                Some(*width)
            }
            _ => None,
        }
    }

    fn over_128_int_width(ty: &Type) -> Option<NumericWidth> {
        match ty {
            Type::SizedNumeric(Primitive::Int, width)
            | Type::ModularWord(width)
            | Type::SaturatingWord(width)
            | Type::RangedInt { width, .. }
            | Type::WitnessRangedInt { width, .. }
                if width.is_over_128_int() =>
            {
                Some(*width)
            }
            _ => None,
        }
    }

    /// First interned non-native integer width (`u1`..`u63`, `i2`..`i63` excluding
    /// `{8, 16, 32}`), if any.
    ///
    /// O(1) probe used by backend rejection (`non_native_int_gate`).
    #[must_use]
    pub fn first_authored_non_native_int(&self) -> Option<NumericWidth> {
        self.first_authored_non_native_int
    }

    /// First interned wide integer width (`> 64` bits), if any.
    #[must_use]
    pub fn first_wide_int(&self) -> Option<NumericWidth> {
        self.first_wide_int
    }

    /// First wide integer width the source authored, ignoring inferred
    /// arithmetic intermediates.
    #[must_use]
    pub fn first_authored_wide_int(&self) -> Option<NumericWidth> {
        self.first_authored_wide_int
    }

    /// First source-authored integer wider than 128 bits, ignoring inferred widths.
    #[must_use]
    pub fn first_authored_over_128_int(&self) -> Option<NumericWidth> {
        self.first_authored_over_128_int
    }

    /// First interned wide integer width above 128 bits (`> 128`), if any.
    #[must_use]
    pub fn first_over_128_int(&self) -> Option<NumericWidth> {
        self.first_over_128_int
    }

    /// First integer family outside the exact signed host intermediate carrier.
    #[must_use]
    pub fn first_unsupported_exact_int(&self) -> Option<NumericWidth> {
        self.types.iter().find_map(|ty| match ty {
            Type::SizedNumeric(Primitive::Int, NumericWidth::Inf) => Some(NumericWidth::Inf),
            Type::SizedNumeric(Primitive::Int, NumericWidth::SignedBits(65..=128)) => None,
            _ => Self::wide_int_width(ty),
        })
    }

    /// First interned [`Type::PolicyFloat`] cell, if any.
    ///
    /// Linear scan used by backend gates: a target without a policy-float
    /// lowering fails closed on the presence of a cell, each with its own
    /// named issue.
    #[must_use]
    pub fn first_policy_float(&self) -> Option<(FloatPolicy, NumericWidth)> {
        self.types.iter().find_map(|ty| match ty {
            Type::PolicyFloat(policy, width) => Some((*policy, *width)),
            _ => None,
        })
    }

    /// First interned [`Type::SaturatingWord`] width, if any.
    ///
    /// Linear scan used by backend rejection (targets without a clamp lowering).
    #[must_use]
    pub fn first_saturating_word_width(&self) -> Option<NumericWidth> {
        self.types.iter().find_map(|ty| match ty {
            Type::SaturatingWord(width) => Some(*width),
            _ => None,
        })
    }

    /// Normalize a type for hash-cons insertion without changing semantic meaning.
    fn canonicalize_for_intern(ty: Type) -> Type {
        match ty {
            Type::Union(mut members) => {
                members.sort_unstable_by_key(|id| id.0);
                Type::Union(members)
            }
            Type::Intersection(mut members) => {
                members.sort_unstable_by_key(|id| id.0);
                Type::Intersection(members)
            }
            other => other,
        }
    }

    /// Find an existing interned type by exact structural identity (the
    /// read-only twin of [`Self::intern`]).
    ///
    /// Unlike [`Self::find_equal`], this probes `intern_map` directly without
    /// peeling `Type::Alias` or applying numeric coercion, so immutable
    /// callers recover the exact `TypeId` that [`Self::intern`] produced.
    #[must_use]
    pub fn find_interned(&self, candidate: &Type) -> Option<TypeId> {
        match candidate {
            Type::Union(_) | Type::Intersection(_) => {
                let canonical = Self::canonicalize_for_intern(candidate.clone());
                self.intern_map.get(&canonical).copied()
            }
            _ => self.intern_map.get(candidate).copied(),
        }
    }

    /// Find an existing interned type that is semantically equal to `candidate`.
    ///
    /// Uses [`equals`](Self::equals) for comparison so alias peeling and numeric
    /// coercion are honored. Callers that hold `&TypeTable` (immutable) and
    /// cannot call [`intern`](Self::intern) use this to locate the canonical
    /// entry for a candidate constructed from existing child `TypeId`s.
    ///
    /// Results are memoized per candidate (**positive only**): the first
    /// semantic match is cached, so repeated queries for the same shape return
    /// O(1). The cache is valid for the lifetime of the table — the arena is
    /// append-only, so a cached match can never go stale. Misses are not cached
    /// because a later [`Self::intern`] may append a matching type.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn find_equal(&self, candidate: &Type) -> Option<TypeId> {
        // Shared probe borrow is scoped to this `if let`; it is dropped before
        // any mutable borrow below, and `type_equal` never re-enters
        // `find_equal`, so there is no `RefCell` double-borrow or reentrancy.
        if let Some(&cached) = self.find_equal_memo.borrow().get(candidate) {
            return Some(cached);
        }
        let found = self.types.iter().enumerate().find_map(|(index, existing)| {
            self.type_equal(existing, candidate)
                .then_some(TypeId(index as u32))
        });
        if let Some(id) = found {
            self.find_equal_memo
                .borrow_mut()
                .insert(candidate.clone(), id);
        }
        found
    }

    /// The interned type at `id`.
    ///
    /// # Panics
    ///
    /// Panics when `id` is out of bounds for this table. Ids come from this
    /// table's own allocation or from a validated snapshot, so a panic here
    /// means a foreign table's id or a corrupt one.
    #[must_use]
    pub fn get(&self, id: TypeId) -> &Type {
        &self.types[id.0 as usize]
    }

    /// Read-only access to the complete type arena, in stable `TypeId` order.
    #[must_use]
    pub fn types(&self) -> &[Type] {
        &self.types
    }

    /// Mark `var` as an inferred hole that a bare `{ field = value }` literal
    /// left without a type slot. The checker reads the mark to default the
    /// hole to a record shaped by the literal's fields.
    pub fn mark_default_record_hole(&mut self, var: InferVar) {
        self.default_record_holes.insert(var.0);
    }

    /// Whether `ty` is an inference hole marked by a bare `{ field = value }`
    /// literal (see [`Self::mark_default_record_hole`]). An explicit `_ { … }`
    /// hole is unmarked and keeps failing closed without an expected type.
    #[must_use]
    pub fn is_default_record_hole(&self, ty: TypeId) -> bool {
        matches!(self.get(ty), Type::Infer(var) if self.default_record_holes.contains(&var.0))
    }

    /// Whether `ty` is an inference hole marked by an explicit `record<*>`
    /// constructor, so its empty field list can infer the empty record type.
    #[must_use]
    pub fn is_default_empty_record_hole(&self, ty: TypeId) -> bool {
        matches!(self.get(ty), Type::Infer(var) if self.default_empty_record_holes.contains(&var.0))
    }

    /// Mark `var` as an explicit `record<*>` inference hole. Its empty field
    /// list uniquely determines the empty record type, unlike bare `{}`.
    pub fn mark_default_empty_record_hole(&mut self, var: InferVar) {
        self.default_empty_record_holes.insert(var.0);
    }

    /// Number of interned types, including the seeded primitives.
    #[must_use]
    pub fn type_count(&self) -> usize {
        self.types.len()
    }

    /// Capture the table-local semantic type arena for MIR image execution.
    #[must_use]
    pub fn snapshot(&self) -> TypeTableSnapshot {
        let mut projections: Vec<_> = self
            .assoc_size_value_indices
            .iter()
            .map(|(&path, &(base, index))| (path, base, index))
            .collect();
        projections.sort_by_key(|(path, _, _)| path.0);
        let mut policy_words: Vec<_> = self
            .forwarded_builtin_policy_words
            .iter()
            .map(|(&id, words)| (id, words.clone()))
            .collect();
        policy_words.sort_by_key(|(id, _)| *id);
        TypeTableSnapshot {
            forwarded_builtin_policy_words: policy_words,
            types: self.types.clone(),
            indices: self.indices.clone(),
            assoc_size_value_indices: projections,
            unspecified_shape: self.unspecified_shape,
            next_index_var: self.next_index_var,
            authored_bits: self.authored_bits,
            authored_page_width: self.authored_page_width,
            authored_over_128_int: Some(AuthoredOver128Int {
                first: self.first_authored_over_128_int,
            }),
            authored_wide_int: None,
        }
    }

    /// Retain the witnesses from a successful typecheck of this arena.
    pub fn record_policy_solutions(
        &mut self,
        inference: &crate::policy_inference::PolicyInference,
    ) {
        for index in 0..self.next_policy_var.get() {
            let var = crate::policy_inference::PolicyVar::from_index(index as usize);
            if let Some(witness @ (GenericPolicyArg::Policy(_) | GenericPolicyArg::Param(_))) =
                inference.witness(var)
            {
                self.policy_solutions.insert(var, witness);
            }
        }
    }

    /// Snapshot the full arena, substituting proven policy witnesses in old
    /// instantiation slots. The live arena remains append-only and the wire
    /// keeps every existing ID. Genuinely unsolved slots are left untouched.
    #[must_use]
    pub fn snapshot_with_resolved_policies(&self) -> TypeTableSnapshot {
        let mut snapshot = self.snapshot();
        if !self.policy_solutions.is_empty() {
            for ty in &mut snapshot.types {
                if let Type::Applied(_, arguments) = ty {
                    for argument in arguments {
                        if let AppliedArg::Policy(GenericPolicyArg::Infer(var)) = argument
                            && let Some(&witness) = self.policy_solutions.get(var)
                        {
                            *argument = AppliedArg::Policy(witness);
                        }
                    }
                }
            }
        }
        snapshot
    }

    /// Rebuild a type table from a serialized MIR image snapshot.
    ///
    /// # Errors
    ///
    /// Returns an error if a required primitive type is missing or the
    /// unspecified-shape index is out of bounds or mis-typed.
    #[allow(clippy::cast_possible_truncation)]
    pub fn from_snapshot(snapshot: TypeTableSnapshot) -> Result<Self, String> {
        if let Some(Some(width)) = snapshot.authored_over_128_int()
            && (!width.is_over_128_int()
                || !snapshot
                    .types
                    .iter()
                    .any(|ty| Self::over_128_int_width(ty) == Some(width)))
        {
            return Err("authored wide integer is absent from the type arena".to_owned());
        }
        let mut primitives = FxHashMap::default();
        for (index, ty) in snapshot.types.iter().enumerate() {
            if let Type::Primitive(prim) = ty {
                primitives.insert(*prim, TypeId(index as u32));
            }
        }
        for prim in REQUIRED_PRIMITIVES {
            if !primitives.contains_key(&prim) {
                return Err(format!("missing primitive type {prim:?}"));
            }
        }
        if let Some(shape) = snapshot.unspecified_shape {
            let Some(expr) = snapshot.indices.get(shape.0 as usize) else {
                return Err("unspecified shape index is out of bounds".to_owned());
            };
            if !matches!(expr, IndexExpr::Unspecified) {
                return Err(
                    "unspecified shape index does not reference an unspecified shape".to_owned(),
                );
            }
        }
        let types_len = snapshot.types.len();
        let indices_len = snapshot.indices.len();
        for (index, ty) in snapshot.types.iter().enumerate() {
            if !type_refs_in_bounds(ty, types_len, indices_len) {
                return Err(format!(
                    "snapshot type {index} references an out-of-bounds TypeId or IndexId"
                ));
            }
        }
        for (index, expr) in snapshot.indices.iter().enumerate() {
            if !index_refs_in_bounds(expr, indices_len) {
                return Err(format!(
                    "snapshot index {index} references an out-of-bounds IndexId"
                ));
            }
        }
        let mut assoc_size_value_indices = FxHashMap::default();
        for &(path, base, index) in &snapshot.assoc_size_value_indices {
            if path.0 == 0
                || base.0 == 0
                || path == DefId::INVALID
                || base == DefId::INVALID
                || !matches!(
                    snapshot.indices.get(index.0 as usize),
                    Some(IndexExpr::Param(_))
                )
                || assoc_size_value_indices
                    .insert(path, (base, index))
                    .is_some()
            {
                return Err("invalid associated-size value projection in snapshot".to_owned());
            }
        }
        let mut intern_map = FxHashMap::default();
        let mut first_modular_word = None;
        let mut first_authored_pages = None;
        let mut first_authored_non_native_int = None;
        let mut first_wide_int = None;
        let mut first_authored_wide_int = None;
        let mut first_over_128_int = None;
        let mut first_wide_bits = None;
        let mut first_over_128_bits = None;
        // The arena cannot tell an authored `b8` from the seeded `octeti` byte
        // list, so the snapshot carries which widths were authored.
        let authored_bits = snapshot.authored_bits;
        let authored_page_width = snapshot.authored_page_width;
        for (index, ty) in snapshot.types.iter().enumerate() {
            // First occupancy wins — matches historical linear-scan first match.
            intern_map.entry(ty.clone()).or_insert(TypeId(index as u32));
            if first_modular_word.is_none()
                && let Type::ModularWord(width) = ty
            {
                first_modular_word = Some(*width);
            }
            if first_authored_pages.is_none()
                && let Type::Pages { count } = ty
            {
                first_authored_pages = Some(*count);
            }
            if first_authored_non_native_int.is_none()
                && let Some(width) = Self::non_native_int_width(ty)
            {
                first_authored_non_native_int = Some(width);
            }
            if first_wide_int.is_none()
                && let Some(width) = Self::wide_int_width(ty)
            {
                first_wide_int = Some(width);
                // A snapshot's arena cannot tell an authored wide width from an
                // inferred one; refuse conservatively with the authored probe.
                first_authored_wide_int = Some(width);
            }
            if first_over_128_int.is_none()
                && let Some(width) = Self::over_128_int_width(ty)
            {
                first_over_128_int = Some(width);
            }
            if first_wide_bits.is_none()
                && let Type::Bits(width) = ty
                && width.is_wide()
            {
                first_wide_bits = Some(*width);
            }
            if first_over_128_bits.is_none()
                && let Type::Bits(width) = ty
                && width.is_over_128()
            {
                first_over_128_bits = Some(*width);
            }
        }
        if let Some(first) = snapshot.authored_wide_int {
            if let Some(width) = first
                && !snapshot
                    .types
                    .iter()
                    .any(|ty| Self::wide_int_width(ty) == Some(width))
            {
                return Err("snapshot authored-wide width is absent from the type arena".to_owned());
            }
            first_authored_wide_int = first;
        }
        let interval_step_one = snapshot
            .indices
            .iter()
            .position(|expr| matches!(expr, IndexExpr::Literal(1)))
            .map(|index| IndexId(index as u32));
        Ok(Self {
            types: snapshot.types,
            intern_map,
            indices: snapshot.indices,
            assoc_size_value_indices,
            primitives,
            unspecified_shape: snapshot.unspecified_shape,
            interval_step_one,
            next_index_var: snapshot.next_index_var,
            next_policy_var: std::cell::Cell::new(0),
            policy_solutions: FxHashMap::default(),
            equals_memo: RefCell::new(FxHashMap::default()),
            assignable_memo: RefCell::new(FxHashMap::default()),
            find_equal_memo: RefCell::new(FxHashMap::default()),
            first_modular_word,
            first_authored_pages,
            first_authored_non_native_int,
            first_wide_int,
            first_authored_wide_int,
            first_over_128_int,
            first_authored_over_128_int: snapshot
                .authored_over_128_int
                .map_or(first_over_128_int, |value| value.first),
            first_wide_bits,
            first_over_128_bits,
            authored_bits,
            authored_page_width,
            default_record_holes: FxHashSet::default(),
            default_empty_record_holes: FxHashSet::default(),
            variant_parent: FxHashMap::default(),
            resolved_generic_calls: Vec::new(),
            ordering_contract: None,
            ordering_contract_bindings: handroll::FxHashSet::default(),
            closing_contract: None,
            sinking_contract: None,
            sinking_contract_bindings: handroll::FxHashSet::default(),
            field_walk_instance_names: FxHashMap::default(),
            field_walk_instance_templates: FxHashMap::default(),
            conversion_policy_verdicts: FxHashMap::default(),
            forwarded_builtin_policy_words: snapshot
                .forwarded_builtin_policy_words
                .into_iter()
                .collect(),
            scaled_contractions: FxHashMap::default(),
            tensor_permutations: FxHashMap::default(),
            space_domains: FxHashMap::default(),
            space_refinements: FxHashMap::default(),
        })
    }

    /// The seeded id of `prim`.
    ///
    /// Every [`Primitive`] variant is interned by [`Self::new`] and required
    /// by [`Self::from_snapshot`], so on any well-formed table the lookup is
    /// total and the id is stable across tables built the same way.
    ///
    /// # Panics
    ///
    /// Panics if the primitive was never seeded, which cannot happen on a
    /// table built through [`Self::new`] or [`Self::from_snapshot`].
    #[must_use]
    pub fn primitive(&self, prim: Primitive) -> TypeId {
        self.primitives[&prim]
    }

    /// Intern one compiler-owned tensor edge-policy marker type. These marker
    /// types select `limes` behavior and have no runtime value representation.
    pub fn tensor_edge_policy(&mut self, policy: BuiltinTensorEdgePolicy) -> TypeId {
        self.intern(Type::TensorEdgePolicy(policy))
    }

    /// Read a builtin edge-policy marker from a type identity, peeling aliases.
    #[must_use]
    pub fn tensor_edge_policy_kind(&self, id: TypeId) -> Option<BuiltinTensorEdgePolicy> {
        let mut resolved = id;
        let mut seen = FxHashSet::default();
        while let Type::Alias(_, inner) = self.get(resolved) {
            if !seen.insert(resolved) {
                return None;
            }
            resolved = *inner;
        }
        match self.get(resolved) {
            Type::TensorEdgePolicy(policy) => Some(*policy),
            _ => None,
        }
    }

    /// Whether a type contains a compiler-owned policy marker anywhere in its
    /// value shape. Such markers may select intrinsic behavior but cannot be
    /// stored, passed as values, or nested inside runtime payloads.
    #[must_use]
    pub fn contains_tensor_edge_policy(&self, id: TypeId) -> bool {
        fn visit(types: &TypeTable, id: TypeId, seen: &mut FxHashSet<TypeId>) -> bool {
            if !seen.insert(id) {
                return false;
            }
            let child = |child, seen: &mut FxHashSet<TypeId>| visit(types, child, seen);
            match types.get(id) {
                Type::TensorEdgePolicy(_) => true,
                Type::Array(inner)
                | Type::Queue(inner)
                | Type::Stack(inner)
                | Type::Set(inner)
                | Type::Promise(inner)
                | Type::Cursor(inner)
                | Type::Atomic(inner)
                | Type::Complex(inner)
                | Type::Range(inner, _)
                | Type::Option(inner)
                | Type::Ref(_, inner)
                | Type::Alias(_, inner) => child(*inner, seen),
                Type::BoundedArray { element, .. }
                | Type::RangedArray { element, .. }
                | Type::BoundedQueue { element, .. }
                | Type::BoundedStack { element, .. }
                | Type::Heap { element, .. }
                | Type::Tensor(element, _)
                | Type::Vector(element, _)
                | Type::Matrix(element, _)
                | Type::Sparse(element, _) => child(*element, seen),
                Type::Map(key, value)
                | Type::Ledger(key, value)
                | Type::PromiseFailable(key, value)
                | Type::AsyncCursor(key, value) => child(*key, seen) || child(*value, seen),
                Type::Record(fields) => fields.values().any(|field| child(*field, seen)),
                Type::Func(sig) => {
                    child(sig.ret, seen)
                        || sig.err.is_some_and(|err| child(err, seen))
                        || sig.params.iter().any(|param| child(param.ty, seen))
                        || sig.type_params.iter().any(|param| {
                            matches!(&param.default, Some(SemanticGenericParamDefault::Type(ty)) if child(*ty, seen))
                        })
                }
                Type::Applied(base, args) => {
                    child(*base, seen)
                        || args.iter().any(|arg| {
                            matches!(arg, AppliedArg::Type(ty) if child(*ty, seen))
                        })
                }
                Type::Union(members) | Type::Tuple(members) | Type::Intersection(members) => {
                    members.iter().any(|member| child(*member, seen))
                }
                Type::Point(space) => {
                    fn space_visit(
                        types: &TypeTable,
                        space: &SpaceRef,
                        seen: &mut FxHashSet<TypeId>,
                    ) -> bool {
                        match space {
                            SpaceRef::Named(_) => false,
                            SpaceRef::Specialize { base, args } => {
                                space_visit(types, base, seen)
                                    || args.iter().any(|arg| {
                                        matches!(arg, AppliedArg::Type(ty) if visit(types, *ty, seen))
                                    })
                            }
                            SpaceRef::Refine { base, .. } => space_visit(types, base, seen),
                            SpaceRef::Binary { left, right, .. } => {
                                space_visit(types, left, seen) || space_visit(types, right, seen)
                            }
                        }
                    }
                    space_visit(types, space, seen)
                }
                Type::Rational
                | Type::Primitive(_)
                | Type::BoundedString { .. }
                | Type::BoundedAscii { .. }
                | Type::BoundedBytes { .. }
                | Type::SizedNumeric(_, _)
                | Type::Bits(_)
                | Type::Pages { .. }
                | Type::ModularWord(_)
                | Type::SaturatingWord(_)
                | Type::RangedInt { .. }
                | Type::WitnessRangedInt { .. }
                | Type::PolicyFloat(_, _)
                | Type::RangedFloat { .. }
                | Type::SymbolicFloat { .. }
                | Type::SymbolicSigned { .. }
                | Type::SymbolicUnsigned { .. }
                | Type::SymbolicBits { .. }
                | Type::SymbolicDecimal { .. }
                | Type::SizedInstant(_)
                | Type::Struct(_)
                | Type::Enum(_)
                | Type::Interface(_)
                | Type::Space(_)
                | Type::Param(_)
                | Type::Infer(_)
                | Type::InferUnion(_)
                | Type::MarkerHole { .. }
                | Type::Error => false,
            }
        }
        visit(self, id, &mut FxHashSet::default())
    }

    /// Canonical sort key for union-member dedup.
    ///
    /// `Vec::dedup_by(equals)` only removes **adjacent** equals-equal members,
    /// so the sort must place semantically-equal members next to each other.
    /// The raw `TypeId` ordinal does not do that: a `typus` alias and the type
    /// it resolves to are distinct arena entries whose ordinals can be
    /// separated by unrelated members (aliases are interned during resolve,
    /// after the low-ordinal primitives), even though
    /// [`TypeTable::equals`] peels aliases.
    ///
    /// The key is the member with its top-level alias chain fully peeled,
    /// plus the `numerus` ↔ `numerus<i64>` / `fractus` ↔ `fractus<f64>`
    /// coercion pairs mapped to their primitive spelling (mirroring the
    /// coercion arms in `type_equal`). Key identity refines `equals` in the
    /// direction the sort needs: `equals(a, b)` implies `key(a) == key(b)`,
    /// so every equals-true pair ends up adjacent and the subsequent
    /// `dedup_by(equals)` removes all but the first. The converse need not
    /// hold — same-key members that are not `equals`-equal are merely
    /// adjacent and are kept by `equals`.
    ///
    /// The alias peel terminates by cycle detection (a visited set), not a
    /// fixed hop bound: acyclic chains of any depth peel fully — matching the
    /// unbounded peel in [`equals`](Self::equals), so `equals(a, b)` implies
    /// `key(a) == key(b)` is STRUCTURAL for all acyclic inputs. A cyclic
    /// chain terminates on the first revisited `TypeId` (resolution rejects
    /// alias cycles with SEM007 before lowering reaches this point; the
    /// guard is structural rather than a depth heuristic). O(alias-depth)
    /// per member.
    #[must_use]
    pub fn union_member_sort_key(&self, id: TypeId) -> TypeId {
        let mut resolved = id;
        let mut seen = FxHashSet::default();
        while let Type::Alias(_, inner) = self.get(resolved) {
            if !seen.insert(resolved) {
                break;
            }
            resolved = *inner;
        }
        match self.get(resolved) {
            Type::Primitive(Primitive::Int | Primitive::Signed)
            | Type::SizedNumeric(Primitive::Int, NumericWidth::I64) => {
                self.primitive(Primitive::Int)
            }
            Type::Primitive(Primitive::Unsigned)
            | Type::SizedNumeric(Primitive::Int, NumericWidth::U64) => {
                self.primitive(Primitive::Unsigned)
            }
            Type::Primitive(Primitive::Decimal)
            | Type::SizedNumeric(Primitive::Int, NumericWidth::D64) => {
                self.primitive(Primitive::Decimal)
            }
            Type::Primitive(Primitive::Float)
            | Type::SizedNumeric(Primitive::Float, NumericWidth::F64) => {
                self.primitive(Primitive::Float)
            }
            _ => resolved,
        }
    }

    /// The interned [`Type::Struct`] entry for `def_id`, if this table holds one.
    ///
    /// Nominal entries are interned when a `genus` declaration is resolved,
    /// so `None` means the declaration was never lowered into this table.
    /// Linear scan over the arena.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn find_struct(&self, def_id: DefId) -> Option<TypeId> {
        self.types.iter().enumerate().find_map(|(index, ty)| {
            matches!(ty, Type::Struct(found) if *found == def_id).then_some(TypeId(index as u32))
        })
    }

    /// Find an existing `lista<T>` id for the given element type, if one was interned.
    #[must_use]
    pub fn find_array(&self, element: TypeId) -> Option<TypeId> {
        self.intern_map.get(&Type::Array(element)).copied()
    }

    /// Return an existing or freshly interned `lista<T>` id.
    pub fn ensure_array(&mut self, element: TypeId) -> TypeId {
        self.find_array(element)
            .unwrap_or_else(|| self.array(element))
    }

    /// Rebuild a resolved union, removing its uninhabited members.
    ///
    /// Call only after union diagnostics have been checked. An empty input is
    /// preserved for callers that use it as an unresolved or erroneous shape.
    pub fn union_absorb_never(&mut self, mut members: Vec<TypeId>) -> TypeId {
        let never = self.primitive(Primitive::Never);
        if members.iter().any(|&member| !self.equals(member, never)) {
            members.retain(|&member| !self.equals(member, never));
        }
        if members.len() == 1
            || (!members.is_empty() && members.iter().all(|&m| self.equals(m, never)))
        {
            members[0]
        } else {
            self.intern(Type::Union(members))
        }
    }

    /// Allocate `T ∪ nihil` as an optional type.
    pub fn option(&mut self, inner: TypeId) -> TypeId {
        self.intern(Type::Option(inner))
    }

    /// Intern a structural record from named fields.
    ///
    /// Field order is not part of the identity: records hash in sorted key
    /// order and compare by name lookup, so declarations differing only in
    /// field order share one entry.
    pub fn record(&mut self, fields: impl IntoIterator<Item = (LexSymbol, TypeId)>) -> TypeId {
        self.intern(Type::Record(fields.into_iter().collect()))
    }

    /// Intern an ordered positional aggregate (`iuncta`); element order is
    /// significant, unlike record fields.
    pub fn tuple(&mut self, elements: Vec<TypeId>) -> TypeId {
        self.intern(Type::Tuple(elements))
    }

    /// Find an existing interned tuple with exactly these elements, in order.
    ///
    /// Read-only companion of [`Self::tuple`] for callers holding `&self`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn find_tuple(&self, elements: &[TypeId]) -> Option<TypeId> {
        self.types.iter().enumerate().find_map(|(index, ty)| {
            matches!(ty, Type::Tuple(existing) if existing == elements)
                .then_some(TypeId(index as u32))
        })
    }

    /// Intern the empty tuple as the unit type.
    pub fn unit(&mut self) -> TypeId {
        self.find_tuple(&[])
            .unwrap_or_else(|| self.tuple(Vec::new()))
    }

    /// If `ty` is a nullable carrier (`T ∪ nihil` union or `Option<T>`), return
    /// the non-null payload type. Alias chains are traversed. Returns `None` for
    /// non-nullable types, unions whose non-null arm count is not exactly one,
    /// or cyclic Alias chains (fail-closed).
    #[must_use]
    pub fn nullable_inner(&self, ty: TypeId) -> Option<TypeId> {
        let mut seen = FxHashSet::default();
        self.nullable_inner_with_seen(ty, &mut seen)
    }

    /// Path-local Alias cycle guard for [`Self::nullable_inner`].
    ///
    /// `seen` tracks `Type::Alias` nodes on the current peel path. Insert before
    /// descending; a second encounter of the same `TypeId` means a cycle and
    /// returns `None` instead of overflowing the stack.
    fn nullable_inner_with_seen(&self, ty: TypeId, seen: &mut FxHashSet<TypeId>) -> Option<TypeId> {
        match self.get(ty) {
            Type::Option(inner) => Some(*inner),
            Type::Union(members) => {
                let nihil = self.primitive(Primitive::None);
                if !members.iter().any(|m| self.equals(*m, nihil)) {
                    return None;
                }
                let others: Vec<TypeId> = members
                    .iter()
                    .copied()
                    .filter(|member| !self.equals(*member, nihil))
                    .collect();
                (others.len() == 1).then_some(others[0])
            }
            Type::Alias(_, inner) => {
                if !seen.insert(ty) {
                    return None;
                }
                let inner = *inner;
                self.nullable_inner_with_seen(inner, seen)
            }
            _ => None,
        }
    }

    /// Intern an access-discipline wrapper ([`Type::Ref`]) around `inner`.
    ///
    /// This is how a `ref`/`mut`/`own`/`copy` fact is stored; see
    /// [`SemanticMutability`] for the disciplines. Prefer
    /// [`Self::access_marker`] when starting from the marker spelling.
    pub fn reference(&mut self, mutability: SemanticMutability, inner: TypeId) -> TypeId {
        self.intern(Type::Ref(mutability, inner))
    }

    /// Intern an access-discipline marker wrapping `inner`.
    pub fn access_marker(&mut self, marker: AccessMarker, inner: TypeId) -> TypeId {
        self.reference(marker.mutability(), inner)
    }

    /// Peel aliases and at most one access-marker wrapper.
    ///
    /// Returns the marker fact (if present) and the carrier payload. Used by
    /// mode-scoped checks so payload typing stays independent of `ref`/`mut`/`own`.
    #[must_use]
    pub fn peel_access_marker(&self, ty: TypeId) -> (Option<AccessMarker>, TypeId) {
        let mut id = ty;
        let mut marker = None;
        loop {
            match self.get(id) {
                Type::Alias(_, inner) => id = *inner,
                Type::Ref(mutability, inner) if marker.is_none() => {
                    marker = Some(mutability.access_marker());
                    id = *inner;
                }
                _ => return (marker, id),
            }
        }
    }

    /// The member type of a by-value pair of identical binary float scalars.
    /// A borrowed tuple or a tuple containing references may alias storage.
    #[must_use]
    pub fn binary_float_pair_member(&self, ty: TypeId) -> Option<TypeId> {
        let (None, ty) = self.peel_access_marker(ty) else {
            return None;
        };
        let Type::Tuple(members) = self.get(ty) else {
            return None;
        };
        let [a, b] = members.as_slice() else {
            return None;
        };
        let (None, member) = self.peel_access_marker(*a) else {
            return None;
        };
        (*a == *b
            && matches!(
                self.get(member),
                Type::Primitive(Primitive::Float)
                    | Type::SizedNumeric(
                        Primitive::Float,
                        NumericWidth::F16
                            | NumericWidth::BF16
                            | NumericWidth::F32
                            | NumericWidth::F64
                    )
            ))
        .then_some(*a)
    }

    /// Whether `ty` carries a declared `ref` access fact.
    #[must_use]
    pub fn is_ref_view(&self, ty: TypeId) -> bool {
        matches!(self.peel_access_marker(ty).0, Some(AccessMarker::Ref))
    }

    /// Whether `ty` carries a declared `mut` access fact.
    #[must_use]
    pub fn is_mut_view(&self, ty: TypeId) -> bool {
        matches!(self.peel_access_marker(ty).0, Some(AccessMarker::Mut))
    }

    /// Whether `ty` carries a declared `mut` or `own` access fact.
    #[must_use]
    pub fn is_mut_or_own_view(&self, ty: TypeId) -> bool {
        matches!(
            self.peel_access_marker(ty).0,
            Some(AccessMarker::Mut | AccessMarker::Own)
        )
    }

    /// Whether `ty` is a declared `own` destination (`own` / `penes`).
    ///
    /// `copy` elaborates to `own` but is a different acquisition event, so it
    /// is not an own-bind destination.
    #[must_use]
    pub fn is_own_view(&self, ty: TypeId) -> bool {
        matches!(self.peel_access_marker(ty).0, Some(AccessMarker::Own))
    }

    /// Whether `ty` is a declared duplicate-then-own acquisition (`copy`).
    #[must_use]
    pub fn is_copy_view(&self, ty: TypeId) -> bool {
        matches!(self.peel_access_marker(ty).0, Some(AccessMarker::Copy))
    }

    /// Whether `ty` is an exclusive value that transfers on own-bind.
    ///
    /// `copy` elaborates to `own`, so a copy binding is a transferable
    /// source. Unmarked / `ref` / `mut` are not.
    #[must_use]
    pub fn is_exclusive_value(&self, ty: TypeId) -> bool {
        matches!(
            self.peel_access_marker(ty).0,
            Some(AccessMarker::Own | AccessMarker::Copy)
        )
    }

    /// Whether `ty` is an aliasing container.
    ///
    /// Bounded explicit-value buffers are excluded. Use
    /// [`Self::binds_by_sharing`] when deciding unmarked binding behavior.
    /// Aliases peel; access markers do not. Register-class vectors and
    /// matrices are values without container handles.
    #[must_use]
    pub fn is_aliasing_container(&self, ty: TypeId) -> bool {
        match self.get(ty) {
            Type::Alias(_, inner) => self.is_aliasing_container(*inner),
            Type::Array(_)
            | Type::RangedArray { max: None, .. }
            | Type::Queue(_)
            | Type::Stack(_)
            | Type::Heap { capacity: None, .. }
            | Type::Map(..)
            | Type::Ledger(..)
            | Type::Set(_)
            | Type::Tensor(..)
            | Type::Sparse(..)
            | Type::Pages { .. } => true,
            _ => false,
        }
    }

    /// Whether `ty` is a bounded buffer: a fixed-capacity list, an upper-bounded
    /// length-range list, a bounded byte buffer, a bounded `queue`/`stack`,
    /// or a `pages[N]` buffer. Aliases and one access marker peel
    /// ([`Self::peel_access_marker`]); an open upper bound is not fixed storage.
    /// Unbounded collections, immutable `string[N]`/`ascii[N]` values, scalars,
    /// register-class `vector`/`matrix` values and maps are not bounded buffers.
    #[must_use]
    pub fn is_bounded_buffer(&self, ty: TypeId) -> bool {
        let (_, carrier) = self.peel_access_marker(ty);
        match self.get(carrier) {
            Type::Alias(_, inner) => self.is_bounded_buffer(*inner),
            Type::BoundedArray { .. } | Type::RangedArray { max: Some(_), .. } => true,
            Type::BoundedBytes { .. } => true,
            Type::BoundedQueue { .. } => true,
            Type::BoundedStack { .. } => true,
            Type::Pages { .. } => true,
            _ => false,
        }
    }

    /// Whether `ty` is a fixed-length text carrier (`string[N]` or `ascii[N]`).
    /// Aliases and one access marker peel.
    #[must_use]
    pub fn is_bounded_text(&self, ty: TypeId) -> bool {
        let (_, carrier) = self.peel_access_marker(ty);
        match self.get(carrier) {
            Type::Alias(_, inner) => self.is_bounded_text(*inner),
            Type::BoundedString { .. } | Type::BoundedAscii { .. } => true,
            _ => false,
        }
    }

    /// Whether `ty` belongs to the bounded explicit-value family. Aliases and
    /// access markers peel; unrelated fixed-capacity Pages are excluded.
    #[must_use]
    pub fn is_explicit_value(&self, ty: TypeId) -> bool {
        self.is_explicit_value_inner(ty, false, false, &mut FxHashSet::default())
    }

    /// Explicit values also remain explicit when wrapped in an option.
    #[must_use]
    pub fn is_explicit_value_through_option(&self, ty: TypeId) -> bool {
        self.is_explicit_value_inner(ty, true, false, &mut FxHashSet::default())
    }

    fn is_explicit_value_inner(
        &self,
        ty: TypeId,
        through_option: bool,
        marked: bool,
        seen: &mut FxHashSet<TypeId>,
    ) -> bool {
        if !seen.insert(ty) {
            return false;
        }
        match self.get(ty) {
            Type::Alias(_, inner) => {
                self.is_explicit_value_inner(*inner, through_option, marked, seen)
            }
            Type::Ref(_, inner) if !marked => {
                self.is_explicit_value_inner(*inner, through_option, true, seen)
            }
            Type::BoundedArray { .. }
            | Type::RangedArray { max: Some(_), .. }
            | Type::BoundedBytes { .. }
            | Type::BoundedQueue { .. }
            | Type::BoundedStack { .. } => true,
            _ if through_option => self
                .nullable_inner(ty)
                .is_some_and(|inner| self.is_explicit_value_inner(inner, true, false, seen)),
            _ => false,
        }
    }

    /// [`Self::is_aliasing_container`] peeled through `T ∪ nihil`.
    #[must_use]
    pub fn is_aliasing_container_through_option(&self, ty: TypeId) -> bool {
        self.is_aliasing_container(ty)
            || self
                .nullable_inner(ty)
                .is_some_and(|inner| self.is_aliasing_container_through_option(inner))
    }

    /// Whether `ty` is a register-class `vector`/`matrix` value: lanes held
    /// directly, with no storage handle, so every store copies the whole value
    /// (`b ← a` copies, like a scalar). Aliases peel; an option of one is not
    /// one (the option carries the cell).
    #[must_use]
    pub fn is_register_class_value(&self, ty: TypeId) -> bool {
        match self.get(ty) {
            Type::Alias(_, inner) => self.is_register_class_value(*inner),
            Type::Vector(..) | Type::Matrix(..) => true,
            _ => false,
        }
    }

    /// Whether an unmarked bind of `ty` shares its source's storage instead of
    /// taking a value of its own.
    ///
    /// This independently excludes bounded explicit values. Register-class
    /// values also copy rather than share; Pages and unbounded containers
    /// remain sharing.
    #[must_use]
    pub fn binds_by_sharing(&self, ty: TypeId) -> bool {
        self.is_aliasing_container(ty) && !self.is_explicit_value(ty)
    }

    /// [`Self::binds_by_sharing`] peeled through `T ∪ nihil`: an unmarked bind
    /// of an optional container aliases the container place through the
    /// option, and an optional register-class value still copies.
    #[must_use]
    pub fn binds_by_sharing_through_option(&self, ty: TypeId) -> bool {
        self.binds_by_sharing(ty)
            || self
                .nullable_inner(ty)
                .is_some_and(|inner| self.binds_by_sharing_through_option(inner))
    }

    /// Silent values reject `ref`/`mut`/`own`/`copy` markers: the widthless
    /// scalars, and the register-class `vector`/`matrix` (a `vector` binds by
    /// copy like a scalar, and `ref` is refused as for scalars).
    ///
    /// Referential types (collections, buffers, `textus`/`octeti`, tensors,
    /// genus instances) keep the marker. Aliases peel. Inference holes do not
    /// reject — the carrier is not yet known.
    #[must_use]
    pub fn is_scalar_for_access_marker(&self, ty: TypeId) -> bool {
        match self.get(ty) {
            Type::Alias(_, inner) => self.is_scalar_for_access_marker(*inner),
            Type::Primitive(prim) => matches!(
                prim,
                Primitive::Int
                    | Primitive::Signed
                    | Primitive::Unsigned
                    | Primitive::Float
                    | Primitive::Decimal
                    | Primitive::Bool
                    | Primitive::None
                    | Primitive::Void
                    | Primitive::Never
                    | Primitive::Instant
            ),
            Type::Vector(_, _)
            | Type::Matrix(_, _)
            | Type::SizedNumeric(_, _)
            | Type::Bits(_)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
            | Type::SymbolicFloat { .. }
            | Type::SymbolicSigned { .. }
            | Type::SymbolicUnsigned { .. }
            | Type::SymbolicBits { .. }
            | Type::SymbolicDecimal { .. }
            | Type::Complex(_)
            | Type::SizedInstant(_) => true,
            _ => false,
        }
    }

    /// Intern the host rational type.
    pub fn rational(&mut self) -> TypeId {
        self.intern(Type::Rational)
    }

    /// Allocate a `lista<T>` semantic collection.
    pub fn array(&mut self, element: TypeId) -> TypeId {
        self.intern(Type::Array(element))
    }

    /// Allocate a `lista<T, magnitudo N>` bounded array. Distinct from unbounded [`Type::Array`].
    ///
    /// A bounded list of raw bits (`b8`), including aliases, is the bounded byte buffer and
    /// lowers to [`Type::BoundedOcteti`]; every other element type interns a
    /// [`Type::BoundedArray`].
    pub fn bounded_array(&mut self, element: TypeId, capacity: IndexId) -> TypeId {
        let mut carrier = element;
        if matches!(self.get(carrier), Type::Alias(..)) {
            let mut seen = FxHashSet::default();
            while seen.insert(carrier) {
                match self.get(carrier) {
                    Type::Alias(_, inner) => carrier = *inner,
                    _ => break,
                }
            }
        }
        if matches!(self.get(carrier), Type::Bits(BitsWidth::B8)) {
            return self.bounded_octeti(capacity);
        }
        self.intern(Type::BoundedArray { element, capacity })
    }

    /// Allocate a `lista<T, magnitudo lo…hi>` length range. The range is
    /// inclusive and `max` is `None` for no upper end. A range that is
    /// `0…∞` *is* [`Type::Array`] and `0…N` *is* the bounded list, so the
    /// sugar forms keep one identity.
    pub fn ranged_array(&mut self, element: TypeId, min: u64, max: Option<u64>) -> TypeId {
        match (min, max) {
            (0, None) => self.array(element),
            (0, Some(max)) => {
                let capacity = self.intern_index(IndexExpr::Literal(max));
                self.bounded_array(element, capacity)
            }
            _ => self.intern(Type::RangedArray { element, min, max }),
        }
    }

    /// Allocate an unbounded `queue<T>` collection.
    pub fn queue(&mut self, element: TypeId) -> TypeId {
        self.intern(Type::Queue(element))
    }

    /// Allocate a bounded `queue<T, N>` collection.
    pub fn bounded_queue(&mut self, element: TypeId, capacity: IndexId) -> TypeId {
        self.intern(Type::BoundedQueue { element, capacity })
    }

    /// Allocate an unbounded `stack<T>` collection.
    pub fn stack(&mut self, element: TypeId) -> TypeId {
        self.intern(Type::Stack(element))
    }

    /// Allocate a bounded `stack<T, N>` collection.
    pub fn bounded_stack(&mut self, element: TypeId, capacity: IndexId) -> TypeId {
        self.intern(Type::BoundedStack { element, capacity })
    }

    /// Allocate a `heap<T[, size N][, via asc | desc]>` priority queue.
    /// `capacity` is `None` for the unbounded form and `direction` carries the
    /// pop order (ascending is the family default).
    pub fn heap(
        &mut self,
        element: TypeId,
        capacity: Option<IndexId>,
        direction: HeapDirection,
    ) -> TypeId {
        self.intern(Type::Heap {
            element,
            capacity,
            direction,
        })
    }

    /// Allocate a `textus<N>` bounded Unicode buffer.
    pub fn bounded_textus(&mut self, capacity: IndexId) -> TypeId {
        let capacity = if matches!(self.get_index(capacity), IndexExpr::Literal(1)) {
            self.interval_step_one()
        } else {
            capacity
        };
        self.intern(Type::BoundedString { capacity })
    }

    /// Allocate an `ascii<N>` bounded ASCII buffer.
    pub fn bounded_ascii(&mut self, capacity: IndexId) -> TypeId {
        let capacity = if matches!(self.get_index(capacity), IndexExpr::Literal(1)) {
            self.interval_step_one()
        } else {
            capacity
        };
        self.intern(Type::BoundedAscii { capacity })
    }

    /// Allocate a `lista<b8, magnitudo N>` bounded byte buffer.
    pub fn bounded_octeti(&mut self, capacity: IndexId) -> TypeId {
        self.intern(Type::BoundedBytes { capacity })
    }

    /// Allocate a `tabula<K, V>` semantic collection.
    pub fn map(&mut self, key: TypeId, value: TypeId) -> TypeId {
        self.intern(Type::Map(key, value))
    }

    /// Allocate a `tabulae<K, V>` ledger (an insertion-ordered map).
    pub fn ledger(&mut self, key: TypeId, value: TypeId) -> TypeId {
        self.intern(Type::Ledger(key, value))
    }

    /// Allocate a `copia<T>` semantic collection.
    pub fn set(&mut self, element: TypeId) -> TypeId {
        self.intern(Type::Set(element))
    }

    /// Allocate a `promissum<T>` semantic collection.
    pub fn promissum(&mut self, inner: TypeId) -> TypeId {
        self.intern(Type::Promise(inner))
    }

    /// Allocate a promise, canonicalizing an uninhabited alternate channel away.
    pub fn promissum_failable(&mut self, success: TypeId, alternate: TypeId) -> TypeId {
        if self.equals(alternate, self.primitive(Primitive::Never)) {
            self.promissum(success)
        } else {
            self.intern(Type::PromiseFailable(success, alternate))
        }
    }

    /// Allocate a `cursor<T>` semantic collection.
    pub fn cursor(&mut self, inner: TypeId) -> TypeId {
        self.intern(Type::Cursor(inner))
    }

    /// Allocate an async cursor semantic stream with item and alternate channels.
    pub fn async_cursor(&mut self, item: TypeId, alternate: TypeId) -> TypeId {
        self.intern(Type::AsyncCursor(item, alternate))
    }

    /// Allocate a fresh `IndexVar` for surface `_` / inference holes in types.
    pub fn fresh_index_infer_var(&mut self) -> super::index::IndexVar {
        let var = super::index::IndexVar(self.next_index_var);
        self.next_index_var += 1;
        var
    }

    /// Allocate a fresh `PolicyVar` for surface `via _` policy inference holes.
    pub fn fresh_policy_var(&self) -> super::policy_inference::PolicyVar {
        super::policy_inference::PolicyVar::from_index(
            self.next_policy_var.replace(self.next_policy_var.get() + 1) as usize,
        )
    }

    /// Append an index expression and return its arena id.
    ///
    /// Index expressions are not hash-consed: structurally equal expressions
    /// get distinct ids, and [`Self::index_equals`] is the structural
    /// comparison. There is intentionally no lookup path.
    #[allow(clippy::cast_possible_truncation)]
    pub fn intern_index(&mut self, expr: IndexExpr) -> IndexId {
        let id = IndexId(self.indices.len() as u32);
        self.indices.push(expr);
        id
    }

    /// The index expression at `id`.
    ///
    /// # Panics
    ///
    /// Panics when `id` is out of bounds for this table's index arena.
    #[must_use]
    pub fn get_index(&self, id: IndexId) -> &IndexExpr {
        &self.indices[id.0 as usize]
    }

    /// Number of interned index expressions.
    #[must_use]
    pub fn index_count(&self) -> usize {
        self.indices.len()
    }

    /// Allocate the memoized unspecified-shape marker (`IndexExpr::Unspecified`).
    ///
    /// Used by interface index snapshots and unsupported-type lowering where a
    /// shape slot has no concrete value.
    pub fn unspecified_shape(&mut self) -> IndexId {
        if let Some(id) = self.unspecified_shape {
            return id;
        }
        let id = self.intern_index(IndexExpr::Unspecified);
        self.unspecified_shape = Some(id);
        id
    }

    /// Allocate a rank-0 shape `[]`.
    pub fn rank0_shape(&mut self) -> IndexId {
        self.intern_index(IndexExpr::Tuple(Vec::new()))
    }

    /// Allocate a `tensor<T, Figura>` semantic collection.
    pub fn tensor_with_shape(&mut self, element: TypeId, shape: IndexId) -> TypeId {
        self.intern(Type::Tensor(element, shape))
    }

    /// Allocate a `vector<T, size N>` semantic register vector.
    pub fn vector_with_width(&mut self, element: TypeId, width: IndexId) -> TypeId {
        self.intern(Type::Vector(element, width))
    }

    /// Allocate a `matrix<T, [R, C]>` semantic register matrix.
    pub fn matrix_with_shape(&mut self, element: TypeId, shape: IndexId) -> TypeId {
        self.intern(Type::Matrix(element, shape))
    }

    /// Allocate a `sparsa<T, Figura>` semantic collection.
    pub fn sparsa_with_shape(&mut self, element: TypeId, shape: IndexId) -> TypeId {
        self.intern(Type::Sparse(element, shape))
    }

    /// Allocate an `atomic<T>` storage-sensitive cell type.
    pub fn atomic(&mut self, element: TypeId) -> TypeId {
        self.intern(Type::Atomic(element))
    }

    /// Allocate a nominal computational space identity (`spatium`).
    pub fn space(&mut self, def_id: DefId) -> TypeId {
        self.intern(Type::Space(def_id))
    }

    /// Allocate a `punctum<S>` / `point<S>` type over a resolved space reference.
    pub fn point(&mut self, space: SpaceRef) -> TypeId {
        self.intern(Type::Point(space))
    }

    /// Structural equality for computational space references inside [`Type::Point`].
    #[must_use]
    pub fn space_refs_equal(&self, a: &SpaceRef, b: &SpaceRef) -> bool {
        match (a, b) {
            (SpaceRef::Named(a_def), SpaceRef::Named(b_def)) => a_def == b_def,
            (
                SpaceRef::Specialize {
                    base: a_base,
                    args: a_args,
                },
                SpaceRef::Specialize {
                    base: b_base,
                    args: b_args,
                },
            ) => {
                a_args.len() == b_args.len()
                    && self.space_refs_equal(a_base, b_base)
                    && a_args
                        .iter()
                        .zip(b_args.iter())
                        .all(|(a_arg, b_arg)| self.applied_args_equal(*a_arg, *b_arg))
            }
            (
                SpaceRef::Refine {
                    base: a_base,
                    span: a_span,
                },
                SpaceRef::Refine {
                    base: b_base,
                    span: b_span,
                },
            ) => a_span == b_span && self.space_refs_equal(a_base, b_base),
            (
                SpaceRef::Binary {
                    left: a_left,
                    op: a_op,
                    right: a_right,
                },
                SpaceRef::Binary {
                    left: b_left,
                    op: b_op,
                    right: b_right,
                },
            ) => {
                a_op == b_op
                    && self.space_refs_equal(a_left, b_left)
                    && self.space_refs_equal(a_right, b_right)
            }
            _ => false,
        }
    }

    /// Allocate a `complex<T>` (`la`: `complexus<T>`) value type.
    ///
    /// Canonicalizes bare `Primitive::Fractus` to `SizedNumeric(Fractus, F64)` so
    /// `cf64`, `complex<f64>`, `complex<float>`, and `complex<float[11, 52]>` share
    /// a single `TypeId`.
    pub fn complex(&mut self, component: TypeId) -> TypeId {
        let canonical = match self.get(component) {
            Type::Primitive(Primitive::Float) => {
                self.sized_numeric(Primitive::Float, NumericWidth::F64)
            }
            _ => component,
        };
        self.intern(Type::Complex(canonical))
    }

    /// Component float type of `complex<T>`, peeling type aliases.
    #[must_use]
    pub fn complex_component(&self, ty: TypeId) -> Option<TypeId> {
        match self.get(ty) {
            Type::Complex(component) => Some(*component),
            Type::Alias(_, inner) => self.complex_component(*inner),
            _ => None,
        }
    }

    /// Concrete [`FloatFormat`] of a `complex<T>` component, when `T` is a concrete binary float.
    #[must_use]
    pub fn complex_float_format(&self, ty: TypeId) -> Option<crate::FloatFormat> {
        let component = self.complex_component(ty)?;
        self.binary_float_format(component)
    }

    /// Concrete [`FloatFormat`] of a bare binary float type (`f16`, `bf16`, `f32`, `f64`,
    /// `float[S, E, M]`, or bare `fractus`), peeling aliases. Returns `None` for non-floats,
    /// policy/ranged wrappers, and symbolic floats.
    #[must_use]
    pub fn binary_float_format(&self, ty: TypeId) -> Option<crate::FloatFormat> {
        match self.get(ty) {
            Type::Alias(_, inner) => self.binary_float_format(*inner),
            Type::Primitive(Primitive::Float) => Some(crate::FloatFormat::F64),
            Type::SizedNumeric(Primitive::Float, width) => width.float_format(),
            _ => None,
        }
    }

    /// Whether two index expressions describe the same compile-time term.
    ///
    /// Structural, not id-based: index expressions are not hash-consed, so
    /// equal terms usually hold different ids. Recurses through affine bases,
    /// exact divisions and tuple dimensions; different surface forms are
    /// never equal (for example a literal is not an affine offset of it).
    #[must_use]
    pub fn index_equals(&self, a: IndexId, b: IndexId) -> bool {
        if a == b {
            return true;
        }
        match (self.get_index(a), self.get_index(b)) {
            (IndexExpr::Literal(la), IndexExpr::Literal(lb)) => la == lb,
            (IndexExpr::Param(pa), IndexExpr::Param(pb)) => pa == pb,
            (IndexExpr::Runtime(a), IndexExpr::Runtime(b)) => a == b,
            (
                IndexExpr::Affine {
                    base: a_base,
                    offset: a_offset,
                },
                IndexExpr::Affine {
                    base: b_base,
                    offset: b_offset,
                },
            ) => a_offset == b_offset && self.index_equals(*a_base, *b_base),
            (
                IndexExpr::Divide {
                    numerator: a_numerator,
                    divisor: a_divisor,
                },
                IndexExpr::Divide {
                    numerator: b_numerator,
                    divisor: b_divisor,
                },
            ) => a_divisor == b_divisor && self.index_equals(*a_numerator, *b_numerator),
            (
                IndexExpr::Add {
                    lhs: a_lhs,
                    rhs: a_rhs,
                },
                IndexExpr::Add {
                    lhs: b_lhs,
                    rhs: b_rhs,
                },
            )
            | (
                IndexExpr::Subtract {
                    lhs: a_lhs,
                    rhs: a_rhs,
                },
                IndexExpr::Subtract {
                    lhs: b_lhs,
                    rhs: b_rhs,
                },
            ) => self.index_equals(*a_lhs, *b_lhs) && self.index_equals(*a_rhs, *b_rhs),
            (
                IndexExpr::Scale {
                    base: a_base,
                    factor: a_factor,
                },
                IndexExpr::Scale {
                    base: b_base,
                    factor: b_factor,
                },
            ) => a_factor == b_factor && self.index_equals(*a_base, *b_base),
            (IndexExpr::Infer(va), IndexExpr::Infer(vb)) => va == vb,
            (IndexExpr::Unspecified, IndexExpr::Unspecified) => true,
            (IndexExpr::Tuple(a_dims), IndexExpr::Tuple(b_dims)) => {
                a_dims.len() == b_dims.len()
                    && a_dims
                        .iter()
                        .zip(b_dims.iter())
                        .all(|(a_dim, b_dim)| self.index_equals(*a_dim, *b_dim))
            }
            _ => false,
        }
    }

    /// Allocate an `intervallum<T>` interval over bound type `T` with step 1.
    pub fn intervallum(&mut self, bound: TypeId) -> TypeId {
        let step = self.interval_step_one();
        self.intervallum_with_step(bound, step)
    }

    /// Allocate an `intervallum<T, S>` interval with a compile-time step index.
    ///
    /// An explicit step of `Literal(1)` canonicalizes to the same interned
    /// step as [`Self::intervallum`], so both spellings share one `TypeId`.
    pub fn intervallum_with_step(&mut self, bound: TypeId, step: IndexId) -> TypeId {
        let step = if matches!(self.get_index(step), IndexExpr::Literal(1)) {
            self.interval_step_one()
        } else {
            step
        };
        self.intern(Type::Range(bound, step))
    }

    /// Intern (once) and return the shared `Literal(1)` step index.
    fn interval_step_one(&mut self) -> IndexId {
        if let Some(id) = self.interval_step_one {
            return id;
        }
        let id = self.intern_index(IndexExpr::Literal(1));
        self.interval_step_one = Some(id);
        id
    }

    /// Allocate a sized `numerus<W>` / `fractus<W>` primitive.
    pub fn sized_numeric(&mut self, prim: Primitive, width: NumericWidth) -> TypeId {
        self.intern(Type::SizedNumeric(prim, width))
    }

    /// Allocate a plain integer width the checker inferred from an exact
    /// arithmetic interval, not one the source authored.
    ///
    /// A target without a suitable carrier must refuse inferred wide values too;
    /// [`Self::sized_numeric`] additionally records source-authored widths.
    pub fn inferred_int(&mut self, width: NumericWidth) -> TypeId {
        self.intern_unmarked(Type::SizedNumeric(Primitive::Int, width))
    }

    /// Intern a concrete parameterized integer, or return `None` for a static
    /// symbolic extent. Invalid or non-static extents are rejected.
    pub fn concrete_parameterized_integer(
        &mut self,
        width: IndexId,
        signed: bool,
    ) -> Result<Option<TypeId>, WidthLowerIssue> {
        let width = NumericWidth::parameterized_integer_index(width, signed, self)?;
        Ok(width.map(|width| self.sized_numeric(Primitive::Int, width)))
    }

    /// Allocate a ranged integer cell (`policy<W, lo…hi>`, inclusive ends).
    ///
    /// A range that is the whole width interns as the plain form the range
    /// abbreviates: `trapping<u8, 0…255>` is `u8`, `saturating<u8, 0…255>` is
    /// `saturating<u8>`, `wrapping<u8, 0…255>` is `wrapping<u8>`. Callers have
    /// already checked that `lo ≼ hi` lies inside the width's range.
    pub fn ranged_int(
        &mut self,
        policy: IntPolicy,
        width: NumericWidth,
        lo: i128,
        hi: i128,
    ) -> TypeId {
        if width.integer_range() == Some((lo, hi)) {
            return match policy {
                IntPolicy::Trapping => self.sized_numeric(Primitive::Int, width),
                IntPolicy::Wrapping => self.intern(Type::ModularWord(width)),
                IntPolicy::Saturating => self.intern(Type::SaturatingWord(width)),
            };
        }
        // The plain form the cell refines is interned with it, so a read-only
        // checker can find it again (`ranged_int_base_existing`).
        if let Some((width_lo, width_hi)) = width.integer_range() {
            self.ranged_int(policy, width, width_lo, width_hi);
        }
        self.intern(Type::RangedInt {
            policy,
            width,
            lo,
            hi,
        })
    }

    /// Allocate a ranged integer cell whose inclusive ends are size-witness
    /// index terms.
    ///
    /// Both ends literal delegates to [`Self::ranged_int`], keeping one concrete
    /// representation for fully static ranges. Any other pair interns
    /// [`Type::WitnessRangedInt`]; identity is the policy, width and the two
    /// index terms compared structurally by [`Self::index_equals`].
    pub fn witness_ranged_int(
        &mut self,
        policy: IntPolicy,
        width: NumericWidth,
        lo: IndexId,
        hi: IndexId,
    ) -> TypeId {
        if let (IndexExpr::Literal(lo_value), IndexExpr::Literal(hi_value)) =
            (self.get_index(lo), self.get_index(hi))
        {
            return self.ranged_int(policy, width, i128::from(*lo_value), i128::from(*hi_value));
        }
        // The plain form the cell refines is interned with it, so a read-only
        // checker can find it again (`ranged_int_base_existing`).
        if let Some((width_lo, width_hi)) = width.integer_range() {
            self.ranged_int(policy, width, width_lo, width_hi);
        }
        self.intern(Type::WitnessRangedInt {
            policy,
            width,
            lo,
            hi,
        })
    }

    /// The policy, width and inclusive index ends of a witness ranged integer
    /// cell, aliases peeled. `None` for concrete ranged cells and every other
    /// type.
    #[must_use]
    pub fn witness_ranged_parts(
        &self,
        ty: TypeId,
    ) -> Option<(IntPolicy, NumericWidth, IndexId, IndexId)> {
        match self.get(ty) {
            Type::WitnessRangedInt {
                policy,
                width,
                lo,
                hi,
            } => Some((*policy, *width, *lo, *hi)),
            Type::Alias(_, inner) => self.witness_ranged_parts(*inner),
            _ => None,
        }
    }

    /// The policy, width and inclusive range of a ranged integer cell, aliases
    /// peeled. `None` for every other type, including the plain forms.
    #[must_use]
    pub fn ranged_int_parts(&self, ty: TypeId) -> Option<(IntPolicy, NumericWidth, i128, i128)> {
        match self.get(ty) {
            Type::RangedInt {
                policy,
                width,
                lo,
                hi,
            } => Some((*policy, *width, *lo, *hi)),
            Type::Alias(_, inner) => self.ranged_int_parts(*inner),
            _ => None,
        }
    }

    /// The plain type a ranged integer refines: `u8` for a trapping cell,
    /// `wrapping<u8>` or `saturating<u8>` otherwise. Any other type is itself.
    ///
    /// WHY: arithmetic is exact and a range applies only at a store, so a value
    /// read from a ranged cell computes as its width.
    pub fn ranged_int_base(&mut self, ty: TypeId) -> TypeId {
        let parts = self
            .ranged_int_parts(ty)
            .map(|(policy, width, _, _)| (policy, width))
            .or_else(|| {
                self.witness_ranged_parts(ty)
                    .map(|(policy, width, _, _)| (policy, width))
            });
        match parts {
            Some((policy, width)) => {
                let (lo, hi) = width.integer_range().unwrap_or((0, 0));
                self.ranged_int(policy, width, lo, hi)
            }
            None => ty,
        }
    }

    /// [`Self::ranged_int_base`] for a read-only caller. Every ranged cell is
    /// interned together with the plain form it refines, so the lookup finds
    /// it; a type that is not a ranged cell is itself.
    #[must_use]
    pub fn ranged_int_base_existing(&self, ty: TypeId) -> TypeId {
        let Some((policy, width)) = self
            .ranged_int_parts(ty)
            .map(|(policy, width, _, _)| (policy, width))
            .or_else(|| {
                self.witness_ranged_parts(ty)
                    .map(|(policy, width, _, _)| (policy, width))
            })
        else {
            return ty;
        };
        let candidate = match policy {
            IntPolicy::Trapping => Type::SizedNumeric(Primitive::Int, width),
            IntPolicy::Wrapping => Type::ModularWord(width),
            IntPolicy::Saturating => Type::SaturatingWord(width),
        };
        self.find_equal(&candidate).unwrap_or(ty)
    }

    /// Allocate a raw-bits `bN` type.
    pub fn bits(&mut self, width: BitsWidth) -> TypeId {
        self.intern(Type::Bits(width))
    }

    /// Allocate a 4 KiB page-aligned buffer `paginae[N]` / `pN` type.
    pub fn pages(&mut self, count: IndexId) -> TypeId {
        self.intern(Type::Pages { count })
    }

    /// Allocate `lista<b8>`, the type the retired `octeti` word, the
    /// `|de ad be ef|` literal and `insere` of a file produce.
    pub fn octeti_list(&mut self) -> TypeId {
        // Seeded without marking the width: the byte list is the host-carried
        // `octeti` word, not an authored `b8` (device gates key on the latter).
        let byte = self.intern_unmarked(Type::Bits(BitsWidth::B8));
        self.array(byte)
    }

    /// Allocate a ranged float cell (`trapping|saturating<W, lo…hi>`).
    ///
    /// Endpoints are stored as `f64` bits after rounding to `width`; negative zero is
    /// canonicalized to positive zero. Range validation belongs to `resolve_ranged_float`.
    pub fn ranged_float(
        &mut self,
        policy: FloatPolicy,
        width: NumericWidth,
        lo: f64,
        hi: f64,
        hi_inclusive: bool,
    ) -> TypeId {
        let round = |value: f64| {
            if !value.is_finite() {
                return value;
            }
            if let Some(format) = width.float_format() {
                if format.is_exponent_only() {
                    return if value == 0.0 { 0.0 } else { value };
                }
                let rounded = format.round_f64(value);
                return if rounded == 0.0 { 0.0 } else { rounded };
            }
            if value == 0.0 { 0.0 } else { value }
        };
        // Always intern the plain policy-float form beside a ranged cell so a
        // read-only checker can find it again (`ranged_float_base_existing`).
        self.intern(Type::PolicyFloat(policy, width));
        self.intern(Type::RangedFloat {
            policy,
            width,
            lo: round(lo).to_bits(),
            hi: round(hi).to_bits(),
            hi_inclusive,
        })
    }

    /// Allocate a symbolic parameterized binary float (`float[S, E, M]` when at least one
    /// parameter depends on a generic `size` parameter). If all three indices are concrete
    /// literals forming a valid [`FloatFormat`], canonicalizes to `Type::SizedNumeric`.
    pub fn symbolic_float(&mut self, sign: IndexId, exp: IndexId, mant: IndexId) -> TypeId {
        if let (IndexExpr::Literal(s), IndexExpr::Literal(e), IndexExpr::Literal(m)) = (
            self.get_index(sign).clone(),
            self.get_index(exp).clone(),
            self.get_index(mant).clone(),
        ) && let (Some(signed), Ok(exp_bits), Ok(mant_bits)) = (
            match s {
                0 => Some(false),
                1 => Some(true),
                _ => None,
            },
            u8::try_from(e),
            u8::try_from(m),
        ) && let Some(width) = NumericWidth::float_bits(signed, exp_bits, mant_bits)
        {
            return self.sized_numeric(Primitive::Float, width);
        }
        self.intern(Type::SymbolicFloat { sign, exp, mant })
    }

    /// Allocate a symbolic parameterized signed integer (`signed[W]` when the width
    /// depends on a generic `size` parameter). If `width` evaluates to a concrete valid
    /// signed integer width (`2..=65535`), canonicalizes to `Type::SizedNumeric`.
    pub fn symbolic_signed(&mut self, width: IndexId) -> TypeId {
        if let Ok(Some(resolved)) = NumericWidth::parameterized_integer_index(width, true, self) {
            return self.sized_numeric(Primitive::Int, resolved);
        }
        self.intern(Type::SymbolicSigned { width })
    }

    /// Allocate a symbolic parameterized unsigned integer (`unsigned[W]` when the width
    /// depends on a generic `size` parameter). If `width` evaluates to a concrete valid
    /// unsigned integer width (`1..=65535`), canonicalizes to `Type::SizedNumeric`.
    pub fn symbolic_unsigned(&mut self, width: IndexId) -> TypeId {
        if let Ok(Some(resolved)) = NumericWidth::parameterized_integer_index(width, false, self) {
            return self.sized_numeric(Primitive::Int, resolved);
        }
        self.intern(Type::SymbolicUnsigned { width })
    }

    /// Allocate a symbolic parameterized raw-bits type (`bits[W]` when the width
    /// depends on generic `size` parameters, e.g. `bits[S + E + M]`). If `width`
    /// evaluates to a concrete valid raw-bits width (`1..=64`), canonicalizes to `Type::Bits`.
    pub fn symbolic_bits(&mut self, width: IndexId) -> TypeId {
        if let Ok(Some(resolved)) = BitsWidth::parameterized_bits_index(width, self) {
            return self.bits(resolved);
        }
        self.intern(Type::SymbolicBits { width })
    }

    /// Allocate a symbolic parameterized fixed-point decimal (`decimal[W, S]` when width
    /// or scale depends on a generic `size` parameter), returning `Err` if both indices
    /// evaluate to concrete extents that violate the decimal format bounds.
    pub fn try_symbolic_decimal(
        &mut self,
        width: IndexId,
        scale: IndexId,
    ) -> Result<TypeId, crate::WidthLowerIssue> {
        match NumericWidth::parameterized_decimal_indices(width, scale, self)? {
            Some(resolved) => Ok(self.sized_numeric(Primitive::Int, resolved)),
            None => Ok(self.intern(Type::SymbolicDecimal { width, scale })),
        }
    }

    /// Allocate a symbolic parameterized fixed-point decimal (`decimal[W, S]` when width
    /// or scale depends on a generic `size` parameter). If both indices evaluate to a concrete
    /// valid [`DecimalFormat`], canonicalizes to `Type::SizedNumeric`; invalid concrete pairs
    /// stay wrapped in `Type::SymbolicDecimal` so semantic instantiation checks diagnose them
    /// with `SEM008:param_decimal_invalid_format`.
    pub fn symbolic_decimal(&mut self, width: IndexId, scale: IndexId) -> TypeId {
        match self.try_symbolic_decimal(width, scale) {
            Ok(id) => id,
            Err(_) => self.intern(Type::SymbolicDecimal { width, scale }),
        }
    }

    /// Policy, width, rounded endpoint bits and upper-end posture of a ranged float; aliases peeled.
    #[must_use]
    pub fn ranged_float_parts(
        &self,
        ty: TypeId,
    ) -> Option<(FloatPolicy, NumericWidth, u64, u64, bool)> {
        match self.get(ty) {
            Type::RangedFloat {
                policy,
                width,
                lo,
                hi,
                hi_inclusive,
            } => Some((*policy, *width, *lo, *hi, *hi_inclusive)),
            Type::Alias(_, inner) => self.ranged_float_parts(*inner),
            _ => None,
        }
    }

    /// The plain policy-float type refined by a ranged float cell; any other type is itself.
    pub fn ranged_float_base(&mut self, ty: TypeId) -> TypeId {
        match self.ranged_float_parts(ty) {
            Some((policy, width, ..)) => self.intern(Type::PolicyFloat(policy, width)),
            None => ty,
        }
    }

    /// [`Self::ranged_float_base`] for a read-only caller. Every ranged float cell is
    /// interned together with the plain policy float it refines, so the lookup finds it;
    /// a type that is not a ranged float cell is itself.
    #[must_use]
    pub fn ranged_float_base_existing(&self, ty: TypeId) -> TypeId {
        let Some((policy, width, ..)) = self.ranged_float_parts(ty) else {
            return ty;
        };
        self.find_equal(&Type::PolicyFloat(policy, width))
            .unwrap_or(ty)
    }

    /// Allocate `instans<N>` with an explicit precision marker.
    pub fn sized_instans(&mut self, precision: InstansPrecision) -> TypeId {
        self.intern(Type::SizedInstant(precision))
    }

    /// Return an existing sized-numeric id if one is already interned.
    ///
    /// WHY: codegen holds `&TypeTable` (immutable) and cannot intern. The bytes
    /// unify path routes bytes receivers through the list codegen path with a
    /// `numerus<u8>` element type; this lookup finds that id without mutation.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn find_sized_numeric(&self, prim: Primitive, width: NumericWidth) -> Option<TypeId> {
        self.types.iter().enumerate().find_map(|(index, ty)| {
            matches!(ty, Type::SizedNumeric(p, w) if *p == prim && *w == width)
                .then_some(TypeId(index as u32))
        })
    }

    /// Return an existing `ascii[1]` id if one is already interned.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn find_bounded_ascii_one(&self) -> Option<TypeId> {
        self.types.iter().enumerate().find_map(|(index, ty)| {
            matches!(ty, Type::BoundedAscii { capacity } if matches!(self.get_index(*capacity), IndexExpr::Literal(1)))
                .then_some(TypeId(index as u32))
        })
    }

    /// Return an existing `string[1]` (`textus[1]`) id if one is already interned.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn find_bounded_string_one(&self) -> Option<TypeId> {
        self.types.iter().enumerate().find_map(|(index, ty)| {
            matches!(ty, Type::BoundedString { capacity } if matches!(self.get_index(*capacity), IndexExpr::Literal(1)))
                .then_some(TypeId(index as u32))
        })
    }

    /// Remove an uninhabited optional error channel, including transparent aliases.
    /// Open type parameters remain present until their substitution is known.
    #[must_use]
    pub fn inhabited_error_channel(&self, err: Option<TypeId>) -> Option<TypeId> {
        err.filter(|&ty| !self.equals(ty, self.primitive(Primitive::Never)))
    }

    /// Intern a callable's contract type from `sig`; a structurally identical
    /// signature already present shares its entry.
    pub fn function(&mut self, sig: FuncSig) -> TypeId {
        self.intern(Type::Func(sig))
    }

    /// Return whether two table-local type IDs describe the same semantic shape.
    ///
    /// Results are memoized by ordered pair so recursive structural walks do
    /// not repeat work for the same `(TypeId, TypeId)`. The memo is valid for
    /// the lifetime of the table: adding new interned types does not change
    /// [`type_equal`](Self::type_equal) for existing pairs.
    #[must_use]
    pub fn equals(&self, a: TypeId, b: TypeId) -> bool {
        if a == b {
            return true;
        }
        let key = if a.0 <= b.0 { (a, b) } else { (b, a) };
        if let Some(&cached) = self.equals_memo.borrow().get(&key) {
            return cached;
        }
        let result = self.type_equal(self.get(a), self.get(b));
        self.equals_memo.borrow_mut().insert(key, result);
        result
    }

    /// Compare two checked application arguments: types by [`Self::equals`],
    /// sizes by [`Self::index_equals`], policies by exact equality; distinct sorts never match.
    fn applied_args_equal(&self, a: AppliedArg, b: AppliedArg) -> bool {
        match (a, b) {
            (AppliedArg::Type(a), AppliedArg::Type(b)) => self.equals(a, b),
            (AppliedArg::Size(a), AppliedArg::Size(b)) => self.index_equals(a, b),
            (AppliedArg::Policy(a), AppliedArg::Policy(b)) => a == b,
            (AppliedArg::Type(_), AppliedArg::Size(_) | AppliedArg::Policy(_))
            | (AppliedArg::Size(_), AppliedArg::Type(_) | AppliedArg::Policy(_))
            | (AppliedArg::Policy(_), AppliedArg::Type(_) | AppliedArg::Size(_)) => false,
        }
    }

    /// Compare two type values structurally, using [`equals`](Self::equals) for
    /// child `TypeId`s so alias peeling and numeric coercion are honored. The
    /// comparison core is [`Self::type_equal_with_seen`]; this entry point
    /// starts a fresh alias-path guard per comparison.
    ///
    /// Cyclic alias chains (`typus A = B` / `typus B = A`) fail closed through
    /// [`Self::type_equal_with_seen`] instead of overflowing the stack.
    fn type_equal(&self, a: &Type, b: &Type) -> bool {
        let mut seen = FxHashSet::default();
        self.type_equal_with_seen(a, b, &mut seen)
    }

    /// Structural comparison core with an alias-path cycle guard.
    ///
    /// `seen` tracks the interned reference pair currently on the comparison
    /// path. Types are interned, so `&Type` identity is stable per id; a
    /// repeated pair on one path means a cyclic alias chain and returns
    /// `false` (fail-closed), mirroring [`Self::nullable_inner_with_seen`].
    #[allow(clippy::too_many_lines, clippy::match_same_arms)]
    fn type_equal_with_seen(
        &self,
        a: &Type,
        b: &Type,
        seen: &mut FxHashSet<(usize, usize)>,
    ) -> bool {
        let key = (
            std::ptr::from_ref(a) as usize,
            std::ptr::from_ref(b) as usize,
        );
        if !seen.insert(key) {
            return false;
        }
        match (a, b) {
            (Type::Rational, Type::Rational) => true,
            (Type::Primitive(pa), Type::Primitive(pb)) => {
                pa == pb
                    || matches!(
                        (pa, pb),
                        (Primitive::Int, Primitive::Signed) | (Primitive::Signed, Primitive::Int)
                    )
            }
            (Type::SizedNumeric(pa, aw), Type::SizedNumeric(pb, bw)) => pa == pb && aw == bw,
            (Type::Bits(aw), Type::Bits(bw)) => aw == bw,
            (Type::ModularWord(aw), Type::ModularWord(bw))
            | (Type::SaturatingWord(aw), Type::SaturatingWord(bw)) => aw == bw,
            (
                Type::RangedInt {
                    policy: ap,
                    width: aw,
                    lo: alo,
                    hi: ahi,
                },
                Type::RangedInt {
                    policy: bp,
                    width: bw,
                    lo: blo,
                    hi: bhi,
                },
            ) => ap == bp && aw == bw && alo == blo && ahi == bhi,
            (
                Type::WitnessRangedInt {
                    policy: ap,
                    width: aw,
                    lo: alo,
                    hi: ahi,
                },
                Type::WitnessRangedInt {
                    policy: bp,
                    width: bw,
                    lo: blo,
                    hi: bhi,
                },
            ) => {
                ap == bp
                    && aw == bw
                    && self.index_equals(*alo, *blo)
                    && self.index_equals(*ahi, *bhi)
            }
            (Type::PolicyFloat(ap, aw), Type::PolicyFloat(bp, bw)) => ap == bp && aw == bw,
            (
                Type::RangedFloat {
                    policy: ap,
                    width: aw,
                    lo: alo,
                    hi: ahi,
                    hi_inclusive: ai,
                },
                Type::RangedFloat {
                    policy: bp,
                    width: bw,
                    lo: blo,
                    hi: bhi,
                    hi_inclusive: bi,
                },
            ) => ap == bp && aw == bw && alo == blo && ahi == bhi && ai == bi,
            (
                Type::SymbolicFloat {
                    sign: a_s,
                    exp: a_e,
                    mant: a_m,
                },
                Type::SymbolicFloat {
                    sign: b_s,
                    exp: b_e,
                    mant: b_m,
                },
            ) => {
                self.index_equals(*a_s, *b_s)
                    && self.index_equals(*a_e, *b_e)
                    && self.index_equals(*a_m, *b_m)
            }
            (Type::SymbolicSigned { width: a }, Type::SymbolicSigned { width: b })
            | (Type::SymbolicUnsigned { width: a }, Type::SymbolicUnsigned { width: b }) => {
                crate::index_terms_linear_equal(*a, *b, self)
            }
            (Type::SymbolicBits { width: a }, Type::SymbolicBits { width: b }) => {
                crate::index_terms_linear_equal(*a, *b, self)
            }
            (
                Type::SymbolicDecimal {
                    width: a_w,
                    scale: a_s,
                },
                Type::SymbolicDecimal {
                    width: b_w,
                    scale: b_s,
                },
            ) => self.index_equals(*a_w, *b_w) && self.index_equals(*a_s, *b_s),
            (Type::SizedInstant(ap), Type::SizedInstant(bp)) => ap == bp,
            // Bare seconds default and explicit `instans<N>` are distinct semantic types.
            (Type::Primitive(Primitive::Instant), Type::SizedInstant(_))
            | (Type::SizedInstant(_), Type::Primitive(Primitive::Instant)) => false,
            (
                Type::Primitive(Primitive::Int | Primitive::Signed),
                Type::SizedNumeric(Primitive::Int, NumericWidth::I64),
            )
            | (
                Type::SizedNumeric(Primitive::Int, NumericWidth::I64),
                Type::Primitive(Primitive::Int | Primitive::Signed),
            ) => true,
            (
                Type::Primitive(Primitive::Unsigned),
                Type::SizedNumeric(Primitive::Int, NumericWidth::U64),
            )
            | (
                Type::SizedNumeric(Primitive::Int, NumericWidth::U64),
                Type::Primitive(Primitive::Unsigned),
            ) => true,
            (
                Type::Primitive(Primitive::Decimal),
                Type::SizedNumeric(Primitive::Int, NumericWidth::D64),
            )
            | (
                Type::SizedNumeric(Primitive::Int, NumericWidth::D64),
                Type::Primitive(Primitive::Decimal),
            ) => true,
            (
                Type::Primitive(Primitive::Float),
                Type::SizedNumeric(Primitive::Float, NumericWidth::F64),
            )
            | (
                Type::SizedNumeric(Primitive::Float, NumericWidth::F64),
                Type::Primitive(Primitive::Float),
            ) => true,
            (Type::Tensor(ae, a_shape), Type::Tensor(be, b_shape)) => {
                self.equals(*ae, *be) && self.index_equals(*a_shape, *b_shape)
            }
            (Type::Vector(ae, a_width), Type::Vector(be, b_width)) => {
                self.equals(*ae, *be) && self.index_equals(*a_width, *b_width)
            }
            (Type::Matrix(ae, a_shape), Type::Matrix(be, b_shape)) => {
                self.equals(*ae, *be) && self.index_equals(*a_shape, *b_shape)
            }
            (Type::Sparse(ae, a_shape), Type::Sparse(be, b_shape)) => {
                self.equals(*ae, *be) && self.index_equals(*a_shape, *b_shape)
            }
            (Type::Atomic(ae), Type::Atomic(be)) => self.equals(*ae, *be),
            (Type::Complex(ae), Type::Complex(be)) => self.equals(*ae, *be),
            (Type::Range(ae, a_step), Type::Range(be, b_step)) => {
                self.equals(*ae, *be) && self.index_equals(*a_step, *b_step)
            }
            (Type::Array(ae), Type::Array(be))
            | (Type::Option(ae), Type::Option(be))
            | (Type::Set(ae), Type::Set(be))
            | (Type::Promise(ae), Type::Promise(be))
            | (Type::Cursor(ae), Type::Cursor(be))
            | (Type::Queue(ae), Type::Queue(be))
            | (Type::Stack(ae), Type::Stack(be)) => self.equals(*ae, *be),
            (
                Type::Heap {
                    element: ae,
                    capacity: ac,
                    direction: ad,
                },
                Type::Heap {
                    element: be,
                    capacity: bc,
                    direction: bd,
                },
            ) => {
                self.equals(*ae, *be)
                    && ad == bd
                    && match (ac, bc) {
                        (None, None) => true,
                        (Some(ac), Some(bc)) => self.index_equals(*ac, *bc),
                        _ => false,
                    }
            }
            (
                Type::BoundedArray {
                    element: ae,
                    capacity: ac,
                },
                Type::BoundedArray {
                    element: be,
                    capacity: bc,
                },
            ) => self.equals(*ae, *be) && self.index_equals(*ac, *bc),
            (
                Type::RangedArray {
                    element: ae,
                    min: a_min,
                    max: a_max,
                },
                Type::RangedArray {
                    element: be,
                    min: b_min,
                    max: b_max,
                },
            ) => self.equals(*ae, *be) && a_min == b_min && a_max == b_max,
            (
                Type::BoundedQueue {
                    element: ae,
                    capacity: ac,
                },
                Type::BoundedQueue {
                    element: be,
                    capacity: bc,
                },
            )
            | (
                Type::BoundedStack {
                    element: ae,
                    capacity: ac,
                },
                Type::BoundedStack {
                    element: be,
                    capacity: bc,
                },
            ) => self.equals(*ae, *be) && self.index_equals(*ac, *bc),
            (Type::BoundedString { capacity: ac }, Type::BoundedString { capacity: bc })
            | (Type::BoundedAscii { capacity: ac }, Type::BoundedAscii { capacity: bc })
            | (Type::BoundedBytes { capacity: ac }, Type::BoundedBytes { capacity: bc })
            | (Type::Pages { count: ac }, Type::Pages { count: bc }) => self.index_equals(*ac, *bc),
            (Type::PromiseFailable(at, ae), Type::PromiseFailable(bt, be)) => {
                self.equals(*at, *bt) && self.equals(*ae, *be)
            }
            (Type::AsyncCursor(ai, ae), Type::AsyncCursor(bi, be)) => {
                self.equals(*ai, *bi) && self.equals(*ae, *be)
            }
            (Type::Map(ak, av), Type::Map(bk, bv))
            | (Type::Ledger(ak, av), Type::Ledger(bk, bv)) => {
                self.equals(*ak, *bk) && self.equals(*av, *bv)
            }
            (Type::Record(a_fields), Type::Record(b_fields)) => {
                a_fields.len() == b_fields.len()
                    && a_fields.iter().all(|(name, a_ty)| {
                        b_fields
                            .get(name)
                            .is_some_and(|b_ty| self.equals(*a_ty, *b_ty))
                    })
            }
            (Type::Tuple(a_elems), Type::Tuple(b_elems)) => {
                a_elems.len() == b_elems.len()
                    && a_elems
                        .iter()
                        .zip(b_elems.iter())
                        .all(|(a_elem, b_elem)| self.equals(*a_elem, *b_elem))
            }
            (Type::Ref(am, ai), Type::Ref(bm, bi)) => am == bm && self.equals(*ai, *bi),
            (Type::Struct(a_def), Type::Struct(b_def))
            | (Type::Enum(a_def), Type::Enum(b_def))
            | (Type::Interface(a_def), Type::Interface(b_def))
            | (Type::Space(a_def), Type::Space(b_def)) => a_def == b_def,
            (Type::Point(a_space), Type::Point(b_space)) => self.space_refs_equal(a_space, b_space),
            (Type::Alias(_, a_inner), _) => self.type_equal_with_seen(self.get(*a_inner), b, seen),
            (_, Type::Alias(_, b_inner)) => self.type_equal_with_seen(a, self.get(*b_inner), seen),
            (Type::Func(a_sig), Type::Func(b_sig)) => {
                a_sig.is_capturing == b_sig.is_capturing
                    && a_sig.is_pure == b_sig.is_pure
                    && a_sig.is_readonly == b_sig.is_readonly
                    && a_sig.is_static == b_sig.is_static
                    && self.func_sig_base_equal(a_sig, b_sig)
            }
            (Type::Param(a_name), Type::Param(b_name)) => a_name == b_name,
            (Type::Applied(a_base, a_args), Type::Applied(b_base, b_args)) => {
                a_args.len() == b_args.len()
                    && self.equals(*a_base, *b_base)
                    && a_args
                        .iter()
                        .zip(b_args.iter())
                        .all(|(a_arg, b_arg)| self.applied_args_equal(*a_arg, *b_arg))
            }
            (Type::Infer(a_var), Type::Infer(b_var)) => a_var == b_var,
            (Type::InferUnion(a_var), Type::InferUnion(b_var)) => a_var == b_var,
            (
                Type::MarkerHole {
                    family: af,
                    var: av,
                },
                Type::MarkerHole {
                    family: bf,
                    var: bv,
                },
            ) => af == bf && av == bv,
            (Type::Union(a_types), Type::Union(b_types)) => {
                self.union_members_equal(a_types, b_types)
            }
            (Type::Intersection(a_types), Type::Intersection(b_types)) => {
                self.union_members_equal(a_types, b_types)
            }
            (Type::Error, Type::Error) => true,
            _ => false,
        }
    }

    /// Unordered multiset equality of union/intersection member lists.
    ///
    /// Each member must consume a distinct `equals`-equal partner. Tries a
    /// keyed grouping first ([`Self::union_member_sort_key`] runs put
    /// equal-semantic members next to each other) and falls back to the full
    /// semantic matcher below when the keyed path cannot establish equality.
    fn union_members_equal(&self, a_types: &[TypeId], b_types: &[TypeId]) -> bool {
        if a_types.len() != b_types.len() {
            return self.union_members_equal_semantic(a_types, b_types);
        }
        if a_types.is_empty() {
            return true;
        }

        // Sort by the semantic key used for union deduplication. Semantically
        // equal members usually share a key, so matching can stay within
        // corresponding key runs instead of scanning the entire other union.
        let mut a_sorted: Vec<TypeId> = a_types.to_vec();
        let mut b_sorted: Vec<TypeId> = b_types.to_vec();
        a_sorted.sort_unstable_by_key(|id| (self.union_member_sort_key(*id).0, id.0));
        b_sorted.sort_unstable_by_key(|id| (self.union_member_sort_key(*id).0, id.0));

        // Fast path: identical TypeId multisets (common after hash-cons).
        if a_sorted == b_sorted {
            return true;
        }

        // Equal keys are only a necessary condition: aliases and numeric
        // coercions still need semantic matching, and duplicate members must
        // consume distinct entries on the other side. A keyed-path failure
        // must fall back because equals can coerce at any nesting depth.
        let mut a_start = 0;
        let mut b_start = 0;
        let keyed_match =
            'keyed: {
                while a_start < a_sorted.len() {
                    let a_key = self.union_member_sort_key(a_sorted[a_start]);
                    let a_end = a_sorted[a_start..]
                        .iter()
                        .position(|id| self.union_member_sort_key(*id) != a_key)
                        .map_or(a_sorted.len(), |offset| a_start + offset);

                    if b_start == b_sorted.len()
                        || self.union_member_sort_key(b_sorted[b_start]) != a_key
                    {
                        break 'keyed false;
                    }
                    let b_end = b_sorted[b_start..]
                        .iter()
                        .position(|id| self.union_member_sort_key(*id) != a_key)
                        .map_or(b_sorted.len(), |offset| b_start + offset);
                    if a_end - a_start != b_end - b_start {
                        break 'keyed false;
                    }

                    let mut matched = vec![false; b_end - b_start];
                    for a_ty in &a_sorted[a_start..a_end] {
                        let Some(index) = b_sorted[b_start..b_end].iter().enumerate().find_map(
                            |(index, b_ty)| {
                                (!matched[index] && self.equals(*a_ty, *b_ty)).then_some(index)
                            },
                        ) else {
                            break 'keyed false;
                        };
                        matched[index] = true;
                    }

                    a_start = a_end;
                    b_start = b_end;
                }
                b_start == b_sorted.len()
            };

        if keyed_match {
            return true;
        }

        self.union_members_equal_semantic(a_types, b_types)
    }

    /// Full semantic multiset matching used when the keyed positive path cannot
    /// establish equality. The key is only an optimization and never proves
    /// inequality because nested coercions can make different keys equal.
    fn union_members_equal_semantic(&self, a_types: &[TypeId], b_types: &[TypeId]) -> bool {
        if a_types.len() != b_types.len() {
            return false;
        }
        if a_types.is_empty() {
            return true;
        }

        let mut a_sorted: Vec<TypeId> = a_types.to_vec();
        let mut b_sorted: Vec<TypeId> = b_types.to_vec();
        a_sorted.sort_unstable_by_key(|id| id.0);
        b_sorted.sort_unstable_by_key(|id| id.0);

        if a_sorted == b_sorted {
            return true;
        }

        let mut matched = vec![false; b_sorted.len()];
        for a_ty in &a_sorted {
            let Some(index) = b_sorted.iter().enumerate().find_map(|(index, b_ty)| {
                (!matched[index] && self.equals(*a_ty, *b_ty)).then_some(index)
            }) else {
                return false;
            };
            matched[index] = true;
        }

        true
    }

    /// Compare two declared type-parameter constraints: `OneOf` sets as
    /// unordered member lists, `Implet` witnesses contract-by-contract in
    /// declared order with argument-wise type equality.
    fn type_param_constraint_equal(
        &self,
        a: &TypeParamConstraint,
        b: &TypeParamConstraint,
    ) -> bool {
        match (a, b) {
            (TypeParamConstraint::Any, TypeParamConstraint::Any) => true,
            (TypeParamConstraint::Float, TypeParamConstraint::Float)
            | (TypeParamConstraint::Signed, TypeParamConstraint::Signed)
            | (TypeParamConstraint::Unsigned, TypeParamConstraint::Unsigned)
            | (TypeParamConstraint::Bits, TypeParamConstraint::Bits)
            | (TypeParamConstraint::Word, TypeParamConstraint::Word)
            | (TypeParamConstraint::Page, TypeParamConstraint::Page)
            | (TypeParamConstraint::Decimal, TypeParamConstraint::Decimal) => true,
            (TypeParamConstraint::OneOf(a_types), TypeParamConstraint::OneOf(b_types)) => {
                self.union_members_equal(a_types, b_types)
            }
            (TypeParamConstraint::Implements(a_refs), TypeParamConstraint::Implements(b_refs)) => {
                a_refs.len() == b_refs.len()
                    && a_refs.iter().zip(b_refs).all(|(a_ref, b_ref)| {
                        a_ref.contract == b_ref.contract
                            && a_ref.args.len() == b_ref.args.len()
                            && a_ref
                                .args
                                .iter()
                                .zip(&b_ref.args)
                                .all(|(a_arg, b_arg)| self.equals(*a_arg, *b_arg))
                    })
            }
            _ => false,
        }
    }

    /// Compare two generic-parameter defaults: the kinds must match and the
    /// values be equal; a declared default equals only a declared default.
    fn generic_param_defaults_equal(
        &self,
        a: Option<&SemanticGenericParamDefault>,
        b: Option<&SemanticGenericParamDefault>,
    ) -> bool {
        match (a, b) {
            (
                Some(SemanticGenericParamDefault::Type(a_ty)),
                Some(SemanticGenericParamDefault::Type(b_ty)),
            ) => self.equals(*a_ty, *b_ty),
            (
                Some(SemanticGenericParamDefault::Size(a_value)),
                Some(SemanticGenericParamDefault::Size(b_value)),
            ) => a_value == b_value,
            (
                Some(SemanticGenericParamDefault::PolicyName(a_member)),
                Some(SemanticGenericParamDefault::PolicyName(b_member)),
            ) => a_member == b_member,
            (
                Some(SemanticGenericParamDefault::Policy(a_policy)),
                Some(SemanticGenericParamDefault::Policy(b_policy)),
            ) => a_policy == b_policy,
            (None, None) => true,
            _ => false,
        }
    }

    /// Return whether a value of type `from` can be used where `to` is expected.
    ///
    /// This is a semantic compatibility relation, not identity. It encodes the
    /// language's implicit widening and optional/union acceptance rules while
    /// keeping `ignotum` one-way: concrete values may flow into it, but unknown
    /// values do not silently become concrete.
    #[must_use]
    #[allow(clippy::match_same_arms)]
    pub fn is_assignable(&self, from: TypeId, to: TypeId) -> bool {
        if self.equals(from, to) {
            return true;
        }
        // Directional key: `is_assignable(a, b)` and `is_assignable(b, a)` are
        // distinct queries (widening / optional / `ignotum`-sink rules are
        // one-way), so unlike `equals_memo` the pair is NOT min/max ordered.
        let key = (from, to);
        if let Some(&cached) = self.assignable_memo.borrow().get(&key) {
            return cached;
        }

        let result = self.is_assignable_inner(from, to);
        self.assignable_memo.borrow_mut().insert(key, result);
        result
    }

    /// Unmemoized recursion core of [`Self::is_assignable`].
    ///
    /// Holds the structural match body; recursive calls re-enter the memoized
    /// [`Self::is_assignable`], so every subquery is cached too. Split out so the
    /// memo plumbing does not count toward the pedantic `too_many_lines` gate
    /// on the public entry point.
    #[allow(clippy::match_same_arms, clippy::too_many_lines)]
    fn is_assignable_inner(&self, from: TypeId, to: TypeId) -> bool {
        let from_ty = self.get(from);
        let to_ty = self.get(to);

        match (from_ty, to_ty) {
            // Peel alias wrappers so numeric/instans carrier rules fire on
            // the underlying type.
            (Type::Alias(_, a_inner), _) => self.is_assignable(*a_inner, to),
            (_, Type::Alias(_, b_inner)) => self.is_assignable(from, *b_inner),

            // `ignotum` is an unknown sink: values can flow into it, but not out without cast/narrowing.
            (Type::Primitive(Primitive::Unknown), _) => false,
            // `ignotum` accepts any concrete value; must fire before tighter rejections.
            (_, Type::Primitive(Primitive::Unknown)) => true,

            (Type::Union(from_types), _) => from_types
                .iter()
                .all(|member| self.is_assignable(*member, to)),

            (_, Type::Union(to_types)) => to_types
                .iter()
                .any(|member| self.is_assignable(from, *member)),

            // `nihil` can satisfy optional destinations without inventing a concrete inner value.
            (Type::Primitive(Primitive::None), Type::Option(_)) => true,

            (Type::Option(from_inner), Type::Option(to_inner)) => {
                self.is_assignable(*from_inner, *to_inner)
            }

            // WHY: bare `←` may assign `Option<T>` into `T`; Rust codegen unwraps.
            // Tuples are NOT defaultable: rejecting bare unwrap of Option<iuncta<...>>.
            (Type::Option(from_inner), _) if matches!(self.get(*from_inner), Type::Tuple(_)) => {
                false
            }
            (Type::Option(from_inner), _) => self.is_assignable(*from_inner, to),

            (_, Type::Option(inner)) => self.is_assignable(from, *inner),

            // Numeric widening is implicit; narrowing remains an explicit operation.
            (from_ty, to_ty) if is_numeric_carrier(from_ty) && is_numeric_carrier(to_ty) => {
                is_numeric_assignable(self, from, to)
            }

            // WHY: coarse→fine instans widening is lossless; fine→coarse requires `↦`.
            (from_ty, to_ty) if is_instans_carrier(from_ty) && is_instans_carrier(to_ty) => {
                is_instans_assignable(self, from, to)
            }

            // ASCII machine text widens to Unicode `textus`. A character
            // literal `'x'` is `ascii<1>` (`BoundedAscii { capacity: 1 }`)
            // and uses the same payload widening. Multi-char `ascii<N>`
            // reaches text through the explicit bounded-string conversion,
            // not implicit widening.
            (from_ty, Type::Primitive(Primitive::String))
                if self.ascii_payload_widens_to_textus_ty(from_ty) =>
            {
                true
            }

            // Scalar Faber values widen into dynamic `valor` for captured template params.
            (
                Type::Primitive(
                    Primitive::None
                    | Primitive::Bool
                    | Primitive::Int
                    | Primitive::Signed
                    | Primitive::Unsigned
                    | Primitive::Float
                    | Primitive::Decimal
                    | Primitive::String
                    | Primitive::Ascii,
                ),
                Type::Primitive(Primitive::Value),
            ) => true,
            (
                Type::SizedNumeric(Primitive::Int | Primitive::Float, _),
                Type::Primitive(Primitive::Value),
            ) => true,
            (Type::Array(_) | Type::Map(_, _), Type::Primitive(Primitive::Value)) => true,
            // The internal byte-buffer carrier widens to `valor` like any list.
            (Type::Primitive(Primitive::Bytes), Type::Primitive(Primitive::Value)) => true,
            // Exact-length text/ASCII carriers widen to `valor` like `string` / `ascii`.
            (
                Type::BoundedString { .. } | Type::BoundedAscii { .. },
                Type::Primitive(Primitive::Value),
            ) => true,

            (
                Type::SymbolicFloat {
                    sign: a_s,
                    exp: a_e,
                    mant: a_m,
                },
                Type::SymbolicFloat {
                    sign: b_s,
                    exp: b_e,
                    mant: b_m,
                },
            ) => {
                self.index_equals(*a_s, *b_s)
                    && self.index_equals(*a_e, *b_e)
                    && self.index_equals(*a_m, *b_m)
            }
            // As for concrete integer widening, these flows are lossless and node-free.
            (Type::SymbolicSigned { width: a }, Type::SymbolicSigned { width: b })
            | (Type::SymbolicUnsigned { width: a }, Type::SymbolicUnsigned { width: b }) => {
                crate::index_terms_linear_const_delta(*a, *b, self).is_some_and(|delta| delta <= 0)
                    || crate::index_terms_linear_equal(*a, *b, self)
            }
            (Type::SymbolicUnsigned { width: a }, Type::SymbolicSigned { width: b }) => {
                crate::index_terms_linear_const_delta(*a, *b, self).is_some_and(|delta| delta < 0)
            }
            (Type::SymbolicBits { width: a }, Type::SymbolicBits { width: b }) => {
                crate::index_terms_linear_equal(*a, *b, self)
            }
            (
                Type::SymbolicDecimal {
                    width: a_w,
                    scale: a_s,
                },
                Type::SymbolicDecimal {
                    width: b_w,
                    scale: b_s,
                },
            ) => self.index_equals(*a_w, *b_w) && self.index_equals(*a_s, *b_s),
            (
                Type::SymbolicFloat { .. }
                | Type::SymbolicSigned { .. }
                | Type::SymbolicUnsigned { .. }
                | Type::SymbolicBits { .. }
                | Type::SymbolicDecimal { .. },
                Type::Primitive(Primitive::Value),
            ) => true,

            // Complex value types are invariant in their component float width;
            // explicit `↦` converts between component widths.
            (Type::Complex(from_elem), Type::Complex(to_elem)) => self.equals(*from_elem, *to_elem),
            (Type::Complex(_), Type::Primitive(Primitive::Value)) => true,

            // Structural assignability: type-argument positions are invariant
            // everywhere. A container of one element type never stands in for
            // a container of another, because the shared storage would be
            // written through the wrong policy. Fresh literals are not
            // affected: their elements are stores into the expected element
            // type and are typed before they get here.

            // Applied: generic application is invariant (type args are structural).
            (Type::Applied(_, _), Type::Applied(_, _)) => self.equals(from, to),

            (Type::Tuple(from_elems), Type::Tuple(to_elems)) => {
                from_elems.len() == to_elems.len()
                    && from_elems
                        .iter()
                        .zip(to_elems.iter())
                        .all(|(f, t)| self.equals(*f, *t))
            }

            // Steps are part of the type identity: assigning across steps is a
            // type error, never a silent conversion.
            (Type::Range(from_bound, from_step), Type::Range(to_bound, to_step)) => {
                self.index_equals(*from_step, *to_step)
                    && self.is_assignable(*from_bound, *to_bound)
            }

            (Type::Array(from_elem), Type::Array(to_elem))
            | (Type::Set(from_elem), Type::Set(to_elem))
            | (Type::Promise(from_elem), Type::Promise(to_elem))
            | (Type::Cursor(from_elem), Type::Cursor(to_elem))
            | (Type::Queue(from_elem), Type::Queue(to_elem))
            | (Type::Stack(from_elem), Type::Stack(to_elem)) => self.equals(*from_elem, *to_elem),

            // A heap's element, direction and capacity are all invariant: a
            // descending heap is never assignable to an ascending one.
            (
                Type::Heap {
                    element: from_elem,
                    capacity: from_cap,
                    direction: from_dir,
                },
                Type::Heap {
                    element: to_elem,
                    capacity: to_cap,
                    direction: to_dir,
                },
            ) => {
                self.equals(*from_elem, *to_elem)
                    && from_dir == to_dir
                    && match (from_cap, to_cap) {
                        (None, None) => true,
                        (Some(from_cap), Some(to_cap)) => self.index_equals(*from_cap, *to_cap),
                        _ => false,
                    }
            }

            // Infallible promissum<T> widens to promissum<T ⇥ E> (numquam bottom).
            (Type::PromiseFailable(ft, fe), Type::PromiseFailable(tt, te)) => {
                self.equals(*ft, *tt) && self.equals(*fe, *te)
            }
            (Type::Promise(ft), Type::PromiseFailable(tt, _te)) => self.equals(*ft, *tt),
            // Failable promises do not narrow to infallible (erases the alternate channel).
            (Type::PromiseFailable(_, _), Type::Promise(_)) => false,

            (Type::AsyncCursor(fi, fe), Type::AsyncCursor(ti, te)) => {
                self.equals(*fi, *ti) && self.equals(*fe, *te)
            }

            (Type::Map(from_key, from_val), Type::Map(to_key, to_val))
            | (Type::Ledger(from_key, from_val), Type::Ledger(to_key, to_val)) => {
                self.equals(*from_key, *to_key) && self.equals(*from_val, *to_val)
            }

            // Indexed containers: element, shape and width all invariant.
            (Type::Tensor(from_elem, from_shape), Type::Tensor(to_elem, to_shape))
            | (Type::Vector(from_elem, from_shape), Type::Vector(to_elem, to_shape))
            | (Type::Matrix(from_elem, from_shape), Type::Matrix(to_elem, to_shape))
            | (Type::Sparse(from_elem, from_shape), Type::Sparse(to_elem, to_shape)) => {
                self.equals(*from_elem, *to_elem) && self.index_equals(*from_shape, *to_shape)
            }

            // Bounded buffers: element invariant, capacity invariant except
            // for ascii's directional widening rule. Bare primitives are not
            // assignable to or from bounded forms; the one-byte char carrier
            // (`'x'` as `ascii<1>`) is the sole implicit bridge into bare
            // ascii.
            (
                Type::BoundedArray {
                    element: from_elem,
                    capacity: from_cap,
                },
                Type::BoundedArray {
                    element: to_elem,
                    capacity: to_cap,
                },
            ) => self.equals(*from_elem, *to_elem) && self.index_equals(*from_cap, *to_cap),
            (
                Type::RangedArray {
                    element: from_elem,
                    min: from_min,
                    max: from_max,
                },
                Type::RangedArray {
                    element: to_elem,
                    min: to_min,
                    max: to_max,
                },
            ) => self.equals(*from_elem, *to_elem) && from_min == to_min && from_max == to_max,
            (
                Type::BoundedQueue {
                    element: from_elem,
                    capacity: from_cap,
                },
                Type::BoundedQueue {
                    element: to_elem,
                    capacity: to_cap,
                },
            )
            | (
                Type::BoundedStack {
                    element: from_elem,
                    capacity: from_cap,
                },
                Type::BoundedStack {
                    element: to_elem,
                    capacity: to_cap,
                },
            ) => self.equals(*from_elem, *to_elem) && self.index_equals(*from_cap, *to_cap),
            (
                Type::BoundedString { capacity: from_cap },
                Type::BoundedString { capacity: to_cap },
            )
            | (
                Type::BoundedAscii { capacity: from_cap },
                Type::BoundedAscii { capacity: to_cap },
            )
            | (
                Type::BoundedBytes { capacity: from_cap },
                Type::BoundedBytes { capacity: to_cap },
            )
            | (Type::Pages { count: from_cap }, Type::Pages { count: to_cap }) => {
                self.index_equals(*from_cap, *to_cap)
            }
            (Type::BoundedString { .. }, Type::Primitive(Primitive::String))
            | (Type::BoundedAscii { .. }, Type::Primitive(Primitive::Ascii)) => true,

            // Function subtyping: `capture-free <: capturing`, `pure <: impure`,
            // `readonly <: mutable-capable`, and `static <: allocating`.
            (Type::Func(from_sig), Type::Func(to_sig)) => {
                (to_sig.is_capturing || !from_sig.is_capturing)
                    && (!to_sig.is_pure || from_sig.is_pure)
                    && (!to_sig.is_readonly || from_sig.is_readonly)
                    && (!to_sig.is_static || from_sig.is_static)
                    && self.func_sig_base_equal(from_sig, to_sig)
            }

            _ => false,
        }
    }

    /// Compare two function signatures ignoring `is_capturing`, `is_pure`, `is_readonly`,
    /// and `is_static` qualifiers.
    fn func_sig_base_equal(&self, a_sig: &FuncSig, b_sig: &FuncSig) -> bool {
        a_sig.type_params.len() == b_sig.type_params.len()
            && a_sig
                .type_params
                .iter()
                .zip(b_sig.type_params.iter())
                .all(|(a_param, b_param)| {
                    a_param.name == b_param.name
                        && a_param.sort == b_param.sort
                        && self
                            .type_param_constraint_equal(&a_param.constraint, &b_param.constraint)
                        && self.generic_param_defaults_equal(
                            a_param.default.as_ref(),
                            b_param.default.as_ref(),
                        )
                })
            && a_sig.params.len() == b_sig.params.len()
            && a_sig
                .params
                .iter()
                .zip(b_sig.params.iter())
                .all(|(a_param, b_param)| {
                    a_param.mode == b_param.mode
                        && a_param.optional == b_param.optional
                        && a_param.sponte == b_param.sponte
                        && self.equals(a_param.ty, b_param.ty)
                })
            && self.equals(a_sig.ret, b_sig.ret)
            && match (a_sig.err, b_sig.err) {
                (Some(a_err), Some(b_err)) => self.equals(a_err, b_err),
                (None, None) => true,
                _ => false,
            }
            && a_sig.is_async == b_sig.is_async
            && a_sig.is_generator == b_sig.is_generator
    }

    /// Whether an ASCII payload widens implicitly to `textus`.
    ///
    /// Bare `ascii` and the one-scalar string `'x'` (`ascii<1>`) qualify.
    /// Multi-char `ascii<N>` does not widen implicitly; the bounded-string
    /// conversion owns bounded→unbounded conversion explicitly.
    #[must_use]
    pub fn ascii_payload_widens_to_textus(&self, from: TypeId) -> bool {
        self.ascii_payload_widens_to_textus_ty(self.get(from))
    }

    /// Value-level core of [`Self::ascii_payload_widens_to_textus`]: aliases
    /// peel, and only bare `ascii` or `ascii<1>` qualify.
    fn ascii_payload_widens_to_textus_ty(&self, from_ty: &Type) -> bool {
        match from_ty {
            Type::Alias(_, inner) => self.ascii_payload_widens_to_textus(*inner),
            Type::Primitive(Primitive::Ascii) => true,
            Type::BoundedAscii { capacity } => {
                matches!(self.get_index(*capacity), IndexExpr::Literal(1))
            }
            _ => false,
        }
    }
}

impl Default for TypeTable {
    fn default() -> Self {
        Self::new()
    }
}

/// One checked argument in a nominal or alias application.
///
/// Type and compile-time index arguments remain distinct all the way through
/// the semantic arena. Unsupported consumers must reject `Size` explicitly
/// rather than manufacturing a `TypeId`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AppliedArg {
    /// A type argument (`lista<numerus>`).
    Type(TypeId),
    /// A compile-time size or shape argument (`tensor<T, [2, 3]>`).
    Size(IndexId),
    /// A compile-time policy argument (`via sum`, `via V`).
    Policy(GenericPolicyArg),
}

/// Semantic reference to a computational space domain inside [`Type::Point`].
///
/// Retains resolved declaration identities (`DefId`s), generic specializations,
/// binary domain algebra operands, and inline refinement source anchors without
/// expanding point combinations.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpaceRef {
    /// Resolved named space declaration (`Patch` or `pkg.Patch`).
    Named(DefId),
    /// Postfix generic specialization (`Patch<size 8>`).
    Specialize {
        /// Base space reference being specialized.
        base: Box<SpaceRef>,
        /// Applied generic arguments in declaration order.
        args: Vec<AppliedArg>,
    },
    /// Postfix inline constraint refinement (`Patches { with edge <= 4 }`).
    Refine {
        /// Base space reference being refined.
        base: Box<SpaceRef>,
        /// Refinement block byte range `(start, end)` distinguishing distinct inline refinements.
        span: (u32, u32),
    },
    /// Binary set-algebra operation (`A × B`, `A ∩ B`, `A ∪ B`, `A ∖ B`).
    Binary {
        /// Left operand.
        left: Box<SpaceRef>,
        /// Binary space operator.
        op: radix_syntax::SpaceBinOp,
        /// Right operand.
        right: Box<SpaceRef>,
    },
}

impl SpaceRef {
    /// Check whether every `TypeId` and `IndexId` embedded in this space reference is in bounds.
    #[must_use]
    pub fn refs_in_bounds(&self, types_len: usize, indices_len: usize) -> bool {
        match self {
            Self::Named(_) => true,
            Self::Specialize { base, args } => {
                base.refs_in_bounds(types_len, indices_len)
                    && args.iter().all(|arg| match arg {
                        AppliedArg::Type(id) => (id.0 as usize) < types_len,
                        AppliedArg::Size(id) => (id.0 as usize) < indices_len,
                        AppliedArg::Policy(_) => true,
                    })
            }
            Self::Refine { base, .. } => base.refs_in_bounds(types_len, indices_len),
            Self::Binary { left, right, .. } => {
                left.refs_in_bounds(types_len, indices_len)
                    && right.refs_in_bounds(types_len, indices_len)
            }
        }
    }
}

/// Semantic type shapes understood by Radix after parsing.
///
/// Variants encode compiler meaning rather than one-to-one source spelling.
/// For example, collection names lower into structural collection variants,
/// and user-defined declarations are represented by `DefId` handles into the
/// resolver's symbol table.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Type {
    /// A built-in scalar or special primitive; see the `Primitive` inventory.
    Primitive(Primitive),

    /// Compiler-owned type-only selector for `limes<Policy>()`.
    TensorEdgePolicy(BuiltinTensorEdgePolicy),

    /// `lista<T>` collection.
    Array(TypeId),

    /// `lista<T, magnitudo N>` bounded array. Distinct from unbounded [`Type::Array`].
    BoundedArray {
        element: TypeId,
        capacity: IndexId,
    },

    /// `lista<T, magnitudo lo‥hi>` / `lista<T, magnitudo lo…hi>` length range:
    /// the list's length stays inside `[min, max]` after every store. `max` is
    /// `None` for an unbounded top end (`lista<T, magnitudo 1…∞>`). `lista<T>` is the
    /// range `0…∞` and `lista<T, magnitudo N>` is `0…N`, so those two are interned as
    /// [`Type::Array`] and [`Type::BoundedArray`], never as this variant: it
    /// names only a range that is neither (see [`TypeTable::ranged_array`]).
    RangedArray {
        element: TypeId,
        min: u64,
        max: Option<u64>,
    },

    /// `queue<T>` FIFO collection.
    Queue(TypeId),

    /// `queue<T, N>` bounded FIFO collection. Distinct from [`Type::Queue`].
    BoundedQueue {
        element: TypeId,
        capacity: IndexId,
    },

    /// `stack<T>` LIFO collection.
    Stack(TypeId),

    /// `stack<T, N>` bounded LIFO collection. Distinct from [`Type::Stack`].
    BoundedStack {
        element: TypeId,
        capacity: IndexId,
    },

    /// `textus<N>` bounded Unicode buffer. Distinct from [`Primitive::Textus`].
    BoundedString {
        capacity: IndexId,
    },

    /// `ascii<N>` bounded ASCII buffer. Distinct from [`Primitive::Ascii`].
    BoundedAscii {
        capacity: IndexId,
    },

    /// `lista<b8, magnitudo N>` bounded byte buffer. Distinct from [`Primitive::Octeti`].
    BoundedBytes {
        capacity: IndexId,
    },

    /// `tabula<K, V>` collection.
    Map(TypeId, TypeId),

    /// `tabulae<K, V>` ledger: a map that keeps its entries in insertion order.
    Ledger(TypeId, TypeId),

    /// Structural record type used for compiler-synthesized contracts.
    Record(FxHashMap<LexSymbol, TypeId>),

    /// `copia<T>` collection.
    Set(TypeId),

    /// `promissum<T>` async result handle (infallible: alternate channel is numquam).
    Promise(TypeId),

    /// `promissum<T ⇥ E>` failable async result handle (two channels: success T, alternate E).
    PromiseFailable(TypeId, TypeId),

    /// `cursor<T>` synchronous iterator element stream.
    Cursor(TypeId),

    /// Async generator stream. Pulling yields a promised step with item and alternate channels.
    AsyncCursor(TypeId, TypeId),

    /// `tensor<T, Figura>` fixed-length container; element type unrestricted under indexed-types stance.
    Tensor(TypeId, IndexId),

    /// `vector<T, size N>` register-class numeric vector; width is a single dimension.
    Vector(TypeId, IndexId),

    /// `matrix<T, [R, C]>` register-class numeric matrix; shape is exactly two dimensions.
    Matrix(TypeId, IndexId),

    /// `sparsa<T, Figura>` sparse tensor; omitted coordinates equal zero; numeric-only in v1.
    Sparse(TypeId, IndexId),

    /// `atomic<T>` storage cell; V1 permits `i32` and `u32` elements only.
    Atomic(TypeId),

    /// `intervallum<T, S>` numeric interval (bounds share `T`).
    ///
    /// The second field is the compile-time integer step; the one-argument
    /// spelling `intervallum<T>` is step `Literal(1)`.
    Range(TypeId, IndexId),

    /// Sized `numerus<W>` or `fractus<W>` primitive.
    SizedNumeric(Primitive, NumericWidth),

    /// Raw bits `b8`..`b512` / `bits[W]` / `w1`..`w32` / `words[N]`: not a number, no widening to or
    /// from any numeric type or other width. Equal only to the same width.
    Bits(BitsWidth),

    /// 4 KiB page-aligned buffer family (`paginae[N]`, `p1`..`p32`).
    /// Buffer-class (aliasing container / bounded buffer), backed by `N` 4 KiB pages
    /// (`32 * N` `w32` blocks / `1024 * N` `b32` words / `4096 * N` bytes).
    Pages {
        count: IndexId,
    },

    /// Fixed-width unsigned modular word. The first supported width is `u32`.
    ModularWord(NumericWidth),

    /// Fixed-width saturating integer (`saturatus<W>`, en `saturating<W>`):
    /// arithmetic clamps at both ends of `W`. Signed or unsigned.
    SaturatingWord(NumericWidth),

    /// Ranged integer cell (`trapping|wrapping|saturating<W, lo‥hi>`): the
    /// width stays the representation, and the range is a refinement a store
    /// applies inside it. Both ends are finite and inclusive
    /// here (`lo…hi`; the half-open `lo‥hi` is stored as `lo…hi-1`), and the
    /// range is strictly inside the width: a range that is the whole width
    /// interns as the plain form (`u8`, `wrapping<u8>`, `saturating<u8>`), so
    /// each existing spelling is the one explicit ranged form it abbreviates.
    /// Constructible only through [`TypeTable::ranged_int`].
    RangedInt {
        policy: IntPolicy,
        width: NumericWidth,
        #[serde(with = "wide_bound")]
        lo: i128,
        #[serde(with = "wide_bound")]
        hi: i128,
    },

    /// Ranged integer cell whose ends name size witnesses instead of literal
    /// bounds (`trapping<i32, 0 ‥ A>`). The width stays the representation and
    /// the range is a refinement a store applies inside it. Ends are natural
    /// index terms and inclusive: the half-open `lo‥hi` is stored with `hi`
    /// as `Affine { base: hi, offset: -1 }`. A range whose ends both resolve
    /// to literals is the concrete [`Type::RangedInt`] instead. Constructible
    /// only through [`TypeTable::witness_ranged_int`].
    WitnessRangedInt {
        policy: IntPolicy,
        width: NumericWidth,
        lo: IndexId,
        hi: IndexId,
    },

    /// Policy-carrying float cell (`trapping<W>` or `saturating<W>` with `W`
    /// a float width). One variant for both policies: the policy is data. The
    /// width is always a float width. Constructible
    /// only through the type table.
    PolicyFloat(FloatPolicy, NumericWidth),

    /// Ranged float cell; bounds are rounded `f64` bit patterns with negative zero normalized.
    RangedFloat {
        policy: FloatPolicy,
        width: NumericWidth,
        lo: u64,
        hi: u64,
        hi_inclusive: bool,
    },

    /// Sized `instans<N>` primitive (`ms`, `us`, `ns`).
    SizedInstant(InstansPrecision),

    /// Optional value type written as `T ∪ nihil` in Faber type positions.
    Option(TypeId),

    /// An access-discipline wrapper: a `ref`/`mut`/`own`/`copy` fact around
    /// the inner type. Built by [`TypeTable::reference`] and
    /// [`TypeTable::access_marker`]; read back with
    /// [`TypeTable::peel_access_marker`].
    Ref(SemanticMutability, TypeId),

    /// A nominal `genus` declaration, by definition identity. Fields and
    /// methods stay with the declaration; this type carries identity only.
    Struct(DefId),

    /// A nominal `discretio` (enumerated) declaration, by definition
    /// identity. Variant constructors resolve to their parent through
    /// [`TypeTable::variant_parent`].
    Enum(DefId),

    /// An `implendum` contract declaration, by definition identity.
    Interface(DefId),

    /// Resolved `typus` alias: the declaration identity plus the resolved
    /// target. Equality peels aliases, so the alias is `equals`-equal to its
    /// target while keeping a distinct arena entry.
    Alias(DefId, TypeId),

    /// A callable's contract: parameters, return, optional alternate channel,
    /// and async/generator posture.
    Func(FuncSig),

    /// A declared generic parameter that has not been substituted, named by
    /// its declaration symbol.
    Param(LexSymbol),

    /// A generic applied to checked arguments: the base type plus one
    /// [`AppliedArg`] row per declared parameter, in declaration order.
    Applied(TypeId, Vec<AppliedArg>),

    /// A monomorphic inference hole (a `_` in type position), identified by
    /// its inference variable rather than any guessed shape.
    Infer(InferVar),

    /// Union-shaped inference hole written as a standalone `∪` in type
    /// position. Distinct from `Infer` (monomorphic hole) and `Union`
    /// (explicit member list): solving accumulates member types into the
    /// variable instead of binding one inhabitant.
    InferUnion(InferVar),

    /// Family-preserving marker hole: `modulus<_>`, `saturatus<_>`,
    /// `instans<_>`. The family is identity; only the marker is inferred.
    /// Distinct from [`Type::Infer`] so an unsolved hole cannot reach a
    /// width-position match.
    MarkerHole {
        family: MarkerFamily,
        var: InferVar,
    },

    // An explicit union of member types (`T ∪ U`). Members are unordered for
    // equality; interning sorts them by id ordinal so one member set shares
    // one arena entry. Plain comment rather than `///`: with a doc comment on
    // every variant, rustfmt switches this enum's layout and collapses the
    // multi-line struct variants above into one line each — a code reflow
    // this file avoids on purpose.
    Union(Vec<TypeId>),

    /// Nominal intersection: `Readable ∩ Seekable`. Members are canonicalized
    /// identically to [`Type::Union`] (sorted by `TypeId` ordinal,
    /// deduplicated, single-member degenerate collapsed at lowering). Operands
    /// are nominal-only (interfaces/structs); primitive meets are rejected at
    /// lowering, not modeled here.
    Intersection(Vec<TypeId>),

    /// Ordered positional aggregate (`iuncta`); element order is significant,
    /// unlike record fields.
    Tuple(Vec<TypeId>),

    /// Recovery sentinel substituted after an earlier type error so one
    /// mistake does not cascade; equal only to itself and assignable nowhere.
    Error,

    /// Parameterized binary float `float[S, E, M]` whose sign, exponent, or mantissa
    /// extent is a symbolic `size` term (generic `<size E, size M>`). Concrete literal
    /// extents canonicalize to [`Type::SizedNumeric`] via [`TypeTable::symbolic_float`].
    SymbolicFloat {
        sign: IndexId,
        exp: IndexId,
        mant: IndexId,
    },

    /// First-class complex value type `complex<T>` (`la`: `complexus<T>`), where `T`
    /// is a bare signed IEEE binary float (`f16`, `bf16`, `f32`, `f64`, or `float[E, M]`
    /// with `S = 1, M >= 1`), or a generic/symbolic float parameter before specialization.
    Complex(TypeId),

    /// Parameterized signed integer `signed[W]` (`la`: `signatus[W]`) whose width
    /// extent is a symbolic `size` term (generic `<size W>`). Concrete literal
    /// extents canonicalize to [`Type::SizedNumeric`] via [`TypeTable::symbolic_signed`].
    /// Appended to preserve postcard discriminants of preceding `Type` variants.
    SymbolicSigned {
        width: IndexId,
    },

    /// Parameterized unsigned integer `unsigned[W]` (`la`: `insignatus[W]`) whose width
    /// extent is a symbolic `size` term (generic `<size W>`). Concrete literal
    /// extents canonicalize to [`Type::SizedNumeric`] via [`TypeTable::symbolic_unsigned`].
    /// Appended to preserve postcard discriminants of preceding `Type` variants.
    SymbolicUnsigned {
        width: IndexId,
    },

    /// Parameterized raw bits `bits[W]` whose width extent is a symbolic `size` term
    /// (generic `<size W>` or arithmetic like `bits[S + E + M]`). Concrete literal
    /// extents in `1..=64` canonicalize to [`Type::Bits`] via [`TypeTable::symbolic_bits`].
    /// Appended to preserve postcard discriminants of preceding `Type` variants.
    SymbolicBits {
        width: IndexId,
    },

    /// Parameterized fixed-point decimal `decimal[W, S]` (`la`: `decimalis[W, S]`) whose width
    /// or scale extent is a symbolic `size` term (generic `<size W, size S>`). Concrete literal
    /// extents canonicalize to [`Type::SizedNumeric`] via [`TypeTable::symbolic_decimal`].
    /// Appended to preserve postcard discriminants of preceding `Type` variants.
    SymbolicDecimal {
        width: IndexId,
        scale: IndexId,
    },
    /// `heap<T>`, `heap<T, size N>`, `heap<T, via asc|desc>` priority queue.
    /// The ascending unbounded form is the family default, so a bare `heap<T>`
    /// and `heap<T, via asc>` share one identity. A descending or bounded form
    /// is a distinct type.
    Heap {
        element: TypeId,
        capacity: Option<IndexId>,
        direction: HeapDirection,
    },
    /// Host rational identity. Appended to preserve postcard discriminants of preceding variants.
    Rational,
    /// Computational space declaration (`spatium`), by definition identity.
    Space(DefId),
    /// Typed point in a computational space (`punctum<S>` / `point<S>`).
    Point(SpaceRef),
}

impl Hash for Type {
    fn hash<H: Hasher>(&self, state: &mut H) {
        std::mem::discriminant(self).hash(state);
        match self {
            Self::Primitive(p) => p.hash(state),
            Self::TensorEdgePolicy(policy) => policy.hash(state),
            Self::Array(t)
            | Self::Set(t)
            | Self::Promise(t)
            | Self::Cursor(t)
            | Self::Atomic(t)
            | Self::Option(t) => t.hash(state),
            Self::Range(t, step) => {
                t.hash(state);
                step.hash(state);
            }
            Self::PromiseFailable(t, e) | Self::AsyncCursor(t, e) => {
                t.hash(state);
                e.hash(state);
            }
            Self::Map(k, v) | Self::Ledger(k, v) => {
                k.hash(state);
                v.hash(state);
            }
            Self::Record(fields) => {
                // FxHashMap has no Hash; hash fields in sorted key order.
                let mut items: Vec<(LexSymbol, TypeId)> =
                    fields.iter().map(|(&k, &v)| (k, v)).collect();
                items.sort_unstable_by_key(|(k, _)| k.0);
                items.len().hash(state);
                for (k, v) in items {
                    k.hash(state);
                    v.hash(state);
                }
            }
            Self::Tensor(e, s) | Self::Vector(e, s) | Self::Matrix(e, s) | Self::Sparse(e, s) => {
                e.hash(state);
                s.hash(state);
            }
            Self::BoundedArray { element, capacity }
            | Self::BoundedQueue { element, capacity }
            | Self::BoundedStack { element, capacity } => {
                element.hash(state);
                capacity.hash(state);
            }
            Self::Heap {
                element,
                capacity,
                direction,
            } => {
                element.hash(state);
                capacity.hash(state);
                direction.hash(state);
            }
            Self::RangedArray { element, min, max } => {
                element.hash(state);
                min.hash(state);
                max.hash(state);
            }
            Self::Queue(element) | Self::Stack(element) => element.hash(state),
            Self::BoundedString { capacity }
            | Self::BoundedAscii { capacity }
            | Self::BoundedBytes { capacity } => capacity.hash(state),
            Self::SizedNumeric(p, w) => {
                p.hash(state);
                w.hash(state);
            }
            Self::Bits(w) => w.hash(state),
            Self::Pages { count } => count.hash(state),
            Self::ModularWord(w) | Self::SaturatingWord(w) => w.hash(state),
            Self::RangedInt {
                policy,
                width,
                lo,
                hi,
            } => {
                policy.hash(state);
                width.hash(state);
                lo.hash(state);
                hi.hash(state);
            }
            Self::WitnessRangedInt {
                policy,
                width,
                lo,
                hi,
            } => {
                policy.hash(state);
                width.hash(state);
                lo.hash(state);
                hi.hash(state);
            }
            Self::PolicyFloat(policy, w) => {
                policy.hash(state);
                w.hash(state);
            }
            Self::RangedFloat {
                policy,
                width,
                lo,
                hi,
                hi_inclusive,
            } => {
                policy.hash(state);
                width.hash(state);
                lo.hash(state);
                hi.hash(state);
                hi_inclusive.hash(state);
            }
            Self::SizedInstant(p) => p.hash(state),
            Self::Ref(m, t) => {
                m.hash(state);
                t.hash(state);
            }
            Self::Struct(d) | Self::Enum(d) | Self::Interface(d) => d.hash(state),
            Self::Alias(d, t) => {
                d.hash(state);
                t.hash(state);
            }
            Self::Func(sig) => sig.hash(state),
            Self::Param(name) => name.hash(state),
            Self::Applied(base, args) => {
                base.hash(state);
                args.hash(state);
            }
            Self::Infer(v) | Self::InferUnion(v) => v.hash(state),
            Self::MarkerHole { family, var } => {
                family.hash(state);
                var.hash(state);
            }
            Self::Union(members) | Self::Tuple(members) | Self::Intersection(members) => {
                members.hash(state);
            }
            Self::SymbolicFloat { sign, exp, mant } => {
                sign.hash(state);
                exp.hash(state);
                mant.hash(state);
            }
            Self::SymbolicSigned { width }
            | Self::SymbolicUnsigned { width }
            | Self::SymbolicBits { width } => width.hash(state),
            Self::SymbolicDecimal { width, scale } => {
                width.hash(state);
                scale.hash(state);
            }
            Self::Complex(component) => component.hash(state),
            Self::Space(def_id) => def_id.hash(state),
            Self::Point(space) => space.hash(state),
            Self::Error | Self::Rational => {}
        }
    }
}

/// Builtin attention mask modes, shared by both source locales.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BuiltinAttentionPolicy {
    /// Bidirectional attention (reserved until a kernel is available).
    Full,
    /// Attention restricted to the current and preceding positions.
    Causal,
}

impl BuiltinAttentionPolicy {
    /// Resolve a locale-independent policy word.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "full" => Some(Self::Full),
            "causal" => Some(Self::Causal),
            _ => None,
        }
    }
}

/// Builtin tensor-edge policy identities. These markers are accepted as the
/// `limes` type argument and are never runtime values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BuiltinTensorEdgePolicy {
    /// Clamp out-of-range coordinates onto the nearest in-range edge.
    Clamp,
    /// Mirror coordinates across the edge without duplicating endpoints
    /// (period `2 * (extent - 1)`).
    Reflect,
    /// Fold coordinates back into the shape, modulo the extent.
    Wrap,
}

impl BuiltinTensorEdgePolicy {
    /// Every builtin policy, in declaration order; pack-completeness and
    /// locale walks visit this closed set.
    pub const ALL: [Self; 3] = [Self::Clamp, Self::Reflect, Self::Wrap];

    /// Canonical Latin source type spelling.
    #[must_use]
    pub const fn latin(self) -> &'static str {
        match self {
            Self::Clamp => "clampa",
            Self::Reflect => "reflexa",
            Self::Wrap => "involuta",
        }
    }

    /// Compiler identity for a canonical Latin source type spelling.
    #[must_use]
    pub fn from_latin(text: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|policy| policy.latin() == text)
    }
}

/// Wire form of a ranged-integer end. The ends are `i128` in memory (a `u64`
/// width reaches `2^64 - 1`, past `i64`), but the msgpack envelope has no
/// 128-bit integer, so an end travels as its two 64-bit halves: the signed
/// high word, then the unsigned low word.
mod wide_bound {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    pub(super) fn serialize<S: Serializer>(value: &i128, serializer: S) -> Result<S::Ok, S::Error> {
        let high = i64::try_from(*value >> 64).unwrap_or_default();
        let low = u64::try_from(*value & i128::from(u64::MAX)).unwrap_or_default();
        (high, low).serialize(serializer)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<i128, D::Error> {
        let (high, low) = <(i64, u64)>::deserialize(deserializer)?;
        Ok((i128::from(high) << 64) | i128::from(low))
    }
}

/// Overflow policy of a [`Type::RangedInt`] cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IntPolicy {
    /// `trapping<W, lo‥hi>`: a store outside the range traps.
    Trapping,
    /// `wrapping<W, lo‥hi>`: a store reduces modulo `hi - lo + 1`, offset by `lo`.
    Wrapping,
    /// `saturating<W, lo‥hi>`: a store clamps into the range.
    Saturating,
}

impl IntPolicy {
    /// Reduce `value` into the inclusive range `lo ‥ hi` of a wrapping cell
    /// (`lo <= hi`): the span and the offset from `lo` are exact as `u128`, and
    /// the difference is taken as a sign and a magnitude, so a value at either
    /// end of the `i128` carrier, or a span of 2^128 (the whole carrier), never
    /// overflows. The same reduction is `faber_ranged_wrapping` in the C runtime.
    #[must_use]
    pub fn wrap_range(value: i128, lo: i128, hi: i128) -> i128 {
        let span = (hi as u128).wrapping_sub(lo as u128);
        if span == u128::MAX {
            return value;
        }
        let span = span + 1;
        let offset = if value >= lo {
            (value as u128).wrapping_sub(lo as u128) % span
        } else {
            let below = span - (lo as u128).wrapping_sub(value as u128) % span;
            if below == span { 0 } else { below }
        };
        (lo as u128).wrapping_add(offset) as i128
    }

    /// Policy word used in diagnostics and pretty-print.
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            Self::Trapping => "trapping",
            Self::Wrapping => "wrapping",
            Self::Saturating => "saturating",
        }
    }

    /// Canonical Latin identity of the policy word (`exactus`, `modulus`, `saturatus`).
    #[must_use]
    pub const fn latin(self) -> &'static str {
        match self {
            Self::Trapping => "exactus",
            Self::Wrapping => "modulus",
            Self::Saturating => "saturatus",
        }
    }

    /// Resolve a canonical Latin integer-policy spelling to its [`IntPolicy`].
    #[must_use]
    pub fn from_latin(name: &str) -> Option<Self> {
        match name {
            "exactus" => Some(Self::Trapping),
            "modulus" => Some(Self::Wrapping),
            "saturatus" => Some(Self::Saturating),
            _ => None,
        }
    }
}

/// Overflow policy of a [`Type::PolicyFloat`] cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FloatPolicy {
    /// `trapping<W>`: a non-finite value stored into the cell traps.
    Trapping,
    /// `saturating<W>`: evaluates as the bare float; the cell is a type identity.
    Saturating,
}

impl FloatPolicy {
    /// Policy word used in diagnostics and pretty-print (`trapping`/`saturating`).
    #[must_use]
    pub fn word(self) -> &'static str {
        match self {
            Self::Trapping => "trapping",
            Self::Saturating => "saturating",
        }
    }
}

/// Display a ranged float's canonical endpoint spelling from rounded endpoint bits.
#[must_use]
pub fn ranged_float_range_display(lo: u64, hi: u64, hi_inclusive: bool) -> String {
    let bound = |bits| {
        let value = f64::from_bits(bits);
        if value == 0.0 {
            "0.0".to_owned()
        } else if value == f64::INFINITY {
            "∞".to_owned()
        } else if value == f64::NEG_INFINITY {
            "-∞".to_owned()
        } else {
            let text = value.to_string();
            if text.contains('.') || text.contains('e') || text.contains('E') {
                text
            } else {
                format!("{text}.0")
            }
        }
    };
    let glyph = if hi_inclusive { "…" } else { "‥" };
    format!("{} {glyph} {}", bound(lo), bound(hi))
}

/// Display a ranged float's canonical Faber type spelling from rounded endpoint bits.
#[must_use]
pub fn ranged_float_display(
    policy: FloatPolicy,
    width: NumericWidth,
    lo: u64,
    hi: u64,
    hi_inclusive: bool,
) -> String {
    let range = ranged_float_range_display(lo, hi, hi_inclusive);
    format!("{}<{}, {}>", policy.word(), width.faber_marker(), range)
}

/// Built-in primitive and special semantic types.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Primitive {
    /// ASCII-only machine text.
    Ascii,

    /// Unicode text.
    String,

    /// Integer; the bare spelling defaults to the machine width (`i64`).
    Int,

    /// Floating-point; the bare spelling defaults to the machine width (`f64`).
    Float,

    /// Boolean.
    Bool,

    /// Null value; nullable slots are modeled with option/union types.
    None,

    /// The void type: an effect-only result carrying no value.
    Void,

    /// Never-returning control-flow type.
    Never,

    /// Unknown escape type for interop or intentionally unchecked values.
    Unknown,

    /// Raw byte buffer: the internal carrier of `lista<b8>`. It has no
    /// source-level type spelling (the `octeti`/`bytes` word is retired), so it
    /// has no `PrimitiveTypeSpec` row and no locale row.
    Bytes,

    /// Compiled regular expression.
    Regex,

    /// One successful regex match: internal only, with no source-level
    /// type spelling. It arises from a `regex` operation and is never named in
    /// a type position, so it has no `PrimitiveTypeSpec` row and no locale row.
    Match,

    /// Object-rooted JSON document, backed by `faber::Json`.
    Json,

    /// Canonical dynamic data value for data formats, backed by `faber::Valor`.
    Value,

    /// Absolute point-in-time (bare spelling = Unix seconds).
    Instant,

    /// Bare host-only signed integer (`signed`, `la`: `signatus`), defaulting to `i64`.
    /// Appended to preserve postcard discriminants of preceding `Primitive` variants.
    Signed,

    /// Bare host-only unsigned integer (`unsigned`, `la`: `insignatus`), defaulting to `u64`.
    /// Appended to preserve postcard discriminants of preceding `Primitive` variants.
    Unsigned,

    /// Bare host-only fixed-point decimal (`decimal`, `la`: `decimalis`), defaulting to `d64`.
    /// Appended to preserve postcard discriminants of preceding `Primitive` variants.
    Decimal,
}

impl Primitive {
    /// Resolve a source-level primitive spelling to its semantic primitive.
    ///
    /// `objectum` and `quidlibet` remain accepted aliases for the unknown
    /// escape type; they do not introduce separate semantic types.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        lookup_primitive_type_spec(name).map(|spec| spec.primitive)
    }

    /// Canonical Latin type spelling for this primitive, or its internal family
    /// display label for non-source carriers (`Octeti` → `"lista<b8>"`, `Match` → `"match"`).
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Ascii => "ascii",
            Self::String => "textus",
            Self::Int => "numerus", // Internal legacy conversion-fault label only.
            Self::Float => "fractus",
            Self::Bool => "bivalens",
            Self::None => "nihil",
            Self::Void => "vacuum",
            Self::Never => "numquam",
            Self::Unknown => "ignotum",
            Self::Bytes => "lista<b8>",
            Self::Regex => "regex",
            Self::Match => "match",
            Self::Json => "json",
            Self::Value => "valor",
            Self::Instant => "instans",
            Self::Signed => "signatus",
            Self::Unsigned => "insignatus",
            Self::Decimal => "decimalis",
        }
    }
}

/// Reader-surface row for one primitive type spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrimitiveTypeSpec {
    /// Source spelling accepted in type positions.
    pub text: &'static str,

    /// Semantic primitive identity represented by this spelling.
    pub primitive: Primitive,

    /// Whether this spelling is the canonical Latin surface row.
    pub canonical: bool,
}

/// Latin primitive type surface used before TOML reader packs are loaded.
pub static PRIMITIVE_TYPE_SPECS: &[PrimitiveTypeSpec] = &[
    PrimitiveTypeSpec {
        text: "ascii",
        primitive: Primitive::Ascii,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "textus",
        primitive: Primitive::String,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "numerus", // Internal legacy registry row; formatters use signatus.
        primitive: Primitive::Int,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "fractus",
        primitive: Primitive::Float,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "bivalens",
        primitive: Primitive::Bool,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "nihil",
        primitive: Primitive::None,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "vacuum",
        primitive: Primitive::Void,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "numquam",
        primitive: Primitive::Never,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "ignotum",
        primitive: Primitive::Unknown,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "regex",
        primitive: Primitive::Regex,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "json",
        primitive: Primitive::Json,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "valor",
        primitive: Primitive::Value,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "instans",
        primitive: Primitive::Instant,
        canonical: true,
    },
    PrimitiveTypeSpec {
        text: "objectum",
        primitive: Primitive::Unknown,
        canonical: false,
    },
    PrimitiveTypeSpec {
        text: "quidlibet",
        primitive: Primitive::Unknown,
        canonical: false,
    },
];

/// Return primitive type rows in deterministic declaration order.
#[must_use]
pub fn primitive_type_specs() -> &'static [PrimitiveTypeSpec] {
    PRIMITIVE_TYPE_SPECS
}

/// Look up a primitive type spelling in the active static Latin surface.
#[must_use]
pub fn lookup_primitive_type_spec(text: &str) -> Option<&'static PrimitiveTypeSpec> {
    PRIMITIVE_TYPE_SPECS.iter().find(|spec| spec.text == text)
}

/// Pop order of a `heap<T, via asc | desc>` priority queue.
///
/// Ascending (`asc`, the default) pops the smallest element first; descending
/// (`desc`) pops the largest. The word is type identity: `heap<T>` and
/// `heap<T, via asc>` are one type, `heap<T, via desc>` is another.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HeapDirection {
    /// Smallest element pops first (the unwritten default).
    Ascending,
    /// Largest element pops first.
    Descending,
}

impl HeapDirection {
    /// Canonical surface word for this direction.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Ascending => "asc",
            Self::Descending => "desc",
        }
    }

    /// Resolve the parser’s canonical direction key.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match radix_lexer::KeywordId::from_canonical_key(name) {
            Some(radix_lexer::KeywordId::Ascendens) => Some(Self::Ascending),
            Some(radix_lexer::KeywordId::Descendens) => Some(Self::Descending),
            _ => None,
        }
    }
}

/// Source-level collection families with fixed generic arity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CollectionKind {
    /// `lista`: growable list.
    List,
    /// `tabula`: hash map.
    Map,
    /// The ledger: an insertion-ordered map. The spelling `tabulae` sits one
    /// letter from `tabula` on purpose ("two shades of the same thing"; Roman
    /// account books were called tabulae). It is not a typo; do not "fix" it.
    Ledger,
    /// `copia`: set.
    Set,
    /// `promissum`: async result handle.
    Promise,
    /// `cursor`: synchronous element stream.
    Cursor,
    /// `queue`: FIFO.
    Queue,
    /// `stack`: LIFO.
    Stack,
    /// `heap`: priority queue, optionally bounded and directional.
    Heap,
}

impl CollectionKind {
    /// Resolve a collection spelling to its family through the static Latin
    /// surface.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        lookup_collection_type_spec(name).map(|spec| spec.kind)
    }

    /// Canonical Latin type spelling for this collection family.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::List => "lista",
            Self::Map => "tabula",
            Self::Ledger => "tabulae",
            Self::Set => "copia",
            Self::Promise => "fiet",
            Self::Cursor => "fiunt",
            Self::Queue => "queue",
            Self::Stack => "stack",
            Self::Heap => "heap",
        }
    }

    /// Fixed generic arity: one element type, or key and value for the two
    /// map families.
    #[must_use]
    pub fn arity(self) -> usize {
        match self {
            Self::List | Self::Set | Self::Promise | Self::Cursor | Self::Queue | Self::Stack => 1,
            Self::Heap => 1,
            Self::Map | Self::Ledger => 2,
        }
    }

    /// Whether `n` is a legal applied-argument count for this family.
    ///
    /// `lista`, `queue`, and `stack` accept one type argument or a type plus a
    /// magnitudo capacity. Other families stay exact.
    #[must_use]
    pub fn accepts_arity(self, n: usize) -> bool {
        match self {
            Self::List | Self::Queue | Self::Stack => n == 1 || n == 2,
            Self::Heap => (1..=3).contains(&n),
            other => n == other.arity(),
        }
    }

    /// Structured semantic diagnostic issue ID for incorrect generic arity.
    #[must_use]
    pub const fn arity_issue(self) -> &'static str {
        match self {
            Self::List => "lista_arity",
            Self::Map => "tabula_arity",
            Self::Ledger => "tabulae_arity",
            Self::Set => "copia_arity",
            Self::Promise => "promissum_arity",
            Self::Cursor => "cursor_arity",
            Self::Queue => "queue_arity",
            Self::Stack => "stack_arity",
            Self::Heap => "heap_arity",
        }
    }

    /// Lower an applied collection family to its interned semantic type.
    ///
    /// `params` must supply exactly the family's arity many element types (a
    /// debug assertion checks it); capacity, range and shape arguments are
    /// lowered by their own paths, not here.
    pub fn lower(self, types: &mut TypeTable, params: &[TypeId]) -> TypeId {
        debug_assert_eq!(params.len(), self.arity());
        match self {
            Self::List => types.array(params[0]),
            Self::Map => types.map(params[0], params[1]),
            Self::Ledger => types.ledger(params[0], params[1]),
            Self::Set => types.set(params[0]),
            Self::Promise => types.promissum(params[0]),
            Self::Cursor => types.cursor(params[0]),
            Self::Queue => types.queue(params[0]),
            Self::Stack => types.stack(params[0]),
            // The heap's capacity and direction are lowered by their own path;
            // this unary constructor is the default ascending unbounded form.
            Self::Heap => types.heap(params[0], None, HeapDirection::Ascending),
        }
    }
}

/// Reader-surface row for one collection type spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CollectionTypeSpec {
    /// Source spelling accepted in type positions.
    pub text: &'static str,

    /// Semantic collection family represented by this spelling.
    pub kind: CollectionKind,

    /// Whether this spelling is the canonical Latin surface row.
    pub canonical: bool,
}

/// Latin collection type surface used before TOML reader packs are loaded.
pub static COLLECTION_TYPE_SPECS: &[CollectionTypeSpec] = &[
    CollectionTypeSpec {
        text: "lista",
        kind: CollectionKind::List,
        canonical: true,
    },
    CollectionTypeSpec {
        text: "tabula",
        kind: CollectionKind::Map,
        canonical: true,
    },
    // `tabulae` (ledger) is one letter from `tabula` (map) by design: "two
    // shades of the same thing" (see `CollectionKind::Ledger`).
    CollectionTypeSpec {
        text: "tabulae",
        kind: CollectionKind::Ledger,
        canonical: true,
    },
    CollectionTypeSpec {
        text: "copia",
        kind: CollectionKind::Set,
        canonical: true,
    },
    CollectionTypeSpec {
        text: CollectionKind::Promise.canonical_name(),
        kind: CollectionKind::Promise,
        canonical: true,
    },
    CollectionTypeSpec {
        text: "fiunt",
        kind: CollectionKind::Cursor,
        canonical: true,
    },
    CollectionTypeSpec {
        text: "queue",
        kind: CollectionKind::Queue,
        canonical: true,
    },
    CollectionTypeSpec {
        text: "stack",
        kind: CollectionKind::Stack,
        canonical: true,
    },
    CollectionTypeSpec {
        text: "heap",
        kind: CollectionKind::Heap,
        canonical: true,
    },
];

/// Return collection type rows in deterministic declaration order.
#[must_use]
pub fn collection_type_specs() -> &'static [CollectionTypeSpec] {
    COLLECTION_TYPE_SPECS
}

/// Look up a collection type spelling in the active static Latin surface.
#[must_use]
pub fn lookup_collection_type_spec(text: &str) -> Option<&'static CollectionTypeSpec> {
    COLLECTION_TYPE_SPECS.iter().find(|spec| spec.text == text)
}

/// Source-level tensor-family type identities with dedicated shape/width
/// lowering.
///
/// Parallel to [`CollectionKind`] but deliberately separate: collections lower
/// through `CollectionKind::lower(types, &[TypeId])`, while the tensor family
/// carries dedicated shape/width lowering (`Type::Tensor(elem, shape)`,
/// `Type::Vector(elem, width)`, …) that a flat type-argument list cannot
/// express. Pack completeness and `type_surface` need a closed kind set, so
/// the family gets its own explicit kind rather than free-form keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorFamilyKind {
    /// `tensor`: dense shaped container.
    Tensor,
    /// `vector`: register-class lane vector with one width dimension.
    Vector,
    /// `matrix`: register-class matrix with exactly two shape dimensions.
    Matrix,
    /// `sparsa`: sparse shaped container.
    Sparse,
    /// `atomic`: storage-sensitive cell.
    Atomic,
    /// `intervallum`: numeric interval with a compile-time step.
    Range,
}

/// Reader-surface row for one tensor-family type spelling.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TensorFamilyTypeSpec {
    /// Source spelling accepted in type positions.
    pub text: &'static str,

    /// Semantic tensor-family identity represented by this spelling.
    pub kind: TensorFamilyKind,

    /// Whether this spelling is the canonical Latin surface row.
    pub canonical: bool,
}

/// Latin tensor-family type surface used before TOML reader packs are loaded.
pub static TENSOR_FAMILY_TYPE_SPECS: &[TensorFamilyTypeSpec] = &[
    TensorFamilyTypeSpec {
        text: "tensor",
        kind: TensorFamilyKind::Tensor,
        canonical: true,
    },
    TensorFamilyTypeSpec {
        text: "vector",
        kind: TensorFamilyKind::Vector,
        canonical: true,
    },
    TensorFamilyTypeSpec {
        text: "matrix",
        kind: TensorFamilyKind::Matrix,
        canonical: true,
    },
    TensorFamilyTypeSpec {
        text: "sparsa",
        kind: TensorFamilyKind::Sparse,
        canonical: true,
    },
    TensorFamilyTypeSpec {
        text: "atomic",
        kind: TensorFamilyKind::Atomic,
        canonical: true,
    },
    TensorFamilyTypeSpec {
        text: "intervallum",
        kind: TensorFamilyKind::Range,
        canonical: true,
    },
];

/// Return tensor-family type rows in deterministic declaration order.
#[must_use]
pub fn tensor_family_type_specs() -> &'static [TensorFamilyTypeSpec] {
    TENSOR_FAMILY_TYPE_SPECS
}

/// Look up a tensor-family type spelling in the active static Latin surface.
#[must_use]
pub fn lookup_tensor_family_type_spec(text: &str) -> Option<&'static TensorFamilyTypeSpec> {
    TENSOR_FAMILY_TYPE_SPECS
        .iter()
        .find(|spec| spec.text == text)
}

impl TensorFamilyKind {
    /// Resolve a tensor-family spelling through the static Latin surface.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        lookup_tensor_family_type_spec(name).map(|spec| spec.kind)
    }

    /// Canonical Latin type spelling for this tensor-family head.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Tensor => "tensor",
            Self::Vector => "vector",
            Self::Matrix => "matrix",
            Self::Sparse => "sparsa",
            Self::Atomic => "atomic",
            Self::Range => "intervallum",
        }
    }
}

/// Typed identity for every canonical compiler-owned type head.
///
/// Maps canonical Latin type-head spellings into a single pure-English enum so
/// parser, resolution, lowering, CLI, contract, and legality passes match on
/// typed variants rather than raw Latin string literals.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BuiltinTypeHead {
    /// Exact rational scalar.
    Rational,
    /// Core primitive (`ascii`, `textus`, `numerus`, `fractus`, `bivalens`, `nihil`, …).
    Primitive(Primitive),
    /// Built-in collection (`lista`, `tabula`, `tabulae`, `copia`, `promissum`, `cursor`, `queue`, `stack`).
    Collection(CollectionKind),
    /// Shaped tensor/vector/matrix/sparse/atomic/interval head.
    TensorFamily(TensorFamilyKind),
    /// Integer overflow policy wrapper (`exactus`, `modulus`, `saturatus`).
    IntPolicy(IntPolicy),
    /// Storage-word array (`verba`).
    Words,
    /// Storage-page array (`paginae`).
    Pages,
    /// Binary complex scalar (`complexus`).
    Complex,
    /// Monomorphic tuple (`iuncta`).
    Tuple,
    /// Labeled structural record (`ratio`).
    Record,
    /// Dynamic SQL row carrier (`series`).
    Series,
    /// Built-in error type (`erratum`).
    Error,
    /// Built-in trapped fault carrier (`trapped`).
    Trapped,
    /// Built-in string-template carrier (`forma`).
    Template,
    /// Parameterized signed integer head (`signatus`).
    Signed,
    /// Parameterized unsigned integer head (`insignatus`).
    Unsigned,
    /// Parameterized raw-bits head (`bits`).
    Bits,
    /// Parameterized fixed-point decimal head (`decimalis`).
    Decimal,
    /// Frame envelope carrier (`scrinium`).
    Frame,
    /// Frame lifecycle enum (`status`).
    Status,
    /// Frame conversation channel (`sermo`).
    Channel,
    /// Outbound directional half-stream view (`meus`).
    SendView,
    /// Inbound directional half-stream view (`tuus`).
    ReceiveView,
}

impl BuiltinTypeHead {
    /// Resolve a canonical Latin type-head spelling to its typed identity.
    #[must_use]
    pub fn from_canonical_name(name: &str) -> Option<Self> {
        if let Some(prim) = Primitive::from_name(name) {
            return Some(Self::Primitive(prim));
        }
        if let Some(collection) = CollectionKind::from_name(name) {
            return Some(Self::Collection(collection));
        }
        if let Some(family) = TensorFamilyKind::from_name(name) {
            return Some(Self::TensorFamily(family));
        }
        if let Some(policy) = IntPolicy::from_latin(name) {
            return Some(Self::IntPolicy(policy));
        }
        match name {
            radix_lexer::RATIONAL_TYPE_KEY => Some(Self::Rational),
            "verba" => Some(Self::Words),
            "paginae" => Some(Self::Pages),
            "complexus" => Some(Self::Complex),
            "iuncta" => Some(Self::Tuple),
            "ratio" => Some(Self::Record),
            "series" => Some(Self::Series),
            "erratum" => Some(Self::Error),
            "trapped" => Some(Self::Trapped),
            "forma" => Some(Self::Template),
            "signatus" => Some(Self::Signed),
            "insignatus" => Some(Self::Unsigned),
            "bits" => Some(Self::Bits),
            "decimalis" => Some(Self::Decimal),
            "scrinium" => Some(Self::Frame),
            "status" => Some(Self::Status),
            "sermo" => Some(Self::Channel),
            "meus" => Some(Self::SendView),
            "tuus" => Some(Self::ReceiveView),
            _ => None,
        }
    }

    /// Canonical Latin type-head spelling for this identity.
    #[must_use]
    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::Primitive(prim) => prim.canonical_name(),
            Self::Collection(collection) => collection.canonical_name(),
            Self::TensorFamily(family) => family.canonical_name(),
            Self::IntPolicy(policy) => policy.latin(),
            Self::Rational => radix_lexer::RATIONAL_TYPE_KEY,
            Self::Words => "verba",
            Self::Pages => "paginae",
            Self::Complex => "complexus",
            Self::Tuple => "iuncta",
            Self::Record => "ratio",
            Self::Series => "series",
            Self::Error => "erratum",
            Self::Trapped => "trapped",
            Self::Template => "forma",
            Self::Signed => "signatus",
            Self::Unsigned => "insignatus",
            Self::Bits => "bits",
            Self::Decimal => "decimalis",
            Self::Frame => "scrinium",
            Self::Status => "status",
            Self::Channel => "sermo",
            Self::SendView => "meus",
            Self::ReceiveView => "tuus",
        }
    }

    /// Whether this head carries a type-surface capacity argument (`lista`, `queue`,
    /// `stack`, `textus`, `ascii`).
    #[must_use]
    pub const fn is_bounded_capacity_head(self) -> bool {
        matches!(
            self,
            Self::Collection(CollectionKind::List | CollectionKind::Queue | CollectionKind::Stack)
                | Self::Primitive(Primitive::String | Primitive::Ascii)
        )
    }

    /// Whether this head is admitted as a compiler-owned type head in resolution's
    /// name-availability allowlist without requiring a lexical declaration. Signed and
    /// unsigned integer heads are included; directional views are not.
    #[must_use]
    pub const fn is_resolvable_builtin_head(self) -> bool {
        !matches!(
            self,
            Self::SendView
                | Self::ReceiveView
                | Self::TensorFamily(TensorFamilyKind::Vector | TensorFamilyKind::Atomic)
        )
    }

    /// Whether this head names a compiler-owned frame/conversation carrier or directional view.
    #[must_use]
    pub const fn is_frame_carrier_or_view(self) -> bool {
        matches!(
            self,
            Self::Frame | Self::Channel | Self::SendView | Self::ReceiveView
        )
    }

    /// Project this semantic built-in type head onto the AST-level
    /// [`radix_syntax::SyntaxBuiltinTypeHead`] carried across the parser wall.
    #[must_use]
    pub const fn to_syntax(self) -> radix_syntax::SyntaxBuiltinTypeHead {
        use radix_syntax::SyntaxBuiltinTypeHead as Syntax;
        match self {
            Self::Rational => Syntax::Rational,
            Self::Primitive(Primitive::Ascii) => Syntax::Ascii,
            Self::Primitive(Primitive::String) => Syntax::Text,
            Self::Primitive(Primitive::Int) => Syntax::Integer,
            Self::Primitive(Primitive::Float) => Syntax::Float,
            Self::Primitive(Primitive::Bool) => Syntax::Boolean,
            Self::Primitive(Primitive::None) => Syntax::Null,
            Self::Primitive(Primitive::Void) => Syntax::Void,
            Self::Primitive(Primitive::Never) => Syntax::Never,
            Self::Primitive(Primitive::Unknown) => Syntax::Unknown,
            Self::Primitive(Primitive::Bytes) => Syntax::Bytes,
            Self::Primitive(Primitive::Regex) => Syntax::Regex,
            Self::Primitive(Primitive::Match) => Syntax::RegexMatch,
            Self::Primitive(Primitive::Json) => Syntax::Json,
            Self::Primitive(Primitive::Value) => Syntax::DynamicValue,
            Self::Primitive(Primitive::Instant) => Syntax::Instant,
            Self::Primitive(Primitive::Signed) => Syntax::Signed,
            Self::Primitive(Primitive::Unsigned) => Syntax::Unsigned,
            Self::Primitive(Primitive::Decimal) => Syntax::Decimal,
            Self::Collection(CollectionKind::List) => Syntax::List,
            Self::Collection(CollectionKind::Map) => Syntax::Map,
            Self::Collection(CollectionKind::Ledger) => Syntax::Ledger,
            Self::Collection(CollectionKind::Set) => Syntax::Set,
            Self::Collection(CollectionKind::Promise) => Syntax::Promise,
            Self::Collection(CollectionKind::Cursor) => Syntax::Stream,
            Self::Collection(CollectionKind::Queue) => Syntax::Queue,
            Self::Collection(CollectionKind::Stack) => Syntax::Stack,
            Self::Collection(CollectionKind::Heap) => Syntax::Heap,
            Self::TensorFamily(TensorFamilyKind::Tensor) => Syntax::Tensor,
            Self::TensorFamily(TensorFamilyKind::Vector) => Syntax::Vector,
            Self::TensorFamily(TensorFamilyKind::Matrix) => Syntax::Matrix,
            Self::TensorFamily(TensorFamilyKind::Sparse) => Syntax::Sparse,
            Self::TensorFamily(TensorFamilyKind::Atomic) => Syntax::Atomic,
            Self::TensorFamily(TensorFamilyKind::Range) => Syntax::Interval,
            Self::IntPolicy(IntPolicy::Trapping) => Syntax::Trapping,
            Self::IntPolicy(IntPolicy::Wrapping) => Syntax::Wrapping,
            Self::IntPolicy(IntPolicy::Saturating) => Syntax::Saturating,
            Self::Words => Syntax::Words,
            Self::Pages => Syntax::Pages,
            Self::Complex => Syntax::Complex,
            Self::Tuple => Syntax::Tuple,
            Self::Record => Syntax::Record,
            Self::Series => Syntax::Series,
            Self::Error => Syntax::Error,
            Self::Trapped => Syntax::Trapped,
            Self::Template => Syntax::Template,
            Self::Signed => Syntax::Signed,
            Self::Unsigned => Syntax::Unsigned,
            Self::Bits => Syntax::Bits,
            Self::Decimal => Syntax::Decimal,
            Self::Frame => Syntax::Frame,
            Self::Status => Syntax::Status,
            Self::Channel => Syntax::Channel,
            Self::SendView => Syntax::SendView,
            Self::ReceiveView => Syntax::ReceiveView,
        }
    }

    /// Recover the semantic [`BuiltinTypeHead`] from the typed AST head carried
    /// across the parser wall.
    #[must_use]
    pub const fn from_syntax(head: radix_syntax::SyntaxBuiltinTypeHead) -> Self {
        use radix_syntax::SyntaxBuiltinTypeHead as Syntax;
        match head {
            Syntax::Rational => Self::Rational,
            Syntax::Ascii => Self::Primitive(Primitive::Ascii),
            Syntax::Text => Self::Primitive(Primitive::String),
            Syntax::Integer => Self::Primitive(Primitive::Int),
            Syntax::Float => Self::Primitive(Primitive::Float),
            Syntax::Boolean => Self::Primitive(Primitive::Bool),
            Syntax::Null => Self::Primitive(Primitive::None),
            Syntax::Void => Self::Primitive(Primitive::Void),
            Syntax::Never => Self::Primitive(Primitive::Never),
            Syntax::Unknown => Self::Primitive(Primitive::Unknown),
            Syntax::Bytes => Self::Primitive(Primitive::Bytes),
            Syntax::Regex => Self::Primitive(Primitive::Regex),
            Syntax::RegexMatch => Self::Primitive(Primitive::Match),
            Syntax::Json => Self::Primitive(Primitive::Json),
            Syntax::DynamicValue => Self::Primitive(Primitive::Value),
            Syntax::Instant => Self::Primitive(Primitive::Instant),
            Syntax::List => Self::Collection(CollectionKind::List),
            Syntax::Map => Self::Collection(CollectionKind::Map),
            Syntax::Ledger => Self::Collection(CollectionKind::Ledger),
            Syntax::Set => Self::Collection(CollectionKind::Set),
            Syntax::Promise => Self::Collection(CollectionKind::Promise),
            Syntax::Stream => Self::Collection(CollectionKind::Cursor),
            Syntax::Queue => Self::Collection(CollectionKind::Queue),
            Syntax::Stack => Self::Collection(CollectionKind::Stack),
            Syntax::Heap => Self::Collection(CollectionKind::Heap),
            Syntax::Tensor => Self::TensorFamily(TensorFamilyKind::Tensor),
            Syntax::Vector => Self::TensorFamily(TensorFamilyKind::Vector),
            Syntax::Matrix => Self::TensorFamily(TensorFamilyKind::Matrix),
            Syntax::Sparse => Self::TensorFamily(TensorFamilyKind::Sparse),
            Syntax::Atomic => Self::TensorFamily(TensorFamilyKind::Atomic),
            Syntax::Interval => Self::TensorFamily(TensorFamilyKind::Range),
            Syntax::Trapping => Self::IntPolicy(IntPolicy::Trapping),
            Syntax::Wrapping => Self::IntPolicy(IntPolicy::Wrapping),
            Syntax::Saturating => Self::IntPolicy(IntPolicy::Saturating),
            Syntax::Words => Self::Words,
            Syntax::Pages => Self::Pages,
            Syntax::Complex => Self::Complex,
            Syntax::Tuple => Self::Tuple,
            Syntax::Record => Self::Record,
            Syntax::Series => Self::Series,
            Syntax::Error => Self::Error,
            Syntax::Trapped => Self::Trapped,
            Syntax::Template => Self::Template,
            Syntax::Signed => Self::Signed,
            Syntax::Unsigned => Self::Unsigned,
            Syntax::Bits => Self::Bits,
            Syntax::Decimal => Self::Decimal,
            Syntax::Frame => Self::Frame,
            Syntax::Status => Self::Status,
            Syntax::Channel => Self::Channel,
            Syntax::SendView => Self::SendView,
            Syntax::ReceiveView => Self::ReceiveView,
        }
    }
}

/// Whether `ty` is a numeric carrier shape: bare or sized `numerus`/`fractus`
/// plus the modular, saturating, ranged and policy-float cells — the shapes
/// the widening lattice applies to.
fn is_numeric_carrier(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(
            Primitive::Int
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Float
                | Primitive::Decimal,
        ) | Type::SizedNumeric(Primitive::Int | Primitive::Float, _)
            | Type::ModularWord(_)
            | Type::SaturatingWord(_)
            | Type::RangedInt { .. }
            | Type::WitnessRangedInt { .. }
            | Type::PolicyFloat(_, _)
            | Type::RangedFloat { .. }
    )
}

/// Diagnostic when `intervallum<T>` is declared with an unsupported bound `T`.
pub const INTERVALLUM_BOUND_MSG: &str = "intervallum bound type must be signatus or instans";

/// v1 `intervallum<T>` bound types: `numerus` (default + sized) and `instans` (default + sized).
#[must_use]
pub fn is_intervallum_bound_type(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Type::Primitive(
            Primitive::Int
                | Primitive::Signed
                | Primitive::Unsigned
                | Primitive::Decimal
                | Primitive::Instant
        ) | Type::SizedNumeric(Primitive::Int, _)
            | Type::RangedInt {
                policy: IntPolicy::Trapping,
                ..
            }
            | Type::WitnessRangedInt {
                policy: IntPolicy::Trapping,
                ..
            }
            | Type::SizedInstant(_)
    )
}

/// Diagnostic when `atomic<T>` is declared with an unsupported element `T`.
pub const ATOMIC_ELEMENT_MSG: &str = "atomic element type must be i32 or u32";

/// v1 `atomic<T>` element types: storage-class signed and unsigned 32-bit integers.
#[must_use]
pub fn is_atomic_element_type(types: &TypeTable, ty: TypeId) -> bool {
    matches!(
        types.get(ty),
        Type::SizedNumeric(Primitive::Int, NumericWidth::I32 | NumericWidth::U32)
    )
}

/// Reason why a `complex<T>` component type is rejected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComplexComponentIssue {
    /// Component is unsigned (`float[0, E, M]`): complex negation/conjugation requires a sign bit.
    UnsignedFloat,
    /// Component is exponent-only (`float[S, E, 0]`): complex values require a zero representation.
    ExponentOnlyFloat,
    /// Component carries a store policy or range wrapper (`trapping<...>`, `saturating<...>`).
    PolicyFloat,
    /// Component is not a binary floating-point type.
    NotBinaryFloat,
}

/// Validate a `complex<T>` component type.
///
/// Returns:
/// - `Ok(Some(format))` for any admitted concrete bare signed IEEE binary float (`S = 1, M >= 1`).
/// - `Ok(None)` for deferred generic/inference/symbolic-float/error placeholders (re-checked on
///   specialization once concrete).
/// - `Err(issue)` for disallowed concrete component types (unsigned floats, exponent-only floats,
///   policy/ranged floats, integers, decimals, non-numerics).
///
/// # Errors
///
/// Returns [`ComplexComponentIssue`] when `ty` is a concrete type disallowed as a complex component.
pub fn validate_complex_component(
    types: &TypeTable,
    ty: TypeId,
) -> Result<Option<crate::FloatFormat>, ComplexComponentIssue> {
    match types.get(ty) {
        Type::Alias(_, inner) => validate_complex_component(types, *inner),
        Type::Param(_) | Type::Infer(_) | Type::Error => Ok(None),
        Type::SymbolicFloat { sign, exp, mant } => {
            match types.get_index(*sign) {
                IndexExpr::Literal(0) => return Err(ComplexComponentIssue::UnsignedFloat),
                IndexExpr::Literal(v) if *v != 1 => {
                    return Err(ComplexComponentIssue::NotBinaryFloat);
                }
                _ => {}
            }
            if matches!(types.get_index(*mant), IndexExpr::Literal(0)) {
                return Err(ComplexComponentIssue::ExponentOnlyFloat);
            }
            if matches!(types.get_index(*exp), IndexExpr::Literal(e) if *e < 2) {
                return Err(ComplexComponentIssue::NotBinaryFloat);
            }
            if matches!(
                (
                    types.get_index(*sign),
                    types.get_index(*exp),
                    types.get_index(*mant),
                ),
                (
                    IndexExpr::Literal(_),
                    IndexExpr::Literal(_),
                    IndexExpr::Literal(_)
                )
            ) {
                return Err(ComplexComponentIssue::NotBinaryFloat);
            }
            Ok(None)
        }
        Type::Primitive(Primitive::Float) => Ok(Some(crate::FloatFormat::F64)),
        Type::SizedNumeric(Primitive::Float, width) => match width.float_format() {
            Some(fmt) if !fmt.is_signed() => Err(ComplexComponentIssue::UnsignedFloat),
            Some(fmt) if fmt.is_exponent_only() => Err(ComplexComponentIssue::ExponentOnlyFloat),
            Some(fmt) => Ok(Some(fmt)),
            None => Err(ComplexComponentIssue::NotBinaryFloat),
        },
        Type::PolicyFloat(_, _) | Type::RangedFloat { .. } => {
            Err(ComplexComponentIssue::PolicyFloat)
        }
        _ => Err(ComplexComponentIssue::NotBinaryFloat),
    }
}

/// Whether `ty` is a time carrier: bare `instans` or `instans<N>`, the shapes
/// the precision widening lattice applies to.
fn is_instans_carrier(ty: &Type) -> bool {
    matches!(
        ty,
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_)
    )
}

/// Check that every `IndexId` embedded in an `IndexExpr` is within bounds.
///
/// Used by [`TypeTable::from_snapshot`] alongside [`type_refs_in_bounds`] so
/// that nested `IndexExpr::Tuple` children cannot smuggle dangling references
/// past the snapshot integrity check.
fn index_refs_in_bounds(expr: &IndexExpr, indices_len: usize) -> bool {
    let index_in_bounds = |id: &IndexId| (id.0 as usize) < indices_len;
    match expr {
        IndexExpr::Tuple(dims) => dims.iter().all(index_in_bounds),
        IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => index_in_bounds(base),
        IndexExpr::Divide { numerator, .. } => index_in_bounds(numerator),
        IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
            index_in_bounds(lhs) && index_in_bounds(rhs)
        }
        IndexExpr::Literal(_)
        | IndexExpr::Param(_)
        | IndexExpr::Runtime(_)
        | IndexExpr::LengthRange { .. }
        | IndexExpr::Infer(_)
        | IndexExpr::Unspecified => true,
    }
}

/// Check that every `TypeId` and `IndexId` embedded in `ty` is within bounds.
///
/// Used by [`TypeTable::from_snapshot`] to reject corrupt snapshots that
/// reference entries beyond the serialized arena.
fn type_refs_in_bounds(ty: &Type, types_len: usize, indices_len: usize) -> bool {
    let type_in_bounds = |id: &TypeId| (id.0 as usize) < types_len;
    let index_in_bounds = |id: &IndexId| (id.0 as usize) < indices_len;
    match ty {
        Type::Array(e)
        | Type::Set(e)
        | Type::Promise(e)
        | Type::Cursor(e)
        | Type::Queue(e)
        | Type::Stack(e)
        | Type::Option(e)
        | Type::Atomic(e)
        | Type::Complex(e)
        | Type::Ref(_, e)
        | Type::Alias(_, e) => type_in_bounds(e),
        Type::Heap {
            element, capacity, ..
        } => type_in_bounds(element) && capacity.is_none_or(|cap| index_in_bounds(&cap)),
        Type::Map(k, v)
        | Type::Ledger(k, v)
        | Type::PromiseFailable(k, v)
        | Type::AsyncCursor(k, v) => type_in_bounds(k) && type_in_bounds(v),
        Type::Range(e, step) => type_in_bounds(e) && index_in_bounds(step),
        Type::Record(fields) => fields.values().all(type_in_bounds),
        Type::Tuple(elems) => elems.iter().all(type_in_bounds),
        Type::Union(members) | Type::Intersection(members) => members.iter().all(type_in_bounds),
        Type::Applied(base, args) => {
            type_in_bounds(base)
                && args.iter().all(|arg| match arg {
                    AppliedArg::Type(id) => type_in_bounds(id),
                    AppliedArg::Size(id) => index_in_bounds(id),
                    AppliedArg::Policy(_) => true,
                })
        }
        Type::Func(sig) => {
            sig.params.iter().all(|p| type_in_bounds(&p.ty))
                && type_in_bounds(&sig.ret)
                && sig.err.is_none_or(|e| type_in_bounds(&e))
                && sig.type_params.iter().all(|param| match &param.constraint {
                    TypeParamConstraint::Any
                    | TypeParamConstraint::Float
                    | TypeParamConstraint::Signed
                    | TypeParamConstraint::Unsigned
                    | TypeParamConstraint::Bits
                    | TypeParamConstraint::Word
                    | TypeParamConstraint::Page
                    | TypeParamConstraint::Decimal => true,
                    TypeParamConstraint::OneOf(ids) => ids.iter().all(type_in_bounds),
                    TypeParamConstraint::Implements(refs) => refs
                        .iter()
                        .all(|contract| contract.args.iter().all(type_in_bounds)),
                })
        }
        Type::Tensor(e, s) | Type::Vector(e, s) | Type::Matrix(e, s) | Type::Sparse(e, s) => {
            type_in_bounds(e) && index_in_bounds(s)
        }
        Type::BoundedArray { element, capacity }
        | Type::BoundedQueue { element, capacity }
        | Type::BoundedStack { element, capacity } => {
            type_in_bounds(element) && index_in_bounds(capacity)
        }
        Type::RangedArray { element, .. } => type_in_bounds(element),
        Type::BoundedString { capacity }
        | Type::BoundedAscii { capacity }
        | Type::BoundedBytes { capacity }
        | Type::Pages { count: capacity } => index_in_bounds(capacity),
        Type::SymbolicFloat { sign, exp, mant } => {
            index_in_bounds(sign) && index_in_bounds(exp) && index_in_bounds(mant)
        }
        Type::SymbolicSigned { width }
        | Type::SymbolicUnsigned { width }
        | Type::SymbolicBits { width } => index_in_bounds(width),
        Type::SymbolicDecimal { width, scale } => index_in_bounds(width) && index_in_bounds(scale),
        Type::Point(space) => space.refs_in_bounds(types_len, indices_len),
        Type::Rational
        | Type::Primitive(_)
        | Type::TensorEdgePolicy(_)
        | Type::SizedNumeric(_, _)
        | Type::Bits(_)
        | Type::ModularWord(_)
        | Type::SaturatingWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::SizedInstant(_)
        | Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::Space(_)
        | Type::Param(_)
        | Type::Infer(_)
        | Type::InferUnion(_)
        | Type::MarkerHole { .. }
        | Type::Error => true,
    }
}

/// Access discipline stored in a [`Type::Ref`] wrapper.
///
/// `Immutable`/`Mutable` are the two borrow disciplines; `Own`/`Copy` are
/// acquisition events. The four spell `de`/`ref`, `in`/`mut`, `own`/`penes`,
/// `copy`/`exemplum`; see [`AccessMarker`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SemanticMutability {
    /// Shared, immutable access (`de` / `ref`).
    Immutable,
    /// Exclusive, mutable access (`in` / `mut`).
    Mutable,
    /// Exclusive value (`own` / `penes`).
    Own,
    /// Duplicate-then-own (`copy` / `exemplum`).
    Copy,
}

/// Access-discipline marker fact stored in the type table.
///
/// `ref`/`mut` re-spell the existing `De`/`In` identities. `own`/`copy` are
/// new identities. All four wrap the inner type as [`Type::Ref`] plus the
/// matching [`SemanticMutability`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AccessMarker {
    /// `de` / `ref`.
    Ref,
    /// `in` / `mut`.
    Mut,
    /// `own` / `penes`.
    Own,
    /// `copy` / `exemplum`.
    Copy,
}

impl AccessMarker {
    /// Type-table mutability used to intern this marker as [`Type::Ref`].
    #[must_use]
    pub fn mutability(self) -> SemanticMutability {
        match self {
            Self::Ref => SemanticMutability::Immutable,
            Self::Mut => SemanticMutability::Mutable,
            Self::Own => SemanticMutability::Own,
            Self::Copy => SemanticMutability::Copy,
        }
    }
}

impl SemanticMutability {
    /// Marker identity stored by this [`Type::Ref`] wrapper.
    #[must_use]
    pub fn access_marker(self) -> AccessMarker {
        match self {
            Self::Immutable => AccessMarker::Ref,
            Self::Mutable => AccessMarker::Mut,
            Self::Own => AccessMarker::Own,
            Self::Copy => AccessMarker::Copy,
        }
    }
}

/// Semantic callable contract.
///
/// The signature captures parameter passing modes, return type, optional error
/// type, and async/generator modifiers so backends and analyses can reason
/// about calls without re-reading syntax annotations.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FuncSig {
    /// Ordered declaration row of generic parameters.
    ///
    /// Sort, constraint, and default travel with each name so no consumer has
    /// to reconstruct the kind from where the name occurs in the signature.
    pub type_params: Vec<GenericParamDescriptor>,
    /// Ordered value parameters.
    pub params: Vec<ParamType>,
    /// Success-channel return type.
    pub ret: TypeId,
    /// Alternate-channel type of a failable callable (`T ⇥ E`); `None` when
    /// the callable cannot fail.
    pub err: Option<TypeId>,
    /// Whether completion is asynchronous (the `fiet`/`fient` postures).
    pub is_async: bool,
    /// Whether the callable produces a stream (the `fiunt`/`fient` postures).
    pub is_generator: bool,
    /// Whether the closure/function type may capture outer bindings (`captura` / `capture`).
    /// Capture-free (`false`) is the default.
    #[serde(default)]
    pub is_capturing: bool,
    /// Whether the callable is effect-free (`purus` / `pure`).
    #[serde(default)]
    pub is_pure: bool,
    /// Whether the callable is author-enforced read-only (`immutata` / `readonly`).
    #[serde(default)]
    pub is_readonly: bool,
    /// Whether the callable is allocation-free (`generis` / `static`).
    #[serde(default)]
    pub is_static: bool,
}

/// A compile-time policy argument, either a policy name or a forwarded parameter.
///
/// This representation is independent of value and type arguments. Name resolution
/// determines which variant applies before specialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GenericPolicyArg {
    /// A resolved policy name.
    Policy(LexSymbol),
    /// A reference to an enclosing generic policy parameter.
    Param(LexSymbol),
    /// An unsolved policy inference hole (`via _`). Never falls back to a
    /// default policy: it is solved from context or refused.
    Infer(super::policy_inference::PolicyVar),
}

impl GenericPolicyArg {
    /// Substitute one parameter without changing concrete or unrelated policies.
    pub fn substitute(self, parameter: LexSymbol, argument: Self) -> Self {
        match self {
            Self::Param(name) if name == parameter => argument,
            _ => self,
        }
    }

    /// Apply a binding vector simultaneously, without rewriting a forwarded argument
    /// using another binding from the same call. The first matching binding wins.
    pub fn substitute_bindings(self, bindings: &[(LexSymbol, Self)]) -> Self {
        match self {
            Self::Param(name) => bindings
                .iter()
                .find_map(|(parameter, argument)| (*parameter == name).then_some(*argument))
                .unwrap_or(self),
            Self::Policy(_) | Self::Infer(_) => self,
        }
    }
}

/// Identity rule a resolved scoped policy domain carries for its members.
///
/// The written domain kind decides how witnesses compare against members: a
/// named enum domain holds authored variant identities that compare
/// literally, while a listed domain `[a, b]` resolves recognized reduction
/// words to their builtin identities at declaration and resolves explicit
/// witnesses through the reader locale pack.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PolicyDomainKind {
    /// `via P ∈ [a, b]` (or an unrestricted flattened row): reduction members
    /// carry builtin identities and witnesses resolve through the reader pack.
    Listed,
    /// `via P ∈ MyEnum`: members are authored enum variant identities and
    /// witnesses compare literally.
    Named,
}

/// Resolved members of a scoped policy parameter's domain.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PolicyDomain {
    /// Bare policy member symbols in declaration order.
    pub members: Vec<LexSymbol>,
    /// Identity rule carried by the domain's members.
    pub kind: PolicyDomainKind,
}

impl PolicyDomain {
    /// A listed domain whose reduction members carry builtin identities.
    #[must_use]
    pub fn listed(members: Vec<LexSymbol>) -> Self {
        Self {
            members,
            kind: PolicyDomainKind::Listed,
        }
    }

    /// A named enum domain whose members are authored variant identities.
    #[must_use]
    pub fn named(members: Vec<LexSymbol>) -> Self {
        Self {
            members,
            kind: PolicyDomainKind::Named,
        }
    }

    /// Whether a concrete policy belongs to this domain.
    pub fn contains(&self, member: LexSymbol) -> bool {
        self.members.contains(&member)
    }

    /// Whether every policy in this domain is admitted by `other`.
    pub fn is_subset_of(&self, other: &Self) -> bool {
        self.members.iter().all(|member| other.contains(*member))
    }
}

/// Declared sort of one generic parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GenericParamSort {
    /// Type parameter (`T`, `U`, …).
    Type,
    /// Compile-time size/index parameter (`magnitudo N`).
    Size,
    /// Compile-time policy parameter (`via V`).
    Policy,
}

/// Declaration-time `=` default of one generic parameter.
///
/// The variant always matches the parameter's [`GenericParamSort`]; the parser
/// enforces the pairing at the source spelling.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SemanticGenericParamDefault {
    /// Type default, legal on [`GenericParamSort::Type`] parameters.
    Type(TypeId),
    /// Natural-literal default, legal on [`GenericParamSort::Size`]
    /// parameters.
    Size(u64),
    /// Bare policy-member default, legal on [`GenericParamSort::Policy`]
    /// parameters. Checked against the parameter's domain when it has one.
    PolicyName(LexSymbol),
    /// Compiler-owned policy default, carrying the concrete policy or a
    /// forwarded policy parameter. Used by catalog intrinsic rows whose word
    /// vocabulary is fixed by the row.
    Policy(GenericPolicyArg),
}

/// One ordered generic parameter of a callable contract.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct GenericParamDescriptor {
    /// Declared parameter name.
    pub name: LexSymbol,
    /// Declared sort (type, compile-time size, or policy).
    pub sort: GenericParamSort,
    /// Source-declared admission rule for concrete type arguments.
    pub constraint: TypeParamConstraint,
    /// Declaration-time `=` default; `None` when the parameter has none.
    pub default: Option<SemanticGenericParamDefault>,
    /// Resolved scoped policy domain (`via P ∈ MyEnum` / `via P ∈ [a, b]`),
    /// or `None` when the parameter's policy words are unrestricted.
    #[serde(default)]
    pub domain: Option<PolicyDomain>,
}

/// Admission rule a concrete type argument must satisfy for one generic
/// parameter.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TypeParamConstraint {
    /// Unconstrained: any type argument is admitted.
    Any,
    /// Closed choice: the argument must be one of these types.
    OneOf(Vec<TypeId>),
    /// `T implet C<…> ∩ D<…>`: every witness must nominally declare each
    /// contract with these arguments. Arguments may mention the callable's
    /// own type parameters.
    Implements(Vec<ContractRef>),
    /// `fractus F`: the argument must be a binary float type.
    Float,
    /// `signatus I`: the argument must be a fixed-width signed integer (`i8`..`i64`).
    Signed,
    /// `insignatus U`: the argument must be a fixed-width unsigned integer (`u8`..`u64`).
    Unsigned,
    /// `bits B`: the argument must be a raw-bits width (`b8`..`b64`).
    Bits,
    /// `verbum W` (en `word W`): the argument must be a word-aligned width (`w1`..`w32` / `verba<magnitudo N>`).
    Word,
    /// `pagina P` (en `page P`): the argument must be a page-aligned buffer width (`p1`..`p32` / `paginae<magnitudo N>`).
    Page,
    /// `decimalis D` (en `decimal D`): the argument must be a concrete fixed-point decimal width (`d64`, `decimal[S]`, `decimal[W, S]`).
    Decimal,
}

impl TypeParamConstraint {
    /// Whether this numeric constraint exposes the named width constant.
    ///
    /// Use representative primitive widths so generic member validation shares
    /// the same family/member rules as concrete width constant evaluation.
    #[must_use]
    pub fn supports_width_constant(&self, member: &str) -> bool {
        use crate::numeric_width::{NumericWidth, width_constant};

        let width = match self {
            Self::Signed => NumericWidth::I8,
            Self::Unsigned => NumericWidth::U8,
            Self::Float => NumericWidth::F32,
            _ => return false,
        };
        width_constant(width, member).is_some()
    }
}

/// One contract named by an `implet` clause, with its type arguments.
///
/// A genus header (`genus Persona implet Orderable<Persona>`) and a type
/// parameter bound (`T implet Orderable<T>`) share this shape.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ContractRef {
    /// The contract (`implendum`) declaration the witness must implement.
    pub contract: DefId,
    /// Type arguments of the named contract, in declaration order; empty for
    /// a non-generic contract.
    pub args: Vec<TypeId>,
}

/// How the call binder resolved one generic parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GenericBindingSource {
    /// Bound by the caller's explicit generic prefix.
    Explicit,
    /// Solved from value arguments, receiver shapes, or the expected result.
    Inferred,
    /// Still unbound after inference; the declaration's `=` default fired.
    Defaulted,
}

/// Resolved witness of one generic parameter at a checked call.
///
/// The variant matches the parameter's declared [`GenericParamSort`]: type
/// parameters bind a type, size parameters bind an index expression, and policy
/// parameters bind a [`GenericPolicyArg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GenericWitness {
    Type(TypeId),
    Size(IndexId),
    Policy(GenericPolicyArg),
}

/// One parameter's resolved binding, in declaration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ResolvedGenericBinding {
    /// The declared parameter name this row binds.
    pub name: LexSymbol,
    /// How the binding was decided.
    pub source: GenericBindingSource,
    /// The resolved value.
    pub witness: GenericWitness,
}

/// Complete ordered resolved generic vector for one checked generic call.
///
/// Recorded by the typecheck binder so downstream specialization never has to
/// repeat inference or guess which defaults fired. Rows accumulate in call
/// checking order; the call expression `HirId` identifies the call site within
/// the source module.
/// The optional call expression `HirId` is recorded for identity-based consumers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedGenericCall {
    /// Source span of the call site.
    pub call_span: radix_lexer::Span,
    /// Identity of the checked call expression. Rows written before ids were
    /// recorded omit it.
    #[serde(default)]
    pub call_id: Option<HirId>,
    /// Resolved declaration identity when the call was a direct named call.
    /// Older artifact readers may omit this field; the span remains useful for
    /// diagnostics and for callers that do not need instance planning.
    #[serde(default)]
    pub callee: Option<DefId>,
    /// One row per declared generic parameter, in declaration order.
    pub bindings: Vec<ResolvedGenericBinding>,
}

impl ResolvedGenericCall {
    /// Find a named policy witness without conflating a forwarded parameter with a word.
    pub fn policy_argument(
        &self,
        interner: &radix_lexer::Interner,
        parameter: &str,
    ) -> Option<GenericPolicyArg> {
        let binding = self
            .bindings
            .iter()
            .find(|binding| interner.resolve(binding.name) == parameter)?;
        match binding.witness {
            GenericWitness::Policy(policy) => Some(policy),
            _ => None,
        }
    }
}

/// Find the generic binding row recorded for one call expression and optional callee.
///
/// Rows are identified by the call expression `HirId`, never by span: a row written
/// before ids were recorded (`call_id: None`) never matches, and a nested call that
/// merely shares or sits inside the caller's span is not the caller's row. Rows are
/// searched newest first and a differing recorded callee filters the row out.
pub fn find_resolved_generic_call(
    rows: &[ResolvedGenericCall],
    callee: Option<DefId>,
    call_id: HirId,
) -> Option<&ResolvedGenericCall> {
    rows.iter().rev().find(|row| {
        row.call_id == Some(call_id)
            && !(callee.is_some() && row.callee.is_some() && row.callee != callee)
    })
}

/// Type and passing policy for one function parameter.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ParamType {
    /// Declared parameter type.
    pub ty: TypeId,
    /// Passing/ownership mode.
    pub mode: SemanticParamMode,
    /// Whether callers may omit this argument (a `sponte` marker or a default).
    pub optional: bool,
    /// Whether the parameter is a source `sponte` slot: an optional value may be
    /// stored into it. A merely defaulted parameter is omittable but not sponte.
    pub sponte: bool,
}

/// How one parameter is passed, as seen by semantic analysis.
///
/// An unmarked parameter is `Owned`; the explicit markers lower as
/// `de` → `Ref`, `in` → `MutRef`, `ex` → `Move`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SemanticParamMode {
    /// Value parameter: the callee owns its binding.
    Owned,
    /// Shared borrow (`de`).
    Ref,
    /// Mutable borrow (`in`).
    MutRef,
    /// Ownership transfer into the callee (`ex`).
    Move,
}

/// Identity of one inference metavariable.
///
/// Allocated by whichever pass opens the hole (type inference, union holes,
/// marker holes; a source span offset is a common source of the number). The
/// table never interprets the value — it is compared for identity only.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct InferVar(pub u32);

/// Closed-marker family for [`Type::MarkerHole`].
///
/// Width and precision enums stay closed; this names which family the hole
/// belongs to so `modulus<_>` cannot become `saturatus<u8>`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MarkerFamily {
    /// The wrapping-word family (`modulus<W>`).
    Wrapping,
    /// The saturating family (`saturatus<W>`).
    Saturating,
    /// The time-precision family (`instans<N>`).
    Instant,
}

#[cfg(test)]
#[path = "types_test.rs"]
mod types_test;

#[cfg(test)]
#[path = "aliasing_container_test.rs"]
mod aliasing_container_test;

#[cfg(test)]
#[path = "rational_identity_test.rs"]
mod rational_identity_test;
