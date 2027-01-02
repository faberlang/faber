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

/// Which operand(s) of a query filter predicate were lifted as absence-aware
/// reads on a typed `field<D, T ∪ none>` (`#5230`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AbsenceAwarePredicate {
    /// Whether the left operand is an absence-aware nullable field read.
    pub lhs: bool,
    /// Whether the right operand is an absence-aware nullable field read.
    pub rhs: bool,
}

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
    /// Fast guard for deferred witness scans; reconstructed from snapshots.
    pub(crate) has_family_applications: bool,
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
    /// Interior-mutable: `is_assignable` takes `&self`. Arena entries are append-only;
    /// checked space metadata mutations explicitly invalidate this memo.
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
    /// Resolved single-key named record/class member grouped reductions keyed by
    /// the reduction expression's `HirId.0` (`#4948`).
    /// Transient per-analysis fact; never serialized into [`TypeTableSnapshot`].
    pub named_group_reductions: FxHashMap<u32, crate::observed_group::NamedGroupReductionPlan>,
    /// Checked absence-aware nullable field predicates inside an active query
    /// filter (`for ... if ...` or reduction `if ...`), keyed by the predicate
    /// binary expression's `HirId.0` (`#5230`).
    ///
    /// Transient per-analysis fact; never serialized into [`TypeTableSnapshot`],
    /// and restored/validated from checked HIR by `artifact_expr_facts`.
    pub absence_aware_predicates: FxHashMap<u32, AbsenceAwarePredicate>,
    /// Checked declaration-ordered axis domains for each `spatium` declaration (`DefId`).
    /// Populated during typechecking so constraints, methods, shape/capacity queries, and
    /// specialization read one shared domain model.
    /// Transient per-analysis fact; never serialized into [`TypeTableSnapshot`].
    pub(crate) space_domains: FxHashMap<DefId, crate::space::SpaceDomainSpec>,
    /// Checked finite mapping declarations; not rectangular axis domains.
    pub(crate) space_mappings: FxHashMap<DefId, crate::space::SpaceMappingSpec>,
    /// Ordered relation syntax retained for declared relation domains.
    pub(crate) space_relations: FxHashMap<DefId, SpaceRef>,
    /// Checked dependent sum and product binder declarations (`#4425`).
    /// Transient per-analysis fact; serialization is tracked separately (`#4423`).
    pub(crate) space_binders: FxHashMap<DefId, crate::space::SpaceBinderSpec>,
    /// Checked inline dependent sum and product binder anchors keyed by span `(start, end)` (`#4425`).
    /// Transient per-analysis fact; serialization is tracked separately (`#4423`).
    pub(crate) space_binder_exprs: FxHashMap<(u32, u32), crate::space::SpaceBinderSpec>,
    /// Checked signatures and equivalence metadata for space families and partial aliases.
    /// Transient per-analysis fact; serialization is tracked separately (`#4423`).
    pub(crate) space_families: FxHashMap<DefId, crate::space::SpaceFamilySpec>,
    /// Normalized dependent bodies for non-family spaces with earlier-axis dependencies (`#4421`).
    /// Transient per-analysis fact; serialization is tracked separately (`#4423`).
    pub(crate) space_dependent_domains:
        FxHashMap<DefId, crate::space_dependent::DependentSpaceSpec>,
    /// Normalized pure bodies for validated zero-argument `spatium` methods (`#4421`).
    /// Transient per-analysis fact; serialization is tracked separately (`#4423`).
    pub(crate) space_method_bodies: FxHashMap<(DefId, u32), crate::space::SpacePredicateExpr>,
    /// Checked scoped witness evidence for [`SpaceRef::Apply`] spans `(start, end)`.
    /// Transient per-analysis fact; serialization is tracked separately (`#4423`).
    pub(crate) space_applications: FxHashMap<(u32, u32), crate::space::SpaceApplicationWitness>,
    /// Normalized static membership predicates for [`SpaceRef::Refine`] spans `(start, end)`.
    /// Populated during typechecking so MIR lowering and `resolve_space_ref_domain*`
    /// preserve refinements across type aliases, return types, and specialization.
    /// Transient per-analysis fact; never serialized into [`TypeTableSnapshot`].
    pub(crate) space_refinements: FxHashMap<(u32, u32), crate::space::SpacePredicateExpr>,
    /// Consumer-local refinement witnesses keyed by `(interface identity, base, source span, predicate)`.
    /// Transient per-analysis fact; never serialized into [`TypeTableSnapshot`].
    pub(crate) imported_space_refinements:
        FxHashMap<crate::space::ImportedSpaceRefinementKey, (u32, u32)>,
    /// Consumer-local refinement identities reserved even when their predicate is unknown.
    pub(crate) reserved_space_refinements: FxHashSet<(u32, u32)>,
    /// Next synthetic identity to consider, descending through the full u32 space.
    pub(crate) next_imported_space_refinement: Option<u32>,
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

impl Default for TypeTable {
    fn default() -> Self {
        Self::new()
    }
}

/// One checked argument in a nominal or alias application.
#[cfg(test)]
#[path = "types_test.rs"]
mod types_test;

#[cfg(test)]
#[path = "aliasing_container_test.rs"]
mod aliasing_container_test;

#[cfg(test)]
#[path = "rational_identity_test.rs"]
mod rational_identity_test;

mod catalog;
mod generics;
mod model;
mod table_construct;
mod table_core;
mod table_relations;
pub use catalog::*;
use catalog::{index_refs_in_bounds, is_instans_carrier, is_numeric_carrier, type_refs_in_bounds};
pub use generics::*;
pub use model::*;
