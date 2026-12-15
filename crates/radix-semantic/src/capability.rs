//! Read-only capability queries over analyzed HIR and its companion facts.
//!
//! `radix-types::capability` owns the target-neutral vocabulary: kinds, answers, proofs, and
//! rejection reasons. This module owns the query traits, a fail-closed placeholder, the durable
//! function-provenance rows, and [`DerivedCapabilityQueries`]. Typechecking, access-event analysis,
//! and flow-sensitive borrow-region inference remain with their respective producers.
//!
//! Inputs must describe one snapshot: HIR, its type/index arena, access and function facts, and
//! any attached provenance or visibility rows. `TypeId` and `IndexId` belong to that arena;
//! `DefId` and `HirId` belong to that HIR analysis, even when serialized. Constructors do not
//! validate this coherence. Results are proof payloads or classified rejections, not diagnostics
//! or a certificate that the whole program is valid for a target. Missing facts stay
//! [`CapabilityReason::MissingFact`]; a settled unsupported law uses
//! [`CapabilityReason::UnsupportedRepresentation`].
//!
//! Queries leave semantic authorities unchanged but memoize answers and lazily index HIR in a
//! `RefCell`. Attach optional inputs before querying: builders do not invalidate cached answers.
//! Arena lookups can panic for invalid handles; unsupported nominal recursion is rejected, while
//! structural type/index edges are assumed well formed. Nothing here reads files, launches tools,
//! emits diagnostics, or executes Faber code.
//!
//! Upstream, `passes::borrow_region::reduce` constructs durable provenance from transient regions.
//! Downstream, `analyzed_application` carries these rows with the coherent application, and
//! `radix-module` maps them to and from analyzed-HIR artifacts. Target admission and HIR-to-MIR
//! lowering are separate downstream boundaries.

use crate::SemanticParamMode;
use crate::access_facts::AccessFactTable;
use crate::function_facts::{CaptureMode, FunctionFactTable};
use crate::passes::borrow_region::RegionFacts;
use crate::passes::visibility_annotation::VisibilityTier;
use handroll::FxHashMap;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{
    DefId, HirEnum, HirExpressionKind, HirFunction, HirId, HirItemKind, HirModule, HirStruct,
};
use radix_types::{
    AccessMarker, AppliedArg, IndexExpr, IndexId, NumericWidth, Primitive, Type, TypeId,
};
use serde::{Deserialize, Serialize};
use std::cell::RefCell;

/// Capability vocabulary owned by `radix-types::capability`, re-exported without new identities.
///
/// Proof payloads, rejection reasons, and type/index/function summary contracts are defined there;
/// this module supplies their semantic query providers and the HIR-keyed place summary.
pub use radix_types::{
    CAPABILITY_VOCABULARY_VERSION, CapabilityAnswer, CapabilityFamily, CapabilityKind,
    CapabilityReason, CapturePosture, CaptureRequirement, EffectPosture, ExportVisibility,
    FunctionCapabilityAnswer, FunctionCapabilityKind, FunctionCapabilityProof,
    FunctionCapabilitySummary, IndexCapabilityAnswer, IndexCapabilityKind, IndexCapabilityProof,
    IndexCapabilitySummary, Liveness, ParameterAccess, ParameterAccessPosture,
    PlaceCapabilityAnswer, PlaceCapabilityKind, PlaceCapabilityProof, RecursionOutcome,
    RegionRelationship, RequiredRegionRelationships, ReturnedBorrowProvenance,
    SolvedIndexedIdentity, TypeCapabilityAnswer, TypeCapabilityKind, TypeCapabilityProof,
    TypeCapabilitySummary,
};

/// All eight place/value capability answers for one existing [`HirId`].
///
/// Keep this row with its HIR snapshot. Each answer independently carries a proof or a rejection;
/// rejection need not mean the capability is false. Public construction and deserialization do
/// not validate that the answers match `hir_id` or even correspond to their field's kind.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PlaceCapabilitySummary {
    /// Use-site identity in the accompanying HIR module, not a persistent source identity.
    pub hir_id: HirId,
    /// Whether the source value may be read at this use site.
    pub readable: PlaceCapabilityAnswer,
    /// Whether the place may be written at this use site.
    pub writable: PlaceCapabilityAnswer,
    /// Whether the place admits mutable access at this use site.
    pub mutable: PlaceCapabilityAnswer,
    /// Whether the source value may be moved at this use site.
    pub movable: PlaceCapabilityAnswer,
    /// Whether the source value may be shared-borrowed at this use site.
    pub shared_borrowable: PlaceCapabilityAnswer,
    /// Whether the source value may be mutably borrowed at this use site.
    pub mutably_borrowable: PlaceCapabilityAnswer,
    /// Whether duplication followed by ownership acquisition is admitted at this use site.
    pub duplicate_then_own: PlaceCapabilityAnswer,
    /// Settled source liveness, carried as `PlaceCapabilityProof::Liveness` when proven.
    pub liveness_at_use: PlaceCapabilityAnswer,
}

impl PlaceCapabilitySummary {
    /// Construct a row whose eight answers all reject with [`CapabilityReason::MissingFact`].
    ///
    /// Preserves `hir_id` without checking that a corresponding HIR node exists. This is an
    /// unpopulated summary, not evidence that all eight capabilities are false.
    #[must_use]
    pub fn missing(hir_id: HirId) -> Self {
        Self {
            hir_id,
            readable: CapabilityAnswer::missing_fact(),
            writable: CapabilityAnswer::missing_fact(),
            mutable: CapabilityAnswer::missing_fact(),
            movable: CapabilityAnswer::missing_fact(),
            shared_borrowable: CapabilityAnswer::missing_fact(),
            mutably_borrowable: CapabilityAnswer::missing_fact(),
            duplicate_then_own: CapabilityAnswer::missing_fact(),
            liveness_at_use: CapabilityAnswer::missing_fact(),
        }
    }

    /// Borrow the stored answer for `kind` without deriving or validating it.
    #[must_use]
    pub fn capability(&self, kind: PlaceCapabilityKind) -> &PlaceCapabilityAnswer {
        match kind {
            PlaceCapabilityKind::Readable => &self.readable,
            PlaceCapabilityKind::Writable => &self.writable,
            PlaceCapabilityKind::Mutable => &self.mutable,
            PlaceCapabilityKind::Movable => &self.movable,
            PlaceCapabilityKind::SharedBorrowable => &self.shared_borrowable,
            PlaceCapabilityKind::MutablyBorrowable => &self.mutably_borrowable,
            PlaceCapabilityKind::DuplicateThenOwn => &self.duplicate_then_own,
            PlaceCapabilityKind::LivenessAtUse => &self.liveness_at_use,
        }
    }
}

/// Read-only structural type capability interface over a provider's type arena.
///
/// Answers must preserve [`CapabilityReason`] distinctions: missing or unresolved input is not a
/// negative proof. Implementations consult the snapshot's type and index authorities; a usable
/// answer does not establish backend availability or whole-program validity.
pub trait TypeCapabilityQueries {
    /// Query one law or indexed-identity summary for an arena-local [`TypeId`].
    ///
    /// The ID and all reachable handles must belong to the provider's snapshot. Answers are
    /// deterministic for a fixed snapshot and kind; failed derivation returns `Rejected` rather
    /// than emitting a diagnostic. Unsupported laws and unavailable facts remain distinguishable.
    ///
    /// # Panics
    ///
    /// Arena-backed providers may panic on out-of-bounds type or index handles. They do not
    /// detect a foreign arena's handle merely because its numeric value is in range.
    fn type_capability(&self, type_id: TypeId, kind: TypeCapabilityKind) -> TypeCapabilityAnswer;
}

/// Read-only solved-index capability query interface.
///
/// The vocabulary has exactly one index kind (whether one existing
/// [`IndexId`] is solved), so the kind parameter is carried for symmetry
/// with the other families.
pub trait IndexCapabilityQueries {
    /// Query whether an arena-local index expression is solved enough for observation.
    ///
    /// Supply a valid, acyclic term in the provider's index arena. With
    /// [`DerivedCapabilityQueries`], parameters and runtime extents count as solved; a proof does
    /// not promise a compile-time constant. Inference and unspecified terms return classified
    /// rejections, while invalid affine/division arithmetic is unsupported representation.
    /// Answers are deterministic for fixed inputs and do not emit diagnostics.
    ///
    /// # Panics
    ///
    /// Arena-backed providers may panic on out-of-bounds root or child index handles.
    fn index_capability(
        &self,
        index_id: IndexId,
        kind: IndexCapabilityKind,
    ) -> IndexCapabilityAnswer;
}

/// Read-only capability queries keyed to source-binding uses in a HIR snapshot.
///
/// Results concern a particular use, not every occurrence of the binding. Implementations must
/// preserve missing-fact rejections rather than generalizing a death event across control flow.
pub trait PlaceCapabilityQueries {
    /// Query one place capability at an existing HIR expression identity.
    ///
    /// An absent use site returns [`CapabilityReason::MissingFact`] without panicking. The derived
    /// provider also requires a path expression naming a binding; it indexes the module entry,
    /// top-level function bodies, and struct-method bodies, including their nested expressions.
    /// Answers are deterministic for fixed snapshot inputs and emit no diagnostics.
    ///
    /// # Panics
    ///
    /// An existing site's type and its reachable handles must be valid for the provider's arena;
    /// arena-backed derivation may panic if they are out of bounds.
    fn place_capability(&self, hir_id: HirId, kind: PlaceCapabilityKind) -> PlaceCapabilityAnswer;
}

/// Read-only signature, capture, effect, provenance, and visibility queries for functions.
///
/// Function and parameter identities must use the same definition namespace as the provider's
/// HIR and side tables. Missing authority is a rejection, not an empty successful summary.
pub trait FunctionCapabilityQueries {
    /// Query a function or struct method by its existing [`DefId`].
    ///
    /// The derived provider requires a durable provenance row for returned-borrow provenance and
    /// required region relationships. Other kinds require a function-fact row; parameter access
    /// additionally needs a HIR declaration, and visibility needs an attached tier. Missing rows
    /// reject with [`CapabilityReason::MissingFact`]. Proven parameter lists follow declaration
    /// order; capture lists retain function-fact order. An empty proven list means no entries in
    /// that authority. Answers are deterministic for fixed inputs and emit no diagnostics.
    ///
    /// # Panics
    ///
    /// Parameter-access derivation may panic if a declaration contains out-of-bounds type handles.
    fn function_capability(
        &self,
        def_id: DefId,
        kind: FunctionCapabilityKind,
    ) -> FunctionCapabilityAnswer;
}

/// Combined read-only interface requiring all four capability query families.
///
/// Blanket-implemented for every sized provider implementing the four component traits; adds no
/// methods, storage, or stronger proof than those traits provide.
pub trait CapabilityQueries:
    TypeCapabilityQueries + IndexCapabilityQueries + PlaceCapabilityQueries + FunctionCapabilityQueries
{
}

impl<T> CapabilityQueries for T where
    T: TypeCapabilityQueries
        + IndexCapabilityQueries
        + PlaceCapabilityQueries
        + FunctionCapabilityQueries
{
}

/// Compatibility marker for consumers naming the combined interface in the singular.
///
/// Blanket-implemented for every sized [`CapabilityQueries`] provider; it adds no query behavior.
pub trait CapabilityQuery: CapabilityQueries {}

impl<T> CapabilityQuery for T where T: CapabilityQueries {}

/// Query provider that fails every query closed.
///
/// A stand-in for consumers that hold no analyzed snapshot, and a baseline
/// for tests. Every answer is [`CapabilityAnswer::Rejected`] with
/// [`CapabilityReason::MissingFact`]. This is intentionally a value rather
/// than an optional provider: a caller cannot accidentally treat an absent
/// implementation as an affirmative or negative semantic result. IDs are ignored, so even an
/// out-of-range handle returns the same rejection without an arena lookup or panic.
/// [`DerivedCapabilityQueries`] is the implementation that answers from real authorities.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct FailClosedCapabilityQueries;

impl TypeCapabilityQueries for FailClosedCapabilityQueries {
    fn type_capability(&self, _type_id: TypeId, _kind: TypeCapabilityKind) -> TypeCapabilityAnswer {
        CapabilityAnswer::Rejected(CapabilityReason::MissingFact)
    }
}

impl IndexCapabilityQueries for FailClosedCapabilityQueries {
    fn index_capability(
        &self,
        _index_id: IndexId,
        _kind: IndexCapabilityKind,
    ) -> IndexCapabilityAnswer {
        CapabilityAnswer::Rejected(CapabilityReason::MissingFact)
    }
}

impl PlaceCapabilityQueries for FailClosedCapabilityQueries {
    fn place_capability(
        &self,
        _hir_id: HirId,
        _kind: PlaceCapabilityKind,
    ) -> PlaceCapabilityAnswer {
        CapabilityAnswer::Rejected(CapabilityReason::MissingFact)
    }
}

impl FunctionCapabilityQueries for FailClosedCapabilityQueries {
    fn function_capability(
        &self,
        _def_id: DefId,
        _kind: FunctionCapabilityKind,
    ) -> FunctionCapabilityAnswer {
        CapabilityAnswer::Rejected(CapabilityReason::MissingFact)
    }
}

/// Durable source-ordered use location for one local borrow binding.
///
/// The region reducer selects `BorrowRegion::last_use`, the last recorded use in source order,
/// not a control-flow frontier or a promise that execution ends this borrow there. Only the
/// reduced binding and HIR identities cross the artifact boundary; CFG locations stay transient.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct LastUseFact {
    /// Borrow binding in the accompanying HIR's definition namespace, not the source storage root.
    pub borrower: DefId,
    /// Selected use expression in the accompanying HIR's node namespace.
    pub site: HirId,
}

/// Durable per-function reduction of transient borrow-region facts.
///
/// [`crate::passes::borrow_region::reduce`] produces rows for top-level functions and struct
/// methods with bodies, excluding the entry and independent closure rows. The driver carries
/// these with analyzed HIR and maps them to the artifact's wire provenance table. Identities are
/// snapshot-local, not made globally stable by serialization. Public fields and deserialization
/// do not validate provenance or prove return-path completeness.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FunctionProvenanceSummary {
    /// Function or method definition in the accompanying HIR module.
    pub function: DefId,
    /// Root of the borrow returned by the function, when established by reduction.
    ///
    /// `ReturnedBorrowProvenance::None` is the reducer's no-recorded-borrow result, including
    /// non-borrow return types and bodies with no explicit value returns. It is not a missing row.
    pub returned_borrow: ReturnedBorrowProvenance,
    /// Relationships required by the recorded returned-borrow roots.
    ///
    /// The reducer sorts by `(from, to)` definition IDs and deduplicates. Empty means it recorded
    /// no such relationships, not that every possible lifetime property was checked.
    pub required_regions: Vec<RegionRelationship>,
    /// Selected source-ordered local-borrow uses, in region collection order.
    ///
    /// Empty can mean no local regions with usable use locations, or no supplied region facts.
    /// Several storage roots may produce entries for the same borrower. Place liveness queries
    /// currently consult access events rather than these durable locations.
    pub last_uses: Vec<LastUseFact>,
}

/// Owned provenance rows accompanying one analyzed HIR snapshot.
///
/// The region reducer supplies one row per body-bearing top-level function or struct method.
/// This container does not enforce uniqueness, row completeness, or identity coherence. Its
/// default is an empty table: function provenance queries then reject missing rows, rather than
/// proving that every function has no returned borrow.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FunctionProvenanceTable {
    rows: Vec<FunctionProvenanceSummary>,
}

impl FunctionProvenanceTable {
    /// Take ownership of already-reduced rows without sorting or validation.
    ///
    /// Callers should supply distinct function keys from the same snapshot. Empty input is valid;
    /// duplicate keys are retained and [`Self::get`] returns the first matching row.
    #[must_use]
    pub fn from_rows(rows: Vec<FunctionProvenanceSummary>) -> Self {
        Self { rows }
    }

    /// Borrow the first row for `function`, using a linear scan in construction order.
    ///
    /// `None` means no row was supplied for this definition, including declarations without
    /// bodies under the standard reducer. It is not a no-borrow proof; unknown IDs do not panic.
    #[must_use]
    pub fn get(&self, function: DefId) -> Option<&FunctionProvenanceSummary> {
        self.rows.iter().find(|row| row.function == function)
    }

    /// Borrow every supplied row in construction order, including duplicates.
    ///
    /// An empty table yields no rows; iteration neither sorts nor derives missing summaries.
    pub fn iter(&self) -> impl Iterator<Item = &FunctionProvenanceSummary> {
        self.rows.iter()
    }

    /// Whether no rows were supplied; this does not establish that the HIR has no functions.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// Clone a function's provenance summary for a synthesized copy, remapping last-use sites.
    ///
    /// Does nothing if `from` has no row or `to` already has a row.
    pub fn clone_function_row(
        &mut self,
        from: DefId,
        to: DefId,
        expr_id_map: &handroll::FxHashMap<HirId, HirId>,
    ) {
        if self.get(to).is_some() {
            return;
        }
        let Some(mut row) = self.get(from).cloned() else {
            return;
        };
        row.function = to;
        for last_use in &mut row.last_uses {
            if let Some(&mapped) = expr_id_map.get(&last_use.site) {
                last_use.site = mapped;
            }
        }
        self.rows.push(row);
    }
}

/// Compatibility alias for the target-neutral type proof payload; adds no validation.
pub type TypeProof = TypeCapabilityProof;
/// Compatibility alias for the target-neutral place proof payload; adds no validation.
pub type PlaceProof = PlaceCapabilityProof;
/// Compatibility alias for the target-neutral function-boundary proof payload.
pub type FunctionProof = FunctionCapabilityProof;
/// Compatibility alias for the target-neutral solved-index proof payload.
pub type IndexProof = IndexCapabilityProof;
/// Compatibility alias for a type-ID-keyed summary owned by `radix-types::capability`.
pub type TypeSummary = TypeCapabilitySummary;
/// Compatibility alias for an index-ID-keyed summary owned by `radix-types::capability`.
pub type IndexSummary = IndexCapabilitySummary;
/// Compatibility alias for a definition-ID-keyed summary owned by `radix-types::capability`.
pub type FunctionSummary = FunctionCapabilitySummary;

// ── Derived queries ─────────────────────────────────────────

/// Structural predicate being proved for one type.
///
/// Each law keeps `copy`, trivial copy, general duplication, strict equality,
/// reflexive equality, and ordering distinct; two laws may agree on a type
/// today without ever collapsing into one kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TypeLaw {
    /// An owning destination can receive the value.
    Transfer,
    /// Explicit duplicate-then-own acquisition is admitted.
    ExplicitDuplicate,
    /// Duplication has trivial (bitwise) semantics.
    TrivialDuplicate,
    /// Strict same-type equality is admitted.
    StrictEquality,
    /// Strict equality is reflexive for every value.
    ReflexiveEquality,
    /// Hash values consistently with strict, reflexive equality.
    CanonicalHash,
    /// The language ordering law is admitted.
    Ordering,
}

/// Read-only derived capability queries over one coherent analysis snapshot.
///
/// Borrows the type/index arena, HIR declarations, [`AccessFactTable`], [`FunctionFactTable`],
/// and any attached region/provenance tables. Visibility tiers are collected into an owned map.
/// Additional owned state consists of memoized answers and lazy HIR indexes, not new semantic
/// authorities. Queries allocate cache entries but do not mutate the borrowed snapshot.
///
/// Type-law walks classify visited errors, inference holes, unconstrained type parameters, and
/// nominal/alias recursion before using those nodes. Solved-index queries reject observable
/// inference and unspecified indices. These checks are query-specific: an effect or visibility
/// answer does not recursively validate a function body, and ordinary type laws do not inspect
/// every indexed dimension. Unsupported shapes return a classified rejection, never a guessed
/// proof. Imported nominals without a matching HIR declaration cannot prove field-derived laws.
///
/// All handles must belong to these inputs; bounds checks may panic and numeric identity alone
/// cannot establish snapshot coherence. Index-expression edges must be acyclic. Complete builder
/// configuration before the first query: replacing visibility or provenance does not clear
/// existing memo entries. Construct a fresh provider to query changed authorities.
pub struct DerivedCapabilityQueries<'a> {
    types: &'a radix_types::TypeTable,
    hir: &'a HirModule,
    access_facts: &'a AccessFactTable,
    function_facts: &'a FunctionFactTable,
    regions: Option<&'a RegionFacts>,
    provenance: Option<&'a FunctionProvenanceTable>,
    visibility: FxHashMap<DefId, VisibilityTier>,
    memo: RefCell<QueryMemo<'a>>,
}

/// Cached derivations and HIR indexes for fixed constructor/builder inputs.
///
/// Answer maps cache both proofs and rejections. `None` in a lookup-index slot means not built;
/// `Some(empty)` means indexing completed but found no relevant declarations or sites. The single
/// index capability needs only an `IndexId` cache key. No cache entry is serialized.
#[derive(Default)]
struct QueryMemo<'a> {
    type_answers: FxHashMap<(TypeId, TypeCapabilityKind), TypeCapabilityAnswer>,
    index_answers: FxHashMap<IndexId, IndexCapabilityAnswer>,
    place_answers: FxHashMap<(HirId, PlaceCapabilityKind), PlaceCapabilityAnswer>,
    function_answers: FxHashMap<(DefId, FunctionCapabilityKind), FunctionCapabilityAnswer>,
    sites: Option<FxHashMap<HirId, PlaceSite>>,
    nominal: Option<FxHashMap<DefId, NominalDecl<'a>>>,
    functions: Option<FxHashMap<DefId, &'a HirFunction>>,
}

/// One nominal declaration borrowed from HIR: a struct or an enum.
#[derive(Clone, Copy)]
enum NominalDecl<'a> {
    Struct(&'a HirStruct),
    Enum(&'a HirEnum),
}

impl<'a> DerivedCapabilityQueries<'a> {
    /// Borrow the four required inputs from the same analyzed HIR snapshot.
    ///
    /// Does not walk HIR or verify cross-table coherence. All reachable type/index handles must
    /// be valid and index edges acyclic. Region facts and provenance start absent; the visibility
    /// map and all caches start empty. Queries needing an unattached optional authority reject
    /// with [`CapabilityReason::MissingFact`]. Configure builders before making any query.
    #[must_use]
    pub fn new(
        types: &'a radix_types::TypeTable,
        hir: &'a HirModule,
        access_facts: &'a AccessFactTable,
        function_facts: &'a FunctionFactTable,
    ) -> Self {
        Self {
            types,
            hir,
            access_facts,
            function_facts,
            regions: None,
            provenance: None,
            visibility: FxHashMap::default(),
            memo: RefCell::new(QueryMemo::default()),
        }
    }

    /// Borrow required inputs and durable provenance from one analyzed application.
    ///
    /// Unlike [`Self::new`], attaches the application's provenance table automatically, including
    /// an empty table if that is what the application carries. Region facts and visibility tiers
    /// remain unattached. Does not rerun analysis, qualify a target, or populate caches.
    #[must_use]
    pub fn from_application(app: &'a crate::AnalyzedApplication) -> Self {
        Self::new(
            app.types(),
            app.hir(),
            app.access_facts(),
            app.function_facts(),
        )
        .with_provenance(app.provenance())
    }

    /// Attach region facts produced from the same snapshot's access facts.
    ///
    /// No derivation in this file reads them today — the reduced provenance
    /// table is the sole authority for the region-backed rows — so this
    /// builder records that the snapshot carries them and makes
    /// [`Self::has_regions`] answer true.
    #[must_use]
    pub fn with_regions(mut self, regions: &'a RegionFacts) -> Self {
        self.regions = Some(regions);
        self
    }

    /// Collect settled visibility tiers in the accompanying HIR's definition namespace.
    ///
    /// Replaces the owned map; later entries win for duplicate IDs and empty input clears it.
    /// Exported-visibility queries also require a function-fact row. Missing tiers reject with
    /// [`CapabilityReason::MissingFact`]. Configure this before querying: cached answers are not
    /// invalidated when the map is replaced.
    #[must_use]
    pub fn with_visibility(
        mut self,
        tiers: impl IntoIterator<Item = (DefId, VisibilityTier)>,
    ) -> Self {
        self.visibility = tiers.into_iter().collect();
        self
    }

    /// Borrow durable provenance summaries from the same HIR snapshot.
    ///
    /// Returned-borrow and required-region queries use only this table, not attached live regions
    /// or the function-fact table. An absent table or missing function row rejects with
    /// [`CapabilityReason::MissingFact`]; a present row can legitimately carry empty relationships
    /// or `ReturnedBorrowProvenance::None`. Configure this before querying, because replacing the
    /// table does not invalidate cached answers.
    #[must_use]
    pub fn with_provenance(mut self, provenance: &'a FunctionProvenanceTable) -> Self {
        self.provenance = Some(provenance);
        self
    }

    /// Whether region facts were attached to this query layer.
    ///
    /// Presence only: see the note on [`Self::with_regions`] for what the
    /// attached facts are currently used for.
    #[must_use]
    pub fn has_regions(&self) -> bool {
        self.regions.is_some()
    }

    // ── classification helpers ───────────────────────────────────────────

    /// Terminal failure at this node, or `None` when traversal may continue.
    ///
    /// `visiting` is the active alias/nominal path, not a global seen set: repeated siblings are
    /// allowed, but re-entering an active type rejects unsupported recursion. This check does not
    /// inspect children or indexed dimensions; callers decide which ones their query needs.
    fn classification_failure(&self, ty: TypeId, visiting: &[TypeId]) -> Option<CapabilityReason> {
        if visiting.contains(&ty) {
            return Some(CapabilityReason::UnsupportedRecursion);
        }
        match self.types.get(ty) {
            Type::Error => Some(CapabilityReason::Error),
            Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } => {
                Some(CapabilityReason::UnresolvedInference)
            }
            Type::Param(_) => Some(CapabilityReason::UnconstrainedGeneric),
            _ => None,
        }
    }

    /// Direct structural child types in deterministic traversal order, excluding nominal fields.
    ///
    /// Function children are parameters, normal result, then alternate result when present;
    /// applied types include the base and type arguments but not size arguments. Records sort by
    /// numeric type ID because their field map has no stable iteration order. An empty vector
    /// means this helper exposes no children, not that the type has no indexed components.
    fn child_types(&self, ty: TypeId) -> Vec<TypeId> {
        match self.types.get(ty) {
            Type::Array(t)
            | Type::Queue(t)
            | Type::Stack(t)
            | Type::Set(t)
            | Type::Promise(t)
            | Type::Cursor(t)
            | Type::Atomic(t)
            | Type::Range(t, _)
            | Type::Option(t)
            | Type::Alias(_, t)
            | Type::Ref(_, t) => vec![*t],
            Type::BoundedArray { element, .. }
            | Type::RangedArray { element, .. }
            | Type::BoundedQueue { element, .. }
            | Type::BoundedStack { element, .. } => vec![*element],
            Type::Map(k, v) | Type::PromiseFailable(k, v) | Type::AsyncCursor(k, v) => {
                vec![*k, *v]
            }
            Type::Tensor(t, _) | Type::Vector(t, _) | Type::Matrix(t, _) | Type::Sparse(t, _) => {
                vec![*t]
            }
            Type::Record(fields) => {
                let mut rows: Vec<_> = fields.values().copied().collect();
                rows.sort_unstable_by_key(|id| id.0);
                rows
            }
            Type::Union(members) | Type::Tuple(members) | Type::Intersection(members) => {
                members.clone()
            }
            Type::Func(sig) => {
                let mut out: Vec<TypeId> = sig.params.iter().map(|p| p.ty).collect();
                out.push(sig.ret);
                out.extend(sig.err);
                out
            }
            Type::Applied(base, args) => {
                let mut out = vec![*base];
                out.extend(args.iter().filter_map(|arg| match arg {
                    AppliedArg::Type(t) => Some(*t),
                    AppliedArg::Size(_) | AppliedArg::Policy(_) => None,
                }));
                out
            }
            _ => Vec::new(),
        }
    }

    /// Walk a whole type (including nominal fields) proving only that it is
    /// free of error, unresolved inference, unconstrained generics, and
    /// unsupported recursion.
    fn classify_only(
        &self,
        ty: TypeId,
        visiting: &mut Vec<TypeId>,
    ) -> Result<(), CapabilityReason> {
        if let Some(reason) = self.classification_failure(ty, visiting) {
            return Err(reason);
        }
        match self.types.get(ty) {
            Type::Alias(_, inner) => {
                visiting.push(ty);
                let result = self.classify_only(*inner, visiting);
                visiting.pop();
                result
            }
            Type::Struct(_) | Type::Enum(_) => {
                visiting.push(ty);
                let result = self
                    .nominal_field_types(ty)
                    .and_then(|fields| self.classify_fields(&fields, visiting));
                visiting.pop();
                result
            }
            _ => {
                for child in self.child_types(ty) {
                    self.classify_only(child, visiting)?;
                }
                Ok(())
            }
        }
    }

    /// Reject the first unclassifiable field in the supplied order.
    ///
    /// A supported negative law on another field must not hide an unresolved or missing field.
    fn classify_fields(
        &self,
        fields: &[TypeId],
        visiting: &mut Vec<TypeId>,
    ) -> Result<(), CapabilityReason> {
        // First failure wins: a field that cannot be classified settles the
        // whole walk, so later fields cannot mask it.
        for field in fields {
            self.classify_only(*field, visiting)?;
        }
        Ok(())
    }

    // ── nominal declarations ─────────────────────────────────────────────

    /// Look up one nominal declaration in the HIR module, indexing every
    /// struct and enum item on first use.
    ///
    /// An imported nominal with no local declaration is absent, which `nominal_field_types`
    /// reports as a missing fact rather than as an empty field list.
    fn nominal_decl(&self, def_id: DefId) -> Option<NominalDecl<'a>> {
        let mut memo = self.memo.borrow_mut();
        if memo.nominal.is_none() {
            let mut map = FxHashMap::default();
            for item in &self.hir.items {
                match &item.kind {
                    HirItemKind::Struct(strukt) => {
                        map.insert(item.def_id, NominalDecl::Struct(strukt));
                    }
                    HirItemKind::Enum(enumeratio) => {
                        map.insert(item.def_id, NominalDecl::Enum(enumeratio));
                    }
                    _ => {}
                }
            }
            memo.nominal = Some(map);
        }
        memo.nominal.as_ref()?.get(&def_id).copied()
    }

    /// Field types of one nominal declaration.
    ///
    /// A missing declaration (imported nominal) is
    /// [`CapabilityReason::MissingFact`]. Nominal recursion is caught by the
    /// caller's type-identity walk, which pushes the nominal `TypeId` before
    /// descending into these fields.
    fn nominal_field_types(&self, ty: TypeId) -> Result<Vec<TypeId>, CapabilityReason> {
        let def = match self.types.get(ty) {
            Type::Struct(def) | Type::Enum(def) => *def,
            _ => return Ok(Vec::new()),
        };
        match self.nominal_decl(def) {
            Some(NominalDecl::Struct(strukt)) => Ok(strukt.fields.iter().map(|f| f.ty).collect()),
            Some(NominalDecl::Enum(enumeratio)) => {
                let mut fields: Vec<TypeId> =
                    enumeratio.commune_fields.iter().map(|f| f.ty).collect();
                for variant in &enumeratio.variants {
                    fields.extend(variant.fields.iter().map(|f| f.ty));
                }
                Ok(fields)
            }
            None => Err(CapabilityReason::MissingFact),
        }
    }

    // ── type laws ────────────────────────────────────────────────────────

    /// The query's primitive law table, independent of a backend's representation choices.
    ///
    /// Bare floats admit strict equality but not universal reflexivity because of NaN, and are
    /// not canonical hash keys. Ordering is restricted to numeric and instant primitives; the
    /// table does not infer it from a host string or character comparison.
    fn primitive_law(prim: Primitive, law: TypeLaw) -> bool {
        match law {
            TypeLaw::Transfer | TypeLaw::ExplicitDuplicate => true,
            TypeLaw::TrivialDuplicate => matches!(
                prim,
                Primitive::Int
                    | Primitive::Float
                    | Primitive::Bool
                    | Primitive::Instant
                    | Primitive::None
            ),
            TypeLaw::StrictEquality => matches!(
                prim,
                Primitive::Int
                    | Primitive::Float
                    | Primitive::Bool
                    | Primitive::Ascii
                    | Primitive::String
                    | Primitive::Instant
                    | Primitive::None
            ),
            // Floating equality is not reflexive for every value (NaN), so a
            // bare `fractus` never proves reflexivity.
            TypeLaw::ReflexiveEquality => matches!(
                prim,
                Primitive::Int
                    | Primitive::Bool
                    | Primitive::Ascii
                    | Primitive::String
                    | Primitive::Instant
                    | Primitive::None
            ),
            // Canonical hash keys admit only non-floating values; the
            // hashability walk also recurses through tuple/genus fields.
            TypeLaw::CanonicalHash => matches!(
                prim,
                Primitive::Int
                    | Primitive::Bool
                    | Primitive::Ascii
                    | Primitive::String
                    | Primitive::Instant
                    | Primitive::None
            ),
            TypeLaw::Ordering => {
                matches!(prim, Primitive::Int | Primitive::Float | Primitive::Instant)
            }
        }
    }

    /// Laws for an already-valid sized numeric type.
    ///
    /// Float widths reject canonical hashing and universal reflexivity. Non-floating unbounded
    /// numerics reject trivial duplication because their heap-backed value needs an explicit
    /// duplicate. This helper does not validate whether a primitive/width pairing is legal.
    fn sized_numeric_law(prim: Primitive, width: NumericWidth, law: TypeLaw) -> bool {
        if matches!(law, TypeLaw::CanonicalHash) {
            return prim != Primitive::Float;
        }
        match prim {
            Primitive::Float => !matches!(law, TypeLaw::ReflexiveEquality),
            // Heap-backed unbounded numerics need explicit duplication; no bitwise-copy proof.
            _ => !(width.is_unbounded() && matches!(law, TypeLaw::TrivialDuplicate)),
        }
    }

    /// Derive one structural law, classifying each visited type before using it.
    ///
    /// `Ok(false)` means this shape does not admit the law and becomes
    /// [`CapabilityReason::UnsupportedRepresentation`] at the query boundary. `Err` preserves a
    /// classification or missing-declaration reason. The walk continues across siblings after a
    /// negative law so a later unclassifiable member can still reject with its specific reason.
    /// Aliases and nominal field descent maintain the active recursion path.
    ///
    /// Collection equality follows element laws; other container laws and function signatures
    /// classify children without assuming the child law is the container law. Applied types
    /// cannot prove a law because this walk does not substitute their generic arguments.
    /// Indexed dimensions are not solved by this operation.
    fn type_law(
        &self,
        ty: TypeId,
        law: TypeLaw,
        visiting: &mut Vec<TypeId>,
    ) -> Result<bool, CapabilityReason> {
        if let Some(reason) = self.classification_failure(ty, visiting) {
            return Err(reason);
        }
        match self.types.get(ty) {
            Type::Alias(_, inner) => {
                visiting.push(ty);
                let result = self.type_law(*inner, law, visiting);
                visiting.pop();
                result
            }
            Type::Ref(mutability, inner) => match (law, mutability.access_marker()) {
                (
                    TypeLaw::Transfer | TypeLaw::ExplicitDuplicate,
                    AccessMarker::Own | AccessMarker::Copy,
                ) => self.type_law(*inner, law, visiting),
                // Duplicating a shared borrow copies the view itself; the
                // pointee's own duplication law is not consulted, but its
                // classification failures still propagate.
                (TypeLaw::TrivialDuplicate, AccessMarker::Ref) => {
                    self.classify_only(*inner, visiting)?;
                    Ok(true)
                }
                // Transfers and acquisitions that cannot take ownership, and
                // duplications of any view other than a shared borrow, still
                // propagate classification failures from the pointee.
                (TypeLaw::Transfer | TypeLaw::ExplicitDuplicate | TypeLaw::TrivialDuplicate, _) => {
                    self.classify_only(*inner, visiting)?;
                    Ok(false)
                }
                (_, _) => self.type_law(*inner, law, visiting),
            },
            Type::Primitive(prim) => Ok(Self::primitive_law(*prim, law)),
            Type::SizedNumeric(prim, width) => Ok(Self::sized_numeric_law(*prim, *width, law)),
            Type::ModularWord(_) | Type::SaturatingWord(_) | Type::SizedInstant(_) => Ok(true),
            // A policy-float cell carries the laws of the bare float of its
            // width: it evaluates as that float.
            Type::PolicyFloat(_, width) => {
                Ok(Self::sized_numeric_law(Primitive::Float, *width, law))
            }
            Type::Option(inner) => {
                Ok(self.type_law(*inner, law, visiting)? && !matches!(law, TypeLaw::Ordering))
            }
            Type::Tuple(members) | Type::Union(members) | Type::Intersection(members) => {
                let mut holds = true;
                for &member in members {
                    if !self.type_law(member, law, visiting)? {
                        holds = false;
                    }
                }
                Ok(holds && !matches!(law, TypeLaw::Ordering))
            }
            Type::Struct(_) | Type::Enum(_) => {
                visiting.push(ty);
                let result = self.nominal_field_types(ty).and_then(|fields| {
                    let mut holds = true;
                    for field in &fields {
                        if !self.type_law(*field, law, visiting)? {
                            holds = false;
                        }
                    }
                    Ok(holds)
                });
                visiting.pop();
                result
            }
            // Collection equality follows its elements; other laws retain the
            // existing conservative classification below.
            Type::Array(inner)
            | Type::BoundedArray { element: inner, .. }
            | Type::RangedArray { element: inner, .. }
            | Type::Queue(inner)
            | Type::BoundedQueue { element: inner, .. }
            | Type::Stack(inner)
            | Type::BoundedStack { element: inner, .. }
                if matches!(law, TypeLaw::StrictEquality | TypeLaw::ReflexiveEquality) =>
            {
                self.type_law(*inner, law, visiting)
            }
            Type::Map(key, value) | Type::Ledger(key, value)
                if matches!(law, TypeLaw::StrictEquality | TypeLaw::ReflexiveEquality) =>
            {
                let key_holds = self.type_law(*key, law, visiting)?;
                let value_holds = self.type_law(*value, law, visiting)?;
                Ok(key_holds && value_holds)
            }
            Type::Interface(_) => Ok(matches!(
                law,
                TypeLaw::Transfer | TypeLaw::ExplicitDuplicate
            )),
            Type::Func(_) => {
                for child in self.child_types(ty) {
                    self.classify_only(child, visiting)?;
                }
                Ok(matches!(
                    law,
                    TypeLaw::Transfer | TypeLaw::ExplicitDuplicate
                ))
            }
            Type::Applied(_, _) => {
                for child in self.child_types(ty) {
                    self.classify_only(child, visiting)?;
                }
                // Generic application substitution is not reconstructed here;
                // an applied nominal cannot prove structural laws.
                Ok(false)
            }
            // Collections, buffers, streams, and cells: element types are
            // classified for failure reasons, but container-shape laws
            // (trivial copy, equality, ordering) are not settled for them.
            _ => {
                for child in self.child_types(ty) {
                    self.classify_only(child, visiting)?;
                }
                Ok(matches!(
                    law,
                    TypeLaw::Transfer | TypeLaw::ExplicitDuplicate
                ))
            }
        }
    }

    // ── index solving ────────────────────────────────────────────────────

    /// Check whether an index expression has no unresolved observable leaves.
    ///
    /// Literals, parameters, and runtime terms are accepted; solved does not mean constant.
    /// Affine and division terms first reject arithmetic evaluation errors, then check their
    /// operands. An evaluator result of `Ok(None)` is accepted if the operand check succeeds,
    /// so symbolic arithmetic can remain. Evaluation errors map to unsupported representation;
    /// inference and unspecified leaves retain their own classified reasons. Tuple dimensions
    /// are checked in stored order, stopping at the first failure. Edges must be acyclic.
    fn index_solved(&self, index_id: IndexId) -> Result<(), CapabilityReason> {
        match self.types.get_index(index_id) {
            IndexExpr::Literal(_)
            | IndexExpr::Param(_)
            | IndexExpr::Runtime(_)
            | IndexExpr::LengthRange { .. } => Ok(()),
            IndexExpr::Affine { base, .. } | IndexExpr::Scale { base, .. } => {
                if radix_types::evaluate_index_dimension(index_id, self.types).is_err() {
                    return Err(CapabilityReason::UnsupportedRepresentation);
                }
                self.index_solved(*base)
            }
            IndexExpr::Divide { numerator, .. } => {
                if radix_types::evaluate_index_dimension(index_id, self.types).is_err() {
                    return Err(CapabilityReason::UnsupportedRepresentation);
                }
                self.index_solved(*numerator)
            }
            IndexExpr::Add { lhs, rhs } | IndexExpr::Subtract { lhs, rhs } => {
                if radix_types::evaluate_index_dimension(index_id, self.types).is_err() {
                    return Err(CapabilityReason::UnsupportedRepresentation);
                }
                self.index_solved(*lhs)?;
                self.index_solved(*rhs)
            }
            IndexExpr::Infer(_) => Err(CapabilityReason::UnresolvedInference),
            IndexExpr::Unspecified => Err(CapabilityReason::UnspecifiedObservableIndex),
            IndexExpr::Tuple(dims) => {
                for dim in dims {
                    self.index_solved(*dim)?;
                }
                Ok(())
            }
        }
    }

    // ── solved indexed identity ──────────────────────────────────────────

    /// Merge one solved component into a summary slot using structural index equality.
    ///
    /// `None` accepts the first ID; an equal repeated term retains that ID. Distinct terms reject
    /// because this summary has only one width/capacity slot. Equality is structural, not general
    /// arithmetic equivalence, so this does not normalize equivalent symbolic expressions.
    fn merge_optional_index(
        &self,
        slot: &mut Option<IndexId>,
        candidate: IndexId,
    ) -> Result<(), CapabilityReason> {
        match *slot {
            None => {
                *slot = Some(candidate);
                Ok(())
            }
            Some(existing) if self.types.index_equals(existing, candidate) => Ok(()),
            // Two distinct observable values for one component cannot be
            // represented by the summary; fail closed instead of dropping one.
            Some(_) => Err(CapabilityReason::UnsupportedRepresentation),
        }
    }

    /// Append a solved shape's dimensions in stored order, without deriving a rank term.
    ///
    /// A tuple contributes each member to both `dimensions` and `tuple_order`; a scalar shape
    /// contributes only one dimension. This preserves order rather than sorting or deduplicating.
    fn record_shape(
        &self,
        shape: IndexId,
        identity: &mut SolvedIndexedIdentity,
    ) -> Result<(), CapabilityReason> {
        self.index_solved(shape)?;
        if let IndexExpr::Tuple(dims) = self.types.get_index(shape) {
            for dim in dims {
                identity.dimensions.push(*dim);
                identity.tuple_order.push(*dim);
            }
        } else {
            identity.dimensions.push(shape);
        }
        Ok(())
    }

    /// Accumulate the indexed components handled by this query into a caller-owned summary.
    ///
    /// Width/capacity slots merge structurally equal terms and reject conflicts. Shape dimensions
    /// and applied size arguments append in traversal order; applied type arguments recurse,
    /// but the applied base is not traversed in this branch. Nominal fields use the same active
    /// recursion guard as type laws. The first failing component aborts; the caller discards the
    /// partial summary. `rank` remains `None` because no branch assigns it here.
    fn solved_identity(
        &self,
        ty: TypeId,
        visiting: &mut Vec<TypeId>,
        identity: &mut SolvedIndexedIdentity,
    ) -> Result<(), CapabilityReason> {
        if let Some(reason) = self.classification_failure(ty, visiting) {
            return Err(reason);
        }
        match self.types.get(ty) {
            Type::Alias(_, inner) | Type::Ref(_, inner) => {
                visiting.push(ty);
                let result = self.solved_identity(*inner, visiting, identity);
                visiting.pop();
                result
            }
            Type::Vector(_, width) => {
                self.index_solved(*width)?;
                self.merge_optional_index(&mut identity.width, *width)?;
                self.child_identity(ty, visiting, identity)
            }
            Type::BoundedArray { capacity, .. }
            | Type::BoundedQueue { capacity, .. }
            | Type::BoundedStack { capacity, .. } => {
                self.index_solved(*capacity)?;
                self.merge_optional_index(&mut identity.capacity, *capacity)?;
                self.child_identity(ty, visiting, identity)
            }
            Type::BoundedString { capacity }
            | Type::BoundedAscii { capacity }
            | Type::BoundedBytes { capacity } => {
                self.index_solved(*capacity)?;
                self.merge_optional_index(&mut identity.capacity, *capacity)?;
                Ok(())
            }
            Type::Tensor(_, shape) | Type::Matrix(_, shape) | Type::Sparse(_, shape) => {
                self.record_shape(*shape, identity)?;
                self.child_identity(ty, visiting, identity)
            }
            Type::Applied(_, args) => {
                for arg in args {
                    match arg {
                        AppliedArg::Size(size) => {
                            self.index_solved(*size)?;
                            identity.size_arguments.push(*size);
                        }
                        AppliedArg::Type(inner) => {
                            self.solved_identity(*inner, visiting, identity)?;
                        }
                        AppliedArg::Policy(_) => {}
                    }
                }
                Ok(())
            }
            Type::Struct(_) | Type::Enum(_) => {
                visiting.push(ty);
                let result = self.nominal_field_types(ty).and_then(|fields| {
                    for field in fields {
                        self.solved_identity(field, visiting, identity)?;
                    }
                    Ok(())
                });
                visiting.pop();
                result
            }
            _ => self.child_identity(ty, visiting, identity),
        }
    }

    /// Recurse `solved_identity` through the structural children exposed by `child_types`.
    fn child_identity(
        &self,
        ty: TypeId,
        visiting: &mut Vec<TypeId>,
        identity: &mut SolvedIndexedIdentity,
    ) -> Result<(), CapabilityReason> {
        for child in self.child_types(ty) {
            self.solved_identity(child, visiting, identity)?;
        }
        Ok(())
    }

    // ── derivation entry points ──────────────────────────────────────────

    /// Dispatch a type query to either its structural law or indexed-component collector.
    ///
    /// Root classification happens first; deeper failures are discovered by the selected walk.
    /// An indexed proof may have no components for a non-indexed type. Its optional slots start
    /// `None` and lists start empty, so omitted components are not synthesized or inferred.
    fn derive_type(&self, ty: TypeId, kind: TypeCapabilityKind) -> TypeCapabilityAnswer {
        // Reject a terminal root failure before selecting a law-specific traversal.
        if let Some(reason) = self.classification_failure(ty, &[]) {
            return CapabilityAnswer::Rejected(reason);
        }
        let law_proof = |law: TypeLaw, proof: TypeCapabilityProof| match self.type_law(
            ty,
            law,
            &mut Vec::new(),
        ) {
            Ok(true) => CapabilityAnswer::Proven(proof),
            Ok(false) => CapabilityAnswer::Rejected(CapabilityReason::UnsupportedRepresentation),
            Err(reason) => CapabilityAnswer::Rejected(reason),
        };
        match kind {
            TypeCapabilityKind::Transferable => {
                law_proof(TypeLaw::Transfer, TypeCapabilityProof::Transferable)
            }
            TypeCapabilityKind::ExplicitlyDuplicable => law_proof(
                TypeLaw::ExplicitDuplicate,
                TypeCapabilityProof::ExplicitlyDuplicable,
            ),
            TypeCapabilityKind::TriviallyDuplicable => law_proof(
                TypeLaw::TrivialDuplicate,
                TypeCapabilityProof::TriviallyDuplicable,
            ),
            TypeCapabilityKind::StrictEquality => {
                law_proof(TypeLaw::StrictEquality, TypeCapabilityProof::StrictlyEqual)
            }
            TypeCapabilityKind::ReflexiveEquality => law_proof(
                TypeLaw::ReflexiveEquality,
                TypeCapabilityProof::ReflexivelyEqual,
            ),
            TypeCapabilityKind::CanonicalHashEligibility => law_proof(
                TypeLaw::CanonicalHash,
                TypeCapabilityProof::CanonicalHashEligible,
            ),
            TypeCapabilityKind::Ordering => {
                law_proof(TypeLaw::Ordering, TypeCapabilityProof::Ordered)
            }
            TypeCapabilityKind::SolvedIndexedIdentity => {
                let mut identity = SolvedIndexedIdentity {
                    width: None,
                    capacity: None,
                    rank: None,
                    dimensions: Vec::new(),
                    tuple_order: Vec::new(),
                    size_arguments: Vec::new(),
                };
                match self.solved_identity(ty, &mut Vec::new(), &mut identity) {
                    Ok(()) => CapabilityAnswer::Proven(TypeCapabilityProof::SolvedIndexedIdentity(
                        identity,
                    )),
                    Err(reason) => CapabilityAnswer::Rejected(reason),
                }
            }
        }
    }

    /// Derive the single index capability: proven exactly when the index
    /// expression is solved.
    fn derive_index(&self, index_id: IndexId) -> IndexCapabilityAnswer {
        match self.index_solved(index_id) {
            Ok(()) => CapabilityAnswer::Proven(IndexCapabilityProof::Solved),
            Err(reason) => CapabilityAnswer::Rejected(reason),
        }
    }

    // ── place/value derivation ───────────────────────────────────────────

    /// Find an expression in entry, top-level function, or struct-method bodies.
    ///
    /// The first call indexes all such bodies, including nested expressions and closures, but
    /// not arbitrary item initializers. The visitor cannot retain expression borrows, so the
    /// index copies only the type, span, and optional source-binding ID needed for place queries.
    /// `None` means the requested identity was not found within this traversal.
    fn place_site(&self, hir_id: HirId) -> Option<PlaceSite> {
        let mut memo = self.memo.borrow_mut();
        if memo.sites.is_none() {
            let mut map = FxHashMap::default();
            let mut collector = PlaceSiteCollector { map: &mut map };
            if let Some(entry) = self.hir.entry.as_ref() {
                collector.visit_block(entry);
            }
            for item in &self.hir.items {
                match &item.kind {
                    HirItemKind::Function(function) => {
                        if let Some(body) = function.body.as_ref() {
                            collector.visit_block(body);
                        }
                    }
                    HirItemKind::Struct(strukt) => {
                        for method in &strukt.methods {
                            if let Some(body) = method.func.body.as_ref() {
                                collector.visit_block(body);
                            }
                        }
                    }
                    _ => {}
                }
            }
            memo.sites = Some(map);
        }
        memo.sites.as_ref()?.get(&hir_id).copied()
    }

    /// Derive a binding-use capability from access events and the site's access marker.
    ///
    /// An event naming this exact HIR site proves a move and reports dead liveness. Otherwise,
    /// an event ending before the site's span is treated as a prior kill for read/move checks.
    /// These are span/event tests, not CFG dominance or a region-liveness recomputation. A known
    /// type is classified first, but a missing type does not uniformly reject every kind.
    ///
    /// Write/mutable access requires a `mut` marker. Duplicate-then-own accepts `copy` directly
    /// or asks for trivial type duplication; it does not test prior kills. Liveness reports live
    /// when no death events exist, dead at an exact death site, and missing fact for events only
    /// elsewhere. Missing sites or non-path expressions cannot supply a source binding.
    fn derive_place(&self, hir_id: HirId, kind: PlaceCapabilityKind) -> PlaceCapabilityAnswer {
        use PlaceCapabilityProof as Proof;

        let Some(site) = self.place_site(hir_id) else {
            return CapabilityAnswer::Rejected(CapabilityReason::MissingFact);
        };
        if let Some(ty) = site.ty
            && let Err(reason) = self.classify_only(ty, &mut Vec::new())
        {
            return CapabilityAnswer::Rejected(reason);
        }
        // Place/value capability is keyed to a source-binding use; other
        // expression shapes have no binding to query.
        let Some(source) = site.source else {
            return CapabilityAnswer::Rejected(CapabilityReason::MissingFact);
        };
        let dead_events: Vec<_> = self.access_facts.dead_sources_of(source).collect();
        let dead_here = dead_events.iter().any(|fact| fact.site == Some(hir_id));
        let killed_before = dead_events
            .iter()
            .any(|fact| fact.site_span.end <= site.span.start);
        let marker = site.ty.and_then(|ty| self.types.peel_access_marker(ty).0);

        match kind {
            PlaceCapabilityKind::Readable => {
                if killed_before && !dead_here {
                    // The recorded kill makes readability unprovable here.
                    CapabilityAnswer::Rejected(CapabilityReason::MissingFact)
                } else {
                    CapabilityAnswer::Proven(Proof::Readable)
                }
            }
            PlaceCapabilityKind::Writable | PlaceCapabilityKind::Mutable => {
                if marker == Some(AccessMarker::Mut) {
                    let proof = match kind {
                        PlaceCapabilityKind::Writable => Proof::Writable,
                        _ => Proof::Mutable,
                    };
                    CapabilityAnswer::Proven(proof)
                } else {
                    CapabilityAnswer::Rejected(CapabilityReason::UnsupportedRepresentation)
                }
            }
            PlaceCapabilityKind::Movable => {
                if dead_here {
                    // The own-transfer event at this site proves the move.
                    CapabilityAnswer::Proven(Proof::Movable)
                } else if killed_before {
                    CapabilityAnswer::Rejected(CapabilityReason::MissingFact)
                } else if matches!(marker, Some(AccessMarker::Ref | AccessMarker::Mut)) {
                    CapabilityAnswer::Rejected(CapabilityReason::UnsupportedRepresentation)
                } else {
                    CapabilityAnswer::Proven(Proof::Movable)
                }
            }
            PlaceCapabilityKind::SharedBorrowable => {
                if matches!(
                    marker,
                    Some(AccessMarker::Mut | AccessMarker::Own | AccessMarker::Copy)
                ) {
                    CapabilityAnswer::Rejected(CapabilityReason::UnsupportedRepresentation)
                } else if killed_before {
                    CapabilityAnswer::Rejected(CapabilityReason::MissingFact)
                } else {
                    CapabilityAnswer::Proven(Proof::SharedBorrowable)
                }
            }
            PlaceCapabilityKind::MutablyBorrowable => {
                if marker == Some(AccessMarker::Mut) && !killed_before {
                    CapabilityAnswer::Proven(Proof::MutablyBorrowable)
                } else {
                    CapabilityAnswer::Rejected(CapabilityReason::UnsupportedRepresentation)
                }
            }
            PlaceCapabilityKind::DuplicateThenOwn => {
                if marker == Some(AccessMarker::Copy) {
                    CapabilityAnswer::Proven(Proof::DuplicateThenOwn)
                } else if let Some(ty) = site.ty {
                    match self.type_capability(ty, TypeCapabilityKind::TriviallyDuplicable) {
                        CapabilityAnswer::Proven(_) => {
                            CapabilityAnswer::Proven(Proof::DuplicateThenOwn)
                        }
                        CapabilityAnswer::Rejected(reason) => CapabilityAnswer::Rejected(reason),
                    }
                } else {
                    CapabilityAnswer::Rejected(CapabilityReason::MissingFact)
                }
            }
            PlaceCapabilityKind::LivenessAtUse => {
                if dead_here {
                    CapabilityAnswer::Proven(Proof::Liveness(Liveness::Dead))
                } else if dead_events.is_empty() {
                    // This event-only query treats absence of kills as live; it does not consult
                    // region facts or durable last-use locations.
                    CapabilityAnswer::Proven(Proof::Liveness(Liveness::Live))
                } else {
                    // A kill exists elsewhere (other path or scope end); this
                    // use's liveness is not provable from the event table.
                    CapabilityAnswer::Rejected(CapabilityReason::MissingFact)
                }
            }
        }
    }

    // ── function-boundary derivation ─────────────────────────────────────

    /// Find a top-level function or struct method, including declarations without bodies.
    ///
    /// The lazy index excludes independent closure definitions and the module entry. `None`
    /// means no such declaration is present, even if an imported function has a fact-table row.
    fn function_decl(&self, def_id: DefId) -> Option<&'a HirFunction> {
        let mut memo = self.memo.borrow_mut();
        if memo.functions.is_none() {
            let mut map = FxHashMap::default();
            for item in &self.hir.items {
                match &item.kind {
                    HirItemKind::Function(function) => {
                        map.insert(item.def_id, function.as_ref());
                    }
                    HirItemKind::Struct(strukt) => {
                        for method in &strukt.methods {
                            map.insert(method.def_id, &method.func);
                        }
                    }
                    _ => {}
                }
            }
            memo.functions = Some(map);
        }
        memo.functions.as_ref()?.get(&def_id).copied()
    }

    /// Select the existing authority for a function-boundary capability.
    ///
    /// Returned-borrow and required-region results copy or clone the durable provenance payload;
    /// they do not need a function-fact row. All other kinds first require function facts.
    /// Parameter access additionally classifies HIR parameter types and reads their modes in
    /// declaration order. Captures retain fact-table order and describe demands of nested
    /// closures, not an independently derived closure environment. Effects combine existing
    /// failure/async/generator flags; visibility additionally needs a supplied tier. No branch
    /// reruns analysis, verifies provenance, or treats a missing fact as an empty proven list.
    fn derive_function(
        &self,
        def_id: DefId,
        kind: FunctionCapabilityKind,
    ) -> FunctionCapabilityAnswer {
        use FunctionCapabilityProof as Proof;

        if kind == FunctionCapabilityKind::ReturnedBorrowProvenance
            || kind == FunctionCapabilityKind::RequiredRegionRelationships
        {
            // The durable provenance summary is the sole authority for the
            // region rows; live region facts are never re-derived here, and
            // a missing table stays MissingFact.
            let Some(table) = self.provenance else {
                return CapabilityAnswer::Rejected(CapabilityReason::MissingFact);
            };
            let Some(row) = table.get(def_id) else {
                return CapabilityAnswer::Rejected(CapabilityReason::MissingFact);
            };
            return match kind {
                FunctionCapabilityKind::ReturnedBorrowProvenance => {
                    CapabilityAnswer::Proven(Proof::ReturnedBorrow(row.returned_borrow.clone()))
                }
                _ => {
                    CapabilityAnswer::Proven(Proof::RequiredRegions(RequiredRegionRelationships {
                        relationships: row.required_regions.clone(),
                    }))
                }
            };
        }
        let Some(fact) = self.function_facts.get(def_id) else {
            return CapabilityAnswer::Rejected(CapabilityReason::MissingFact);
        };
        match kind {
            FunctionCapabilityKind::ParameterAccessPosture => {
                let Some(function) = self.function_decl(def_id) else {
                    return CapabilityAnswer::Rejected(CapabilityReason::MissingFact);
                };
                let mut out = Vec::with_capacity(function.params.len());
                for param in &function.params {
                    if let Err(reason) = self.classify_only(param.ty, &mut Vec::new()) {
                        return CapabilityAnswer::Rejected(reason);
                    }
                    let Some(mode) = fact.param_modes.get(&param.def_id).copied() else {
                        return CapabilityAnswer::Rejected(CapabilityReason::MissingFact);
                    };
                    out.push(ParameterAccess {
                        parameter: param.def_id,
                        posture: match mode {
                            SemanticParamMode::Owned => ParameterAccessPosture::Owned,
                            SemanticParamMode::Ref => ParameterAccessPosture::Shared,
                            SemanticParamMode::MutRef => ParameterAccessPosture::Mutable,
                            SemanticParamMode::Move => ParameterAccessPosture::Move,
                        },
                    });
                }
                CapabilityAnswer::Proven(Proof::ParameterAccess(out))
            }
            FunctionCapabilityKind::CapturePosture => {
                let captures = fact
                    .captures
                    .iter()
                    .map(|capture| CaptureRequirement {
                        definition: capture.def_id,
                        posture: match capture.mode {
                            CaptureMode::Read => CapturePosture::Shared,
                            CaptureMode::Mutate => CapturePosture::Mutable,
                            CaptureMode::Consume => CapturePosture::Consuming,
                        },
                    })
                    .collect();
                CapabilityAnswer::Proven(Proof::Capture(captures))
            }
            FunctionCapabilityKind::EffectsAndAlternateExit => {
                CapabilityAnswer::Proven(Proof::Effects(EffectPosture {
                    may_fail: fact.may_fail,
                    may_suspend: fact.is_async || fact.requires_await,
                    is_generator: fact.is_generator,
                    has_alternate_exit: fact.err_ty.is_some(),
                }))
            }
            FunctionCapabilityKind::ExportedVisibility => match self.visibility.get(&def_id) {
                Some(VisibilityTier::Public) => {
                    CapabilityAnswer::Proven(Proof::ExportedVisibility(ExportVisibility::Public))
                }
                Some(VisibilityTier::Internal) => {
                    CapabilityAnswer::Proven(Proof::ExportedVisibility(ExportVisibility::Package))
                }
                Some(VisibilityTier::Private) => {
                    CapabilityAnswer::Proven(Proof::ExportedVisibility(ExportVisibility::Module))
                }
                None => CapabilityAnswer::Rejected(CapabilityReason::MissingFact),
            },
            // Handled by the provenance guard above; fail closed if ever
            // reached.
            FunctionCapabilityKind::ReturnedBorrowProvenance
            | FunctionCapabilityKind::RequiredRegionRelationships => {
                CapabilityAnswer::Rejected(CapabilityReason::MissingFact)
            }
        }
    }
}

/// Copied expression facts needed after the temporary HIR visitor borrow ends.
///
/// `ty == None` means this expression has no attached semantic type, without explaining why.
/// `source` is present only for a path expression and names that path's binding; projections
/// and other expression forms do not acquire a root binding through this collector.
#[derive(Debug, Clone, Copy)]
struct PlaceSite {
    ty: Option<TypeId>,
    span: radix_lexer::Span,
    source: Option<DefId>,
}

/// Collect expression records only in bodies selected by `DerivedCapabilityQueries::place_site`.
///
/// Visiting children preserves nested-use coverage; this collector does not walk arena types.
struct PlaceSiteCollector<'m> {
    map: &'m mut FxHashMap<HirId, PlaceSite>,
}

impl HirVisitor for PlaceSiteCollector<'_> {
    fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
        self.map.insert(
            expr.id,
            PlaceSite {
                ty: expr.ty,
                span: expr.span,
                source: match expr.kind {
                    HirExpressionKind::Path(def_id) => Some(def_id),
                    _ => None,
                },
            },
        );
        walk_expr(self, expr);
    }
}

/// Memoize both successful and rejected answers for fixed inputs.
///
/// Cache borrows end before derivation: recursive walks may build HIR indexes or issue nested
/// queries using the same `RefCell`. Only completed answers are inserted, not in-progress rows.
impl TypeCapabilityQueries for DerivedCapabilityQueries<'_> {
    fn type_capability(&self, type_id: TypeId, kind: TypeCapabilityKind) -> TypeCapabilityAnswer {
        if let Some(answer) = self.memo.borrow().type_answers.get(&(type_id, kind)) {
            return answer.clone();
        }
        let answer = self.derive_type(type_id, kind);
        self.memo
            .borrow_mut()
            .type_answers
            .insert((type_id, kind), answer.clone());
        answer
    }
}

impl IndexCapabilityQueries for DerivedCapabilityQueries<'_> {
    fn index_capability(
        &self,
        index_id: IndexId,
        _kind: IndexCapabilityKind,
    ) -> IndexCapabilityAnswer {
        if let Some(answer) = self.memo.borrow().index_answers.get(&index_id) {
            return answer.clone();
        }
        let answer = self.derive_index(index_id);
        self.memo
            .borrow_mut()
            .index_answers
            .insert(index_id, answer.clone());
        answer
    }
}

impl PlaceCapabilityQueries for DerivedCapabilityQueries<'_> {
    fn place_capability(&self, hir_id: HirId, kind: PlaceCapabilityKind) -> PlaceCapabilityAnswer {
        if let Some(answer) = self.memo.borrow().place_answers.get(&(hir_id, kind)) {
            return answer.clone();
        }
        let answer = self.derive_place(hir_id, kind);
        self.memo
            .borrow_mut()
            .place_answers
            .insert((hir_id, kind), answer.clone());
        answer
    }
}

impl FunctionCapabilityQueries for DerivedCapabilityQueries<'_> {
    fn function_capability(
        &self,
        def_id: DefId,
        kind: FunctionCapabilityKind,
    ) -> FunctionCapabilityAnswer {
        if let Some(answer) = self.memo.borrow().function_answers.get(&(def_id, kind)) {
            return answer.clone();
        }
        let answer = self.derive_function(def_id, kind);
        self.memo
            .borrow_mut()
            .function_answers
            .insert((def_id, kind), answer.clone());
        answer
    }
}
