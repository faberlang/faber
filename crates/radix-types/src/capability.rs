//! Target-neutral capability vocabulary exchanged between analysis and its consumers.
//!
//! Semantic query implementations in `radix-semantic` produce answers and summaries from one
//! coherent set of type, access, flow, provenance, and visibility facts. Consumers receive
//! either a proof payload or a classified rejection; absence and unresolved inference must
//! never be guessed into a proof. An unfinished recursive walk also converts to rejection.
//!
//! These are serializable data carriers, not validators or unforgeable proof tokens. Public
//! fields and constructors do not check that the proof variant matches the queried kind.
//! Producers must preserve that correspondence and carry the matching type/index arenas and
//! definition namespace. Place use-site keys and semantic derivation deliberately live outside
//! this crate so the vocabulary has no HIR dependency. No diagnostics or I/O occur here.

use crate::{DefId, IndexId, TypeId};
use serde::{Deserialize, Serialize};
use std::fmt;

/// Version of the serialized target-neutral capability vocabulary.
///
/// Increment this when the meaning or wire shape of a capability value changes.
/// Adding a new capability kind is also a vocabulary change because consumers
/// must handle it explicitly.
pub const CAPABILITY_VOCABULARY_VERSION: u16 = 2;

/// Broad subject family for a capability query.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CapabilityFamily {
    /// A property of a semantic type.
    Type,
    /// A solved property of an index expression.
    Index,
    /// A property of a value or place at a HIR use site.
    Place,
    /// A property of a function boundary.
    Function,
}

/// Type-level properties that a semantic query may prove.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TypeCapabilityKind {
    /// The value can be transferred to an owning destination.
    Transferable,
    /// The value can be explicitly duplicated before being owned.
    ExplicitlyDuplicable,
    /// The value has trivial duplication semantics.
    TriviallyDuplicable,
    /// The type admits strict same-type equality.
    StrictEquality,
    /// Strict equality is reflexive for every value of the type.
    ReflexiveEquality,
    /// The type has a canonical hash law consistent with strict equality.
    CanonicalHashEligibility,
    /// Values of the type admit the language's ordering law.
    Ordering,
    /// All observable indexed identity is solved and preserved.
    SolvedIndexedIdentity,
}

impl TypeCapabilityKind {
    /// All type capability kinds in deterministic vocabulary order.
    pub const ALL: [Self; 8] = [
        Self::Transferable,
        Self::ExplicitlyDuplicable,
        Self::TriviallyDuplicable,
        Self::StrictEquality,
        Self::ReflexiveEquality,
        Self::CanonicalHashEligibility,
        Self::Ordering,
        Self::SolvedIndexedIdentity,
    ];
}

/// Index-level capability kinds.
///
/// The type-facing query describes all observable indices together. This companion query
/// asks whether one existing [`IndexId`] is solved without allocating another identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IndexCapabilityKind {
    /// The index expression has a settled, observable identity.
    SolvedIdentity,
}

impl IndexCapabilityKind {
    /// All index capability rows in their stable order.
    pub const ALL: [Self; 1] = [Self::SolvedIdentity];
}

/// Place/value properties queried at a particular HIR use site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlaceCapabilityKind {
    /// The value may be read at the use site.
    Readable,
    /// The place may be written at the use site.
    Writable,
    /// The place admits mutable access at the use site.
    Mutable,
    /// The value may be moved at the use site.
    Movable,
    /// The value may be shared-borrowed at the use site.
    SharedBorrowable,
    /// The value may be mutably borrowed at the use site.
    MutablyBorrowable,
    /// The value may be duplicated and then owned at the use site.
    DuplicateThenOwn,
    /// The source liveness at the use site is settled.
    LivenessAtUse,
}

impl PlaceCapabilityKind {
    /// All place/value capability kinds in deterministic vocabulary order.
    pub const ALL: [Self; 8] = [
        Self::Readable,
        Self::Writable,
        Self::Mutable,
        Self::Movable,
        Self::SharedBorrowable,
        Self::MutablyBorrowable,
        Self::DuplicateThenOwn,
        Self::LivenessAtUse,
    ];
}

/// Settled facts required at a function boundary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FunctionCapabilityKind {
    /// Parameter access posture is settled.
    ParameterAccessPosture,
    /// Capture posture is settled.
    CapturePosture,
    /// Effects and alternate-exit posture are settled.
    EffectsAndAlternateExit,
    /// Returned-borrow provenance is settled.
    ReturnedBorrowProvenance,
    /// Required region relationships are settled.
    RequiredRegionRelationships,
    /// Exported visibility is settled.
    ExportedVisibility,
}

impl FunctionCapabilityKind {
    /// All function-boundary capability kinds in deterministic vocabulary order.
    pub const ALL: [Self; 6] = [
        Self::ParameterAccessPosture,
        Self::CapturePosture,
        Self::EffectsAndAlternateExit,
        Self::ReturnedBorrowProvenance,
        Self::RequiredRegionRelationships,
        Self::ExportedVisibility,
    ];
}

/// One capability kind across all target-neutral subject families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CapabilityKind {
    /// A type capability.
    Type(TypeCapabilityKind),
    /// An index capability.
    Index(IndexCapabilityKind),
    /// A place/value capability.
    Place(PlaceCapabilityKind),
    /// A function-boundary capability.
    Function(FunctionCapabilityKind),
}

impl CapabilityKind {
    /// Return the family owning this kind.
    #[must_use]
    pub const fn family(self) -> CapabilityFamily {
        match self {
            Self::Type(_) => CapabilityFamily::Type,
            Self::Index(_) => CapabilityFamily::Index,
            Self::Place(_) => CapabilityFamily::Place,
            Self::Function(_) => CapabilityFamily::Function,
        }
    }
}

/// Classified reason why a capability proof is not available.
///
/// These variants are intentionally closed and payload-free. The classification
/// is stable for consumers and diagnostics; source spans and richer evidence
/// remain owned by the relevant semantic authority rather than being copied
/// into this vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CapabilityReason {
    /// The subject already has a semantic error.
    Error,
    /// Inference has not settled the required fact.
    UnresolvedInference,
    /// An observable index was omitted or remains unspecified.
    UnspecifiedObservableIndex,
    /// The recursive shape is outside the supported recursive law.
    UnsupportedRecursion,
    /// The authoritative fact is absent from the coherent snapshot.
    MissingFact,
    /// A generic parameter has no constraint sufficient for this proof.
    UnconstrainedGeneric,
    /// The semantic shape has no supported representation for the query.
    UnsupportedRepresentation,
    /// An open boundary cannot preserve or revalidate an observable distinction.
    UnpreservableOpenBoundary,
}

impl CapabilityReason {
    /// All classified reasons in their stable wire/diagnostic order.
    pub const ALL: [Self; 8] = [
        Self::Error,
        Self::UnresolvedInference,
        Self::UnspecifiedObservableIndex,
        Self::UnsupportedRecursion,
        Self::MissingFact,
        Self::UnconstrainedGeneric,
        Self::UnsupportedRepresentation,
        Self::UnpreservableOpenBoundary,
    ];

    /// Stable machine-readable reason code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Error => "error",
            Self::UnresolvedInference => "unresolved-inference",
            Self::UnspecifiedObservableIndex => "unspecified-observable-index",
            Self::UnsupportedRecursion => "unsupported-recursion",
            Self::MissingFact => "missing-fact",
            Self::UnconstrainedGeneric => "unconstrained-generic",
            Self::UnsupportedRepresentation => "unsupported-representation",
            Self::UnpreservableOpenBoundary => "unpreservable-open-boundary",
        }
    }
}

impl fmt::Display for CapabilityReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

/// A semantic authority's proof payload or a classified fail-closed rejection.
///
/// `Rejected` means no usable proof, not necessarily that the capability is false. These
/// constructors only wrap data; the producer is responsible for establishing the proof.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CapabilityAnswer<P> {
    /// The semantic authority proved the requested capability.
    Proven(P),
    /// The proof is unavailable and the consumer must not guess.
    Rejected(CapabilityReason),
}

impl<P> CapabilityAnswer<P> {
    /// Wrap an already established proof without checking it.
    #[must_use]
    pub const fn proven(proof: P) -> Self {
        Self::Proven(proof)
    }

    /// Wrap a reason why no usable proof is available.
    #[must_use]
    pub const fn rejected(reason: CapabilityReason) -> Self {
        Self::Rejected(reason)
    }

    /// Reject with `MissingFact` when the required authoritative fact is absent.
    #[must_use]
    pub const fn missing_fact() -> Self {
        Self::Rejected(CapabilityReason::MissingFact)
    }

    /// Borrow the proof, or return `None` for any rejected answer.
    #[must_use]
    pub fn proof(&self) -> Option<&P> {
        match self {
            Self::Proven(proof) => Some(proof),
            Self::Rejected(_) => None,
        }
    }

    /// Return the rejection reason, or `None` for a proven answer.
    #[must_use]
    pub const fn reason(&self) -> Option<CapabilityReason> {
        match self {
            Self::Proven(_) => None,
            Self::Rejected(reason) => Some(*reason),
        }
    }
}

/// The outcome of one recursive capability walk.
///
/// `Visiting` is a real intermediate state, not a proof. A caller that cannot
/// close the recursive walk must convert it to a rejected
/// [`CapabilityReason::UnsupportedRecursion`] answer.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RecursionOutcome<P> {
    /// The subject is on the active recursion stack.
    Visiting,
    /// The recursive walk closed with a proof.
    Proven(P),
    /// The recursive walk closed with a classified rejection.
    Unsupported(CapabilityReason),
}

impl<P> RecursionOutcome<P> {
    /// Consume the walk state, preserving its proof or rejection reason.
    ///
    /// An active `Visiting` state becomes `UnsupportedRecursion`, never a provisional proof.
    #[must_use]
    pub fn into_answer(self) -> CapabilityAnswer<P> {
        match self {
            Self::Visiting => CapabilityAnswer::Rejected(CapabilityReason::UnsupportedRecursion),
            Self::Proven(proof) => CapabilityAnswer::Proven(proof),
            Self::Unsupported(reason) => CapabilityAnswer::Rejected(reason),
        }
    }
}

/// Observable index components carried by a solved-indexed-identity proof.
///
/// `dimensions`, `tuple_order`, and `size_arguments` retain source-semantic order; empty
/// vectors contribute no components. `None` means an optional component is not applicable,
/// not an unsolved hole. Every present [`IndexId`] must belong to the producer's index arena
/// and denote a solved component that a representation preserves or validates later. This
/// record does not perform those checks.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SolvedIndexedIdentity {
    /// Observable scalar width, when the type has one.
    pub width: Option<IndexId>,
    /// Observable capacity, when the type has one.
    pub capacity: Option<IndexId>,
    /// Observable rank, when the type has one.
    pub rank: Option<IndexId>,
    /// Ordered dimensions of the indexed shape.
    pub dimensions: Vec<IndexId>,
    /// Ordered tuple identity, when tuple order is observable.
    pub tuple_order: Vec<IndexId>,
    /// Ordered size arguments supplied by the source.
    pub size_arguments: Vec<IndexId>,
}

/// Target-neutral proof values for type capabilities.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TypeCapabilityProof {
    /// An owning transfer is permitted.
    Transferable,
    /// Explicit duplication is permitted; this does not assert trivial duplication.
    ExplicitlyDuplicable,
    /// Duplication has trivial semantics, not merely an explicit duplication operation.
    TriviallyDuplicable,
    /// Strict same-type equality is available, without asserting reflexivity.
    StrictlyEqual,
    /// Strict equality is reflexive for every value.
    ReflexivelyEqual,
    /// A canonical hash law is available and consistent with strict equality.
    CanonicalHashEligible,
    /// The language ordering law is available.
    Ordered,
    /// Observable indexed identity is solved and retained.
    SolvedIndexedIdentity(SolvedIndexedIdentity),
}

/// Target-neutral proof value for a solved index.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IndexCapabilityProof {
    /// The indexed identity is solved.
    Solved,
}

/// Target-neutral liveness value at a place use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Liveness {
    /// The source remains live at the use.
    Live,
    /// The source is dead at the use.
    Dead,
}

/// Target-neutral proof values for place/value capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PlaceCapabilityProof {
    /// Reading is permitted at the queried use site.
    Readable,
    /// Writing is permitted at the queried use site.
    Writable,
    /// Mutable access is permitted at the queried use site.
    Mutable,
    /// Moving is permitted at the queried use site.
    Movable,
    /// Shared borrowing is permitted at the queried use site.
    SharedBorrowable,
    /// Mutable borrowing is permitted at the queried use site.
    MutablyBorrowable,
    /// Duplication followed by ownership is permitted at the queried use site.
    DuplicateThenOwn,
    /// Settled source liveness at the queried use site; the payload may be live or dead.
    Liveness(Liveness),
}

/// Parameter access posture, independent of target reference representations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ParameterAccessPosture {
    /// The parameter is received as an owned value.
    Owned,
    /// The parameter is received through shared access.
    Shared,
    /// The parameter is received through mutable access.
    Mutable,
    /// The parameter is consumed by the boundary.
    Move,
}

/// One parameter's settled access posture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ParameterAccess {
    /// Existing definition identity of the parameter.
    pub parameter: DefId,
    /// Semantic access posture.
    pub posture: ParameterAccessPosture,
}

/// Capture posture for one captured definition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CapturePosture {
    /// The capture is read through shared access.
    Shared,
    /// The capture is mutated.
    Mutable,
    /// The capture is consumed.
    Consuming,
}

/// One captured definition's settled posture.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct CaptureRequirement {
    /// Existing definition identity of the capture.
    pub definition: DefId,
    /// Semantic capture posture.
    pub posture: CapturePosture,
}

/// Settled effects and alternate-exit posture.
// The four posture flags are one settled vocabulary record, not independent
// switches; they travel together by design.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct EffectPosture {
    /// The body can produce a failure/alternate error result.
    pub may_fail: bool,
    /// The body can suspend.
    pub may_suspend: bool,
    /// The body is a generator/cursor.
    pub is_generator: bool,
    /// The boundary declares or carries an alternate exit.
    pub has_alternate_exit: bool,
}

/// Provenance of a returned borrow.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ReturnedBorrowProvenance {
    /// The return value is not a borrow.
    None,
    /// The borrow originates from an existing parameter definition.
    Parameter(DefId),
    /// The borrow can originate in any of these parameter definitions.
    Parameters(Vec<DefId>),
    /// The borrow originates from another existing definition.
    Definition(DefId),
    /// The borrow originates from the implicit receiver, identified by its owner type.
    Receiver(DefId),
    /// The borrow may originate from the receiver or any of the listed parameters.
    ReceiverAndParameters {
        receiver: DefId,
        parameters: Vec<DefId>,
    },
}

/// One required relationship between existing boundary definitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RegionRelationship {
    /// Definition whose validity must outlive `to`.
    pub from: DefId,
    /// Definition requiring the relationship.
    pub to: DefId,
}

/// Settled required-region relationships for a function boundary.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RequiredRegionRelationships {
    /// Relationships in deterministic authority order; empty means none are required.
    pub relationships: Vec<RegionRelationship>,
}

/// Target-neutral exported visibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ExportVisibility {
    /// Visible to all permitted consumers.
    Public,
    /// Visible to consumers in the same package.
    Package,
    /// Visible only in the declaring module.
    Module,
}

/// Target-neutral proof values for function-boundary capabilities.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FunctionCapabilityProof {
    /// Parameter access postures; empty for a boundary with no parameters.
    ParameterAccess(Vec<ParameterAccess>),
    /// Capture requirements; empty for a boundary with no captures.
    Capture(Vec<CaptureRequirement>),
    /// Settled body effects and alternate-exit posture.
    Effects(EffectPosture),
    /// Settled return provenance, including the non-borrow case.
    ReturnedBorrow(ReturnedBorrowProvenance),
    /// Settled outlives requirements; an empty list requires no relationships.
    RequiredRegions(RequiredRegionRelationships),
    /// Settled visibility at the exported boundary.
    ExportedVisibility(ExportVisibility),
}

/// Proof-or-rejection answer for a type property.
pub type TypeCapabilityAnswer = CapabilityAnswer<TypeCapabilityProof>;
/// Proof-or-rejection answer for one index identity.
pub type IndexCapabilityAnswer = CapabilityAnswer<IndexCapabilityProof>;
/// Proof-or-rejection answer for a place at a particular use site.
pub type PlaceCapabilityAnswer = CapabilityAnswer<PlaceCapabilityProof>;
/// Proof-or-rejection answer for a function-boundary property.
pub type FunctionCapabilityAnswer = CapabilityAnswer<FunctionCapabilityProof>;

/// Snapshot of type capability answers keyed by an existing [`TypeId`].
///
/// The ID and every proof must describe the same analysis snapshot. Public fields allow
/// assembly, but each proven payload must match its field's capability kind; this is not
/// checked here.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TypeCapabilitySummary {
    /// Existing type-table identity.
    pub type_id: TypeId,
    /// Whether transfer to an owning destination is proved.
    pub transferable: TypeCapabilityAnswer,
    /// Whether explicit duplication before ownership is proved.
    pub explicitly_duplicable: TypeCapabilityAnswer,
    /// Whether trivial duplication is proved.
    pub trivially_duplicable: TypeCapabilityAnswer,
    /// Whether strict same-type equality is proved.
    pub strict_equality: TypeCapabilityAnswer,
    /// Whether reflexivity of strict equality is proved.
    pub reflexive_equality: TypeCapabilityAnswer,
    /// Whether canonical hashing consistent with strict equality is proved.
    pub canonical_hash_eligibility: TypeCapabilityAnswer,
    /// Whether the language ordering law is proved.
    pub ordering: TypeCapabilityAnswer,
    /// Whether all observable indexed identity is solved and retained.
    pub solved_indexed_identity: TypeCapabilityAnswer,
}

impl TypeCapabilitySummary {
    /// Construct a summary that rejects every capability until an authority
    /// supplies the corresponding proof.
    #[must_use]
    pub fn missing(type_id: TypeId) -> Self {
        Self {
            type_id,
            transferable: CapabilityAnswer::missing_fact(),
            explicitly_duplicable: CapabilityAnswer::missing_fact(),
            trivially_duplicable: CapabilityAnswer::missing_fact(),
            strict_equality: CapabilityAnswer::missing_fact(),
            reflexive_equality: CapabilityAnswer::missing_fact(),
            canonical_hash_eligibility: CapabilityAnswer::missing_fact(),
            ordering: CapabilityAnswer::missing_fact(),
            solved_indexed_identity: CapabilityAnswer::missing_fact(),
        }
    }

    /// Borrow the stored field for `kind` without deriving or validating a proof.
    #[must_use]
    pub fn capability(&self, kind: TypeCapabilityKind) -> &TypeCapabilityAnswer {
        match kind {
            TypeCapabilityKind::Transferable => &self.transferable,
            TypeCapabilityKind::ExplicitlyDuplicable => &self.explicitly_duplicable,
            TypeCapabilityKind::TriviallyDuplicable => &self.trivially_duplicable,
            TypeCapabilityKind::StrictEquality => &self.strict_equality,
            TypeCapabilityKind::ReflexiveEquality => &self.reflexive_equality,
            TypeCapabilityKind::CanonicalHashEligibility => &self.canonical_hash_eligibility,
            TypeCapabilityKind::Ordering => &self.ordering,
            TypeCapabilityKind::SolvedIndexedIdentity => &self.solved_indexed_identity,
        }
    }
}

/// Snapshot of a solved-index answer keyed by an existing [`IndexId`].
///
/// The ID is meaningful only with its originating index arena; this record does not solve it.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct IndexCapabilitySummary {
    /// Existing index-table identity.
    pub index_id: IndexId,
    /// Whether this index has a solved identity.
    pub solved_identity: IndexCapabilityAnswer,
}

impl IndexCapabilitySummary {
    /// Construct a summary that rejects until the index authority supplies a
    /// solved identity.
    #[must_use]
    pub const fn missing(index_id: IndexId) -> Self {
        Self {
            index_id,
            solved_identity: CapabilityAnswer::missing_fact(),
        }
    }
}

/// Snapshot of function-boundary answers keyed by an existing function [`DefId`].
///
/// All referenced definitions must share the producer's namespace. Proven variants must
/// match their fields; neither correspondence nor completeness is validated here.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FunctionCapabilitySummary {
    /// Existing function or method definition identity.
    pub def_id: DefId,
    /// Whether parameter access postures are settled.
    pub parameter_access_posture: FunctionCapabilityAnswer,
    /// Whether capture postures are settled.
    pub capture_posture: FunctionCapabilityAnswer,
    /// Whether effects and alternate-exit posture are settled.
    pub effects_and_alternate_exit: FunctionCapabilityAnswer,
    /// Whether returned-borrow provenance is settled.
    pub returned_borrow_provenance: FunctionCapabilityAnswer,
    /// Whether required outlives relationships are settled.
    pub required_region_relationships: FunctionCapabilityAnswer,
    /// Whether exported visibility is settled.
    pub exported_visibility: FunctionCapabilityAnswer,
}

impl FunctionCapabilitySummary {
    /// Construct a summary that rejects every capability until semantic
    /// authorities supply the corresponding proofs.
    #[must_use]
    pub fn missing(def_id: DefId) -> Self {
        Self {
            def_id,
            parameter_access_posture: CapabilityAnswer::missing_fact(),
            capture_posture: CapabilityAnswer::missing_fact(),
            effects_and_alternate_exit: CapabilityAnswer::missing_fact(),
            returned_borrow_provenance: CapabilityAnswer::missing_fact(),
            required_region_relationships: CapabilityAnswer::missing_fact(),
            exported_visibility: CapabilityAnswer::missing_fact(),
        }
    }

    /// Borrow the stored field for `kind` without deriving or validating a proof.
    #[must_use]
    pub fn capability(&self, kind: FunctionCapabilityKind) -> &FunctionCapabilityAnswer {
        match kind {
            FunctionCapabilityKind::ParameterAccessPosture => &self.parameter_access_posture,
            FunctionCapabilityKind::CapturePosture => &self.capture_posture,
            FunctionCapabilityKind::EffectsAndAlternateExit => &self.effects_and_alternate_exit,
            FunctionCapabilityKind::ReturnedBorrowProvenance => &self.returned_borrow_provenance,
            FunctionCapabilityKind::RequiredRegionRelationships => {
                &self.required_region_relationships
            }
            FunctionCapabilityKind::ExportedVisibility => &self.exported_visibility,
        }
    }
}
