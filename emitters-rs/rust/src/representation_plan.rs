//! Rust representation planner (SCR-05).
//!
//! Target-owned planning step between analyzed HIR and source rendering. It
//! consumes immutable, target-neutral capability summaries (converted by the
//! parent adapter in `radix-module`; this leaf has no `radix-semantic`
//! dependency) plus the structured [`RustNeeds`] seam, and records every
//! representation, ownership, derive, bound, lifetime, visibility, and
//! fidelity decision before rendering. SCR-06/07 emit from these rows.
//!
//! Boundary law: two semantically distinct Faber types must not become
//! externally interchangeable Rust types unless the generated boundary
//! revalidates every erased distinction. Closed-world erasure is admitted
//! only when semantic visibility facts prove the declaration cannot escape a
//! public/generated interface; an unknown visibility never authorizes erase.
//!
//! Lifetime relationships are recorded as semantic provenance/region facts,
//! never as Faber-side Rust lifetime syntax. The plan stores no Rust
//! lifetime spelling; declaration emission maps rows later.

use crate::needs::RustNeeds;
use handroll::FxHashMap;
use radix_hir::{DefId, HirId};
use radix_types::{
    CapabilityAnswer, CapabilityReason, ExportVisibility, FunctionCapabilityAnswer,
    FunctionCapabilityKind, FunctionCapabilityProof, Liveness, PlaceCapabilityAnswer,
    PlaceCapabilityKind, PlaceCapabilityProof, RegionRelationship, ReturnedBorrowProvenance,
    SolvedIndexedIdentity, Type, TypeCapabilityAnswer, TypeCapabilityKind, TypeCapabilityProof,
    TypeCapabilitySummary, TypeId, TypeTable,
};

// ── leaf-side summary inputs ─────────────────────────────────────────────────

/// Leaf-side place/value summary for one HIR use site.
///
/// Mirrors the semantic [`PlaceCapabilitySummary`](radix_semantic::capability::PlaceCapabilitySummary)
/// without a crate edge: the parent adapter converts rows; the leaf consumes
/// only target-neutral answers owned by `radix-types`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaceUseSummary {
    /// Existing HIR use-site identity.
    pub hir_id: HirId,
    /// Type established at the use site, when analysis recorded one.
    pub source_type: Option<TypeId>,
    /// P-CAP-01.
    pub readable: PlaceCapabilityAnswer,
    /// P-CAP-02.
    pub writable: PlaceCapabilityAnswer,
    /// P-CAP-03.
    pub mutable: PlaceCapabilityAnswer,
    /// P-CAP-04.
    pub movable: PlaceCapabilityAnswer,
    /// P-CAP-05.
    pub shared_borrowable: PlaceCapabilityAnswer,
    /// P-CAP-06.
    pub mutably_borrowable: PlaceCapabilityAnswer,
    /// P-CAP-07.
    pub duplicate_then_own: PlaceCapabilityAnswer,
    /// P-CAP-08.
    pub liveness_at_use: PlaceCapabilityAnswer,
}

impl PlaceUseSummary {
    /// Whether any place capability of this site carries a proof.
    #[must_use]
    pub fn has_any_proof(&self) -> bool {
        use PlaceCapabilityKind as K;
        K::ALL
            .iter()
            .any(|kind| self.capability(*kind).proof().is_some())
    }

    /// The answer for one place capability kind.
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

/// Leaf-side function-boundary summary for one function or method.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionBoundarySummary {
    /// Existing function or method definition identity.
    pub def_id: DefId,
    /// F-CAP-01.
    pub parameter_access_posture: FunctionCapabilityAnswer,
    /// F-CAP-02.
    pub capture_posture: FunctionCapabilityAnswer,
    /// F-CAP-03.
    pub effects_and_alternate_exit: FunctionCapabilityAnswer,
    /// F-CAP-04.
    pub returned_borrow_provenance: FunctionCapabilityAnswer,
    /// F-CAP-05.
    pub required_region_relationships: FunctionCapabilityAnswer,
    /// F-CAP-06.
    pub exported_visibility: FunctionCapabilityAnswer,
}

impl FunctionBoundarySummary {
    /// The answer for one function capability kind.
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

/// One conditional-capability bound the declaration asks the planner to prove
/// for a generic parameter (R-PLAN-04).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConditionalBoundRequest {
    /// Existing type identity of the generic parameter (`Type::Param`).
    pub parameter: TypeId,
    /// The bound the emitted carrier would need.
    pub bound: ConditionalBound,
}

/// Canonical derive-style bound a generic carrier can require.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConditionalBound {
    /// Requires T-CAP-02 (explicit duplication).
    Clone,
    /// Requires T-CAP-03 (trivial duplication) and T-CAP-02.
    Copy,
    /// Requires T-CAP-04 (strict equality).
    PartialEq,
    /// Requires T-CAP-05 (reflexive equality).
    Eq,
    /// Requires T-CAP-06 and T-CAP-04 — equality alone never authorizes it.
    Hash,
}

/// Everything the planner needs from one coherent analyzed snapshot.
#[derive(Debug, Clone, Default)]
pub struct RepresentationPlanInputs {
    /// Type capability summaries for the types the plan covers.
    pub types: Vec<TypeCapabilitySummary>,
    /// Export visibility of the declaration owning each type, when settled.
    /// Absent means unknown — an open boundary; erase is then refused.
    pub type_export: FxHashMap<TypeId, ExportVisibility>,
    /// Function-boundary summaries.
    pub functions: Vec<FunctionBoundarySummary>,
    /// Place/value summaries for use sites with any proven capability.
    pub places: Vec<PlaceUseSummary>,
    /// Conditional bounds requested by generic declarations.
    pub conditional_bounds: Vec<ConditionalBoundRequest>,
    /// Base structured needs from `collect_rust_needs`; refined by decisions.
    pub needs: RustNeeds,
}

// ── decisions ────────────────────────────────────────────────────────────────

/// Planned Rust expression form for one value or place use (R-PLAN-01).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueForm {
    /// Owned value.
    Owned,
    /// Shared borrow (`&T` carrier).
    SharedBorrow,
    /// Mutable borrow (`&mut T` carrier).
    MutableBorrow,
    /// Ownership transfer (move).
    Moved,
    /// Explicit duplicate-then-own with non-trivial duplication.
    Cloned,
    /// Duplicate-then-own with proven trivial duplication.
    Copied,
    /// Reborrow of a source proven live after the use.
    Reborrowed,
}

/// One planned value form, with the fail-closed reason when undecided.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValueFormPlan {
    /// Existing HIR use-site identity.
    pub hir_id: HirId,
    /// Type established at the use site, when analysis recorded one.
    pub source_type: Option<TypeId>,
    /// The planned form, or the classified reason no form is provable.
    pub form: Result<ValueForm, CapabilityReason>,
}

/// Whether one canonical derive is admissible (R-PLAN-03).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeriveEligibility {
    /// Both Faber semantics and the emitted carrier prove the derive.
    Eligible,
    /// The derive is refused, with the classified reason.
    Ineligible(CapabilityReason),
}

impl DeriveEligibility {
    fn from(answer: &TypeCapabilityAnswer) -> Self {
        match answer {
            CapabilityAnswer::Proven(_) => Self::Eligible,
            CapabilityAnswer::Rejected(reason) => Self::Ineligible(*reason),
        }
    }
}

/// Canonical derive set planned for one type (R-PLAN-03).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RustDerives {
    /// `Clone` — T-CAP-02.
    pub clone: DeriveEligibility,
    /// `Copy` — T-CAP-03.
    pub copy: DeriveEligibility,
    /// `PartialEq` — T-CAP-04.
    pub partial_eq: DeriveEligibility,
    /// `Eq` — T-CAP-05.
    pub eq: DeriveEligibility,
    /// `Hash` — T-CAP-06 plus T-CAP-04; equality alone never authorizes it.
    pub hash: DeriveEligibility,
    /// `Debug` — carrier eligibility; no Faber semantic law names it.
    pub debug: DeriveEligibility,
}

/// Indexed-identity fidelity decision for one type (R-PLAN-05, T-CAP-08).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IndexFidelity {
    /// The distinction stays in the Rust type at an open boundary.
    Preserve(Box<SolvedIndexedIdentity>),
    /// The generated boundary revalidates the erased distinction.
    CheckedBoundary(Box<SolvedIndexedIdentity>),
    /// Closed-world erase: visibility facts prove no use can escape.
    ClosedWorldErase(Box<SolvedIndexedIdentity>),
    /// Fail-closed refusal with the classified reason.
    Unsupported(CapabilityReason),
}

impl IndexFidelity {
    /// The preserved identity components, when a decision carries them.
    #[must_use]
    pub fn identity(&self) -> Option<&SolvedIndexedIdentity> {
        match self {
            Self::Preserve(id) | Self::CheckedBoundary(id) | Self::ClosedWorldErase(id) => Some(id),
            Self::Unsupported(_) => None,
        }
    }
}

/// One generic-bound decision (R-PLAN-04).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GenericBoundDecision {
    /// Every required conditional capability is proven.
    BoundProven(ConditionalBound),
    /// The bound is refused; the capability is not proven.
    BoundRefused {
        /// The requested bound.
        bound: ConditionalBound,
        /// Why the conditional capability is unavailable.
        reason: CapabilityReason,
    },
}

/// Planned representation of one type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeRepresentationPlan {
    /// Canonical derive set.
    pub derives: RustDerives,
    /// Const generic parameters preserving solved size arguments
    /// (R-PLAN-04); empty unless fidelity preserves them.
    pub const_generics: Vec<radix_types::IndexId>,
    /// Width/capacity/rank/dimension/tuple fidelity decision.
    pub index_fidelity: IndexFidelity,
    /// Conditional generic bounds requested for this type.
    pub generic_bounds: Vec<GenericBoundDecision>,
}

/// Planned declaration/module visibility (R-PLAN-07).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ItemVisibility {
    /// `@ publica` — open Rust boundary.
    Public,
    /// `@ interna` — package-only Rust boundary (`pub(crate)` carrier).
    Package,
    /// Module-private — closed world.
    ModulePrivate,
    /// Visibility facts are absent; erase stays refused.
    Unknown(CapabilityReason),
}

impl ItemVisibility {
    /// Map a settled exported-visibility proof.
    #[must_use]
    pub fn from_export(export: ExportVisibility) -> Self {
        match export {
            ExportVisibility::Public => Self::Public,
            ExportVisibility::Package => Self::Package,
            ExportVisibility::Module => Self::ModulePrivate,
        }
    }

    /// Whether this visibility proves a closed world (erase may apply).
    #[must_use]
    pub const fn is_closed_world(self) -> bool {
        matches!(self, Self::ModulePrivate)
    }
}

/// Signature lifetime relationships inferred from provenance (R-PLAN-02).
///
/// Semantic facts only: which definition a returned borrow comes from and
/// which definitions must outlive which. No Rust lifetime spelling.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignatureLifetimePlan {
    /// F-CAP-04 provenance of a returned borrow.
    pub returned_borrow: Result<ReturnedBorrowProvenance, CapabilityReason>,
    /// F-CAP-05 required `outlives` relationships in authority order.
    pub required_relationships: Result<Vec<RegionRelationship>, CapabilityReason>,
}

/// Planned parameter form for one function boundary (F-CAP-01 → R-PLAN-01).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParameterFormPlan {
    /// Existing parameter definition identity.
    pub parameter: DefId,
    /// The planned carrier form.
    pub form: Result<ValueForm, CapabilityReason>,
}

/// Planned representation of one function boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FunctionRepresentationPlan {
    /// Settled visibility, or the reason it is unknown.
    pub visibility: ItemVisibility,
    /// Lifetime relationships from provenance.
    pub signature_lifetimes: SignatureLifetimePlan,
    /// Parameter carrier forms; empty with `parameter_access_reason` set
    /// when the posture is not settled.
    pub parameter_forms: Vec<ParameterFormPlan>,
    /// Why parameter posture is unavailable, when it is.
    pub parameter_access_reason: Option<CapabilityReason>,
}

/// Structured attribute a planned decision requires on one definition
/// (R-PLAN-06). Rendered through plan data, never a rendered-text scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanAttribute {
    /// A checked boundary must revalidate erased indexed distinctions.
    ValidateIndexedBoundary,
}

/// The complete Rust representation plan for one analyzed snapshot.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RustRepresentationPlan {
    /// Type rows keyed by existing type identity.
    pub types: FxHashMap<TypeId, TypeRepresentationPlan>,
    /// Function rows keyed by existing definition identity.
    pub functions: FxHashMap<DefId, FunctionRepresentationPlan>,
    /// Place rows keyed by existing use-site identity.
    pub places: FxHashMap<HirId, ValueFormPlan>,
    /// Structured needs refined by the decisions above.
    pub needs: RustNeeds,
    /// Structured attributes keyed by existing type identity.
    // `PlanAttribute` is single-variant today but is the R-PLAN-06 extension
    // point; a set would be a public-API change, so the zero-sized map value
    // is accepted (clippy pedantic, rustc 1.97.1).
    #[allow(clippy::zero_sized_map_values)]
    pub attributes: FxHashMap<TypeId, PlanAttribute>,
    /// Whether the structured builder derived place rows from supplied place
    /// facts. Only then is the plan authoritative for body use sites: a
    /// hand-assembled declaration-only plan (no place coverage) leaves body
    /// emission unplanned instead of failing closed on every use site.
    pub place_coverage_authoritative: bool,
}

// ── builder ─────────────────────────────────────────────────────────────────

/// Build the representation plan from capability summaries and base needs.
///
/// Every decision is fail-closed: a missing proof becomes a recorded reason,
/// never a guessed Rust form. The `types` table is consulted only for
/// carrier-eligibility checks (`Debug`), never to reconstruct semantic law.
#[must_use]
pub fn build_representation_plan(
    types: &TypeTable,
    inputs: RepresentationPlanInputs,
) -> RustRepresentationPlan {
    let mut plan = RustRepresentationPlan {
        needs: inputs.needs,
        place_coverage_authoritative: true,
        ..RustRepresentationPlan::default()
    };

    for summary in &inputs.types {
        plan.types.insert(
            summary.type_id,
            plan_type_row(
                types,
                summary,
                inputs.type_export.get(&summary.type_id).copied().map_or(
                    ItemVisibility::Unknown(CapabilityReason::MissingFact),
                    ItemVisibility::from_export,
                ),
            ),
        );
    }

    for request in &inputs.conditional_bounds {
        let summary = inputs
            .types
            .iter()
            .find(|summary| summary.type_id == request.parameter)
            .cloned()
            .unwrap_or_else(|| TypeCapabilitySummary::missing(request.parameter));
        let decision = decide_generic_bound(&summary, request.bound);
        plan.types
            .entry(request.parameter)
            .or_insert_with(|| {
                plan_type_row(
                    types,
                    &summary,
                    ItemVisibility::Unknown(CapabilityReason::MissingFact),
                )
            })
            .generic_bounds
            .push(decision);
    }

    for summary in &inputs.functions {
        plan.functions
            .insert(summary.def_id, plan_function_row(summary));
    }

    for place in &inputs.places {
        let type_summary = place
            .source_type
            .and_then(|ty| inputs.types.iter().find(|summary| summary.type_id == ty));
        plan.places.insert(
            place.hir_id,
            ValueFormPlan {
                hir_id: place.hir_id,
                source_type: place.source_type,
                form: decide_value_form(place, type_summary),
            },
        );
    }

    refine_needs(&mut plan);
    plan
}

fn plan_type_row(
    types: &TypeTable,
    summary: &TypeCapabilitySummary,
    visibility: ItemVisibility,
) -> TypeRepresentationPlan {
    let debug = match carrier_supports_debug(summary.type_id, types, &mut Vec::new()) {
        Ok(()) => DeriveEligibility::Eligible,
        Err(reason) => DeriveEligibility::Ineligible(reason),
    };
    let hash = match (
        &summary.canonical_hash_eligibility,
        &summary.strict_equality,
    ) {
        (CapabilityAnswer::Proven(_), CapabilityAnswer::Proven(_)) => DeriveEligibility::Eligible,
        (CapabilityAnswer::Rejected(reason), _) | (_, CapabilityAnswer::Rejected(reason)) => {
            DeriveEligibility::Ineligible(*reason)
        }
    };
    let index_fidelity = decide_index_fidelity(&summary.solved_indexed_identity, visibility);
    let const_generics = match &index_fidelity {
        IndexFidelity::Preserve(identity) => identity.size_arguments.clone(),
        _ => Vec::new(),
    };
    TypeRepresentationPlan {
        derives: RustDerives {
            clone: DeriveEligibility::from(&summary.explicitly_duplicable),
            copy: DeriveEligibility::from(&summary.trivially_duplicable),
            partial_eq: DeriveEligibility::from(&summary.strict_equality),
            eq: DeriveEligibility::from(&summary.reflexive_equality),
            hash,
            debug,
        },
        const_generics,
        index_fidelity,
        generic_bounds: Vec::new(),
    }
}

fn plan_function_row(summary: &FunctionBoundarySummary) -> FunctionRepresentationPlan {
    let visibility = match &summary.exported_visibility {
        CapabilityAnswer::Proven(FunctionCapabilityProof::ExportedVisibility(export)) => {
            ItemVisibility::from_export(*export)
        }
        CapabilityAnswer::Rejected(reason) => ItemVisibility::Unknown(*reason),
        CapabilityAnswer::Proven(_) => ItemVisibility::Unknown(CapabilityReason::MissingFact),
    };
    let signature_lifetimes = SignatureLifetimePlan {
        returned_borrow: clone_proof(&summary.returned_borrow_provenance, |proof| match proof {
            FunctionCapabilityProof::ReturnedBorrow(p) => p.clone(),
            _ => ReturnedBorrowProvenance::None,
        }),
        required_relationships: clone_proof(&summary.required_region_relationships, |proof| {
            match proof {
                FunctionCapabilityProof::RequiredRegions(p) => p.relationships.clone(),
                _ => Vec::new(),
            }
        }),
    };
    let (parameter_forms, parameter_access_reason) = match &summary.parameter_access_posture {
        CapabilityAnswer::Proven(FunctionCapabilityProof::ParameterAccess(rows)) => (
            rows.iter()
                .map(|row| ParameterFormPlan {
                    parameter: row.parameter,
                    form: Ok(parameter_form(row.posture)),
                })
                .collect(),
            None,
        ),
        CapabilityAnswer::Rejected(reason) => (Vec::new(), Some(*reason)),
        CapabilityAnswer::Proven(_) => (Vec::new(), Some(CapabilityReason::MissingFact)),
    };
    FunctionRepresentationPlan {
        visibility,
        signature_lifetimes,
        parameter_forms,
        parameter_access_reason,
    }
}

fn clone_proof<T: Clone>(
    answer: &FunctionCapabilityAnswer,
    extract: impl FnOnce(&FunctionCapabilityProof) -> T,
) -> Result<T, CapabilityReason> {
    match answer {
        CapabilityAnswer::Proven(proof) => Ok(extract(proof)),
        CapabilityAnswer::Rejected(reason) => Err(*reason),
    }
}

fn parameter_form(posture: radix_types::ParameterAccessPosture) -> ValueForm {
    use radix_types::ParameterAccessPosture as P;
    match posture {
        P::Owned => ValueForm::Owned,
        P::Shared => ValueForm::SharedBorrow,
        P::Mutable => ValueForm::MutableBorrow,
        P::Move => ValueForm::Moved,
    }
}

/// Decide the expression form for one use site (R-PLAN-01).
///
/// A proven dead, movable source takes precedence over duplication; otherwise
/// duplication wins (split copied/cloned by the type's duplication law), then mutable
/// borrow (reborrowed when the source is proven live after the use), then
/// shared borrow, then move, then plain owned read. Any undecided site keeps
/// the classified rejection.
fn decide_value_form(
    place: &PlaceUseSummary,
    type_summary: Option<&TypeCapabilitySummary>,
) -> Result<ValueForm, CapabilityReason> {
    if matches!(
        place.liveness_at_use,
        CapabilityAnswer::Proven(PlaceCapabilityProof::Liveness(Liveness::Dead))
    ) && matches!(
        place.movable,
        CapabilityAnswer::Proven(PlaceCapabilityProof::Movable)
    ) {
        return Ok(ValueForm::Moved);
    }
    if let CapabilityAnswer::Proven(PlaceCapabilityProof::DuplicateThenOwn) =
        place.duplicate_then_own
    {
        let trivial = type_summary.is_some_and(|summary| {
            matches!(summary.trivially_duplicable, CapabilityAnswer::Proven(_))
        });
        return Ok(if trivial {
            ValueForm::Copied
        } else {
            ValueForm::Cloned
        });
    }
    if matches!(
        place.mutably_borrowable,
        CapabilityAnswer::Proven(PlaceCapabilityProof::MutablyBorrowable)
    ) {
        return Ok(
            if matches!(
                place.liveness_at_use,
                CapabilityAnswer::Proven(PlaceCapabilityProof::Liveness(Liveness::Live))
            ) {
                ValueForm::Reborrowed
            } else {
                ValueForm::MutableBorrow
            },
        );
    }
    if matches!(
        place.shared_borrowable,
        CapabilityAnswer::Proven(PlaceCapabilityProof::SharedBorrowable)
    ) {
        return Ok(ValueForm::SharedBorrow);
    }
    if matches!(
        place.movable,
        CapabilityAnswer::Proven(PlaceCapabilityProof::Movable)
    ) {
        return Ok(ValueForm::Moved);
    }
    if matches!(
        place.readable,
        CapabilityAnswer::Proven(PlaceCapabilityProof::Readable)
    ) {
        return Ok(ValueForm::Owned);
    }
    Err(first_reason(&[
        place.duplicate_then_own.clone(),
        place.mutably_borrowable.clone(),
        place.shared_borrowable.clone(),
        place.movable.clone(),
        place.readable.clone(),
    ]))
}

fn first_reason(answers: &[PlaceCapabilityAnswer]) -> CapabilityReason {
    answers
        .iter()
        .find_map(radix_types::CapabilityAnswer::reason)
        .unwrap_or(CapabilityReason::MissingFact)
}

/// Decide width/capacity/rank/dimension/tuple fidelity (R-PLAN-05).
///
/// An unspecified observable index fails closed at every planned boundary.
/// Erase requires a proven closed world; unknown visibility keeps the
/// distinction in the Rust type (preserve) rather than guessing.
fn decide_index_fidelity(
    answer: &TypeCapabilityAnswer,
    visibility: ItemVisibility,
) -> IndexFidelity {
    match answer {
        CapabilityAnswer::Proven(TypeCapabilityProof::SolvedIndexedIdentity(identity)) => {
            let identity = Box::new(identity.clone());
            if visibility.is_closed_world() {
                IndexFidelity::ClosedWorldErase(identity)
            } else if visibility == ItemVisibility::Package {
                IndexFidelity::CheckedBoundary(identity)
            } else {
                IndexFidelity::Preserve(identity)
            }
        }
        CapabilityAnswer::Rejected(reason) => IndexFidelity::Unsupported(*reason),
        CapabilityAnswer::Proven(_) => {
            IndexFidelity::Unsupported(CapabilityReason::UnsupportedRepresentation)
        }
    }
}

/// Decide one requested conditional bound (R-PLAN-04).
///
/// A bound is planned only when every capability it preserves is proven for
/// the parameter; cross-dependencies hold (`Copy` needs duplication too,
/// `Hash` needs equality too — equality alone never authorizes `Hash`).
fn decide_generic_bound(
    summary: &TypeCapabilitySummary,
    bound: ConditionalBound,
) -> GenericBoundDecision {
    use ConditionalBound as B;
    let required: &[(TypeCapabilityKind, &TypeCapabilityAnswer)] = &[
        (TypeCapabilityKind::Transferable, &summary.transferable),
        (
            TypeCapabilityKind::ExplicitlyDuplicable,
            &summary.explicitly_duplicable,
        ),
        (
            TypeCapabilityKind::TriviallyDuplicable,
            &summary.trivially_duplicable,
        ),
        (TypeCapabilityKind::StrictEquality, &summary.strict_equality),
        (
            TypeCapabilityKind::ReflexiveEquality,
            &summary.reflexive_equality,
        ),
        (
            TypeCapabilityKind::CanonicalHashEligibility,
            &summary.canonical_hash_eligibility,
        ),
    ];
    let needed: &[TypeCapabilityKind] = match bound {
        B::Clone => &[TypeCapabilityKind::ExplicitlyDuplicable],
        B::Copy => &[
            TypeCapabilityKind::ExplicitlyDuplicable,
            TypeCapabilityKind::TriviallyDuplicable,
        ],
        B::PartialEq => &[TypeCapabilityKind::StrictEquality],
        B::Eq => &[TypeCapabilityKind::ReflexiveEquality],
        B::Hash => &[
            TypeCapabilityKind::StrictEquality,
            TypeCapabilityKind::CanonicalHashEligibility,
        ],
    };
    for kind in needed {
        let answer = required
            .iter()
            .find(|(candidate, _)| candidate == kind)
            .map_or(
                &CapabilityAnswer::Rejected(CapabilityReason::MissingFact),
                |(_, a)| a,
            );
        if let CapabilityAnswer::Rejected(reason) = answer {
            return GenericBoundDecision::BoundRefused {
                bound,
                reason: *reason,
            };
        }
    }
    GenericBoundDecision::BoundProven(bound)
}

/// Carrier-side `Debug` eligibility: no Faber semantic law names it, so the
/// decision is target-owned. Closure carriers are not `Debug`; error,
/// inference, and generic subjects fail closed instead of guessing.
fn carrier_supports_debug(
    ty: TypeId,
    types: &TypeTable,
    visiting: &mut Vec<TypeId>,
) -> Result<(), CapabilityReason> {
    if visiting.contains(&ty) {
        return Err(CapabilityReason::UnsupportedRecursion);
    }
    match types.get(ty) {
        Type::Error => Err(CapabilityReason::Error),
        Type::TensorEdgePolicy(_) | Type::Func(_) | Type::Space(_) | Type::Point(_) => {
            Err(CapabilityReason::UnsupportedRepresentation)
        }
        Type::Infer(_) | Type::InferUnion(_) | Type::MarkerHole { .. } => {
            Err(CapabilityReason::UnresolvedInference)
        }
        Type::Param(_)
        | Type::SymbolicFloat { .. }
        | Type::SymbolicSigned { .. }
        | Type::SymbolicUnsigned { .. }
        | Type::SymbolicBits { .. }
        | Type::SymbolicDecimal { .. } => Err(CapabilityReason::UnconstrainedGeneric),
        Type::Alias(_, inner)
        | Type::Ref(_, inner)
        | Type::Option(inner)
        | Type::Array(inner)
        | Type::Queue(inner)
        | Type::Stack(inner)
        | Type::Heap { element: inner, .. }
        | Type::Set(inner)
        | Type::Promise(inner)
        | Type::Cursor(inner)
        | Type::Atomic(inner)
        | Type::Range(inner, _) => {
            visiting.push(ty);
            let result = carrier_supports_debug(*inner, types, visiting);
            visiting.pop();
            result
        }
        Type::BoundedArray { element, .. } | Type::RangedArray { element, .. }
        | Type::BoundedQueue { element, .. }
        | Type::BoundedStack { element, .. } => {
            visiting.push(ty);
            let result = carrier_supports_debug(*element, types, visiting);
            visiting.pop();
            result
        }
        Type::Map(k, v)
        | Type::Ledger(k, v)
        | Type::PromiseFailable(k, v)
        | Type::AsyncCursor(k, v) => {
            visiting.push(ty);
            let result = carrier_supports_debug(*k, types, visiting)
                .and_then(|()| carrier_supports_debug(*v, types, visiting));
            visiting.pop();
            result
        }
        Type::Tensor(k, _) | Type::Vector(k, _) | Type::Matrix(k, _) | Type::Sparse(k, _) => {
            visiting.push(ty);
            let result = carrier_supports_debug(*k, types, visiting);
            visiting.pop();
            result
        }
        Type::Record(fields) => {
            carrier_supports_debug_children(ty, fields.values(), types, visiting)
        }
        Type::Union(members) | Type::Tuple(members) | Type::Intersection(members) => {
            carrier_supports_debug_children(ty, members, types, visiting)
        }
        Type::Applied(base, args) => carrier_supports_debug_children(
            ty,
            std::iter::once(base).chain(args.iter().filter_map(|arg| match arg {
                radix_types::AppliedArg::Type(id) => Some(id),
                radix_types::AppliedArg::Size(_) | radix_types::AppliedArg::Policy(_) => None,
            })),
            types,
            visiting,
        ),
        // Nominal declarations carry their own derive rows; indexed buffers
        // and scalar widths are plain Rust carriers.
        Type::Struct(_)
        | Type::Enum(_)
        | Type::Interface(_)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. }
        | Type::BoundedBytes { .. }
        | Type::ModularWord(_)
        | Type::RangedInt { .. }
        | Type::WitnessRangedInt { .. }
        | Type::Bits(_)
        | Type::Pages { .. }
        | Type::SaturatingWord(_)
        // N7E-1: a scalar like the other widths; the Rust front door refuses
        // the cell before any plan is built.
        | Type::PolicyFloat(_, _)
        | Type::RangedFloat { .. }
        | Type::Complex(_)
        | Type::Rational
        | Type::Primitive(_)
        | Type::SizedNumeric(_, _)
        | Type::SizedInstant(_) => Ok(()),
    }
}

/// Recurse the `Debug` eligibility check over `ty`'s child types, failing on
/// the first child that is not `Debug`-eligible.
fn carrier_supports_debug_children<'a>(
    ty: TypeId,
    children: impl IntoIterator<Item = &'a TypeId>,
    types: &TypeTable,
    visiting: &mut Vec<TypeId>,
) -> Result<(), CapabilityReason> {
    visiting.push(ty);
    let mut result = Ok(());
    for child in children {
        result = carrier_supports_debug(*child, types, visiting);
        if result.is_err() {
            break;
        }
    }
    visiting.pop();
    result
}

/// Refine structured needs from planned decisions (R-PLAN-06).
///
/// A checked boundary revalidates erased indexed distinctions through the
/// runtime carrier, so it requires the runtime dependency and a structured
/// attribute on the owning type. Closed-world erase adds nothing.
fn refine_needs(plan: &mut RustRepresentationPlan) {
    for (ty, row) in &plan.types {
        if matches!(row.index_fidelity, IndexFidelity::CheckedBoundary(_)) {
            plan.needs.needs_faber_runtime = true;
            plan.attributes
                .insert(*ty, PlanAttribute::ValidateIndexedBoundary);
        }
    }
}
