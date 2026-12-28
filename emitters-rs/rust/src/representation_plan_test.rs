//! Focused planner tests (SCR-05): structured plan values, decided before
//! any source rendering. No rustc failure is a decision procedure here.

use crate::needs::RustNeeds;
use crate::representation_plan::{
    ConditionalBound, ConditionalBoundRequest, DeriveEligibility, FunctionBoundarySummary,
    GenericBoundDecision, IndexFidelity, ItemVisibility, PlaceUseSummary, PlanAttribute,
    RepresentationPlanInputs, ValueForm, build_representation_plan,
};
use radix_lexer::Symbol;
use radix_types::{
    CapabilityAnswer, CapabilityReason, DefId, EffectPosture, ExportVisibility, FuncSig,
    FunctionCapabilityProof, IndexId, Liveness, ParameterAccess, ParameterAccessPosture,
    PlaceCapabilityAnswer, PlaceCapabilityKind, PlaceCapabilityProof, RegionRelationship,
    RequiredRegionRelationships, ReturnedBorrowProvenance, SolvedIndexedIdentity, Type,
    TypeCapabilityAnswer, TypeCapabilityKind, TypeCapabilityProof, TypeCapabilitySummary, TypeId,
    TypeTable,
};

fn proven_type_summary(
    type_id: TypeId,
    set_proven: &[TypeCapabilityKind],
) -> TypeCapabilitySummary {
    let mut summary = TypeCapabilitySummary::missing(type_id);
    for kind in TypeCapabilityKind::ALL {
        if set_proven.contains(&kind) {
            let answer = match kind {
                TypeCapabilityKind::SolvedIndexedIdentity => CapabilityAnswer::proven(
                    TypeCapabilityProof::SolvedIndexedIdentity(SolvedIndexedIdentity {
                        width: None,
                        capacity: None,
                        rank: None,
                        dimensions: Vec::new(),
                        tuple_order: Vec::new(),
                        size_arguments: Vec::new(),
                    }),
                ),
                other => CapabilityAnswer::proven(match other {
                    TypeCapabilityKind::Transferable => TypeCapabilityProof::Transferable,
                    TypeCapabilityKind::ExplicitlyDuplicable => {
                        TypeCapabilityProof::ExplicitlyDuplicable
                    }
                    TypeCapabilityKind::TriviallyDuplicable => {
                        TypeCapabilityProof::TriviallyDuplicable
                    }
                    TypeCapabilityKind::StrictEquality => TypeCapabilityProof::StrictlyEqual,
                    TypeCapabilityKind::ReflexiveEquality => TypeCapabilityProof::ReflexivelyEqual,
                    TypeCapabilityKind::CanonicalHashEligibility => {
                        TypeCapabilityProof::CanonicalHashEligible
                    }
                    TypeCapabilityKind::Ordering => TypeCapabilityProof::Ordered,
                    TypeCapabilityKind::SolvedIndexedIdentity => unreachable!(),
                }),
            };
            *summary.capability_mut(kind) = answer;
        }
    }
    summary
}

trait CapabilitySetMut {
    fn capability_mut(&mut self, kind: TypeCapabilityKind) -> &mut TypeCapabilityAnswer;
}

impl CapabilitySetMut for TypeCapabilitySummary {
    fn capability_mut(&mut self, kind: TypeCapabilityKind) -> &mut TypeCapabilityAnswer {
        match kind {
            TypeCapabilityKind::Transferable => &mut self.transferable,
            TypeCapabilityKind::ExplicitlyDuplicable => &mut self.explicitly_duplicable,
            TypeCapabilityKind::TriviallyDuplicable => &mut self.trivially_duplicable,
            TypeCapabilityKind::StrictEquality => &mut self.strict_equality,
            TypeCapabilityKind::ReflexiveEquality => &mut self.reflexive_equality,
            TypeCapabilityKind::CanonicalHashEligibility => &mut self.canonical_hash_eligibility,
            TypeCapabilityKind::Ordering => &mut self.ordering,
            TypeCapabilityKind::SolvedIndexedIdentity => &mut self.solved_indexed_identity,
        }
    }
}

fn identity_with_sizes(type_id: TypeId, sizes: Vec<IndexId>) -> TypeCapabilitySummary {
    let mut summary = proven_type_summary(type_id, &[TypeCapabilityKind::SolvedIndexedIdentity]);
    summary.solved_indexed_identity = CapabilityAnswer::proven(
        TypeCapabilityProof::SolvedIndexedIdentity(SolvedIndexedIdentity {
            width: None,
            capacity: None,
            rank: None,
            dimensions: Vec::new(),
            tuple_order: Vec::new(),
            size_arguments: sizes,
        }),
    );
    summary
}

fn empty_table() -> TypeTable {
    TypeTable::new()
}

// ── R-PLAN-03: derives only when semantics and carrier both prove them ──────

#[test]
fn derives_require_their_own_semantic_proof() {
    let types = empty_table();
    let ty = TypeId(0);
    // Only strict equality proven.
    let summary = proven_type_summary(ty, &[TypeCapabilityKind::StrictEquality]);
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            types: vec![summary],
            ..Default::default()
        },
    );
    let row = &plan.types[&ty];
    assert_eq!(row.derives.partial_eq, DeriveEligibility::Eligible);
    assert_eq!(
        row.derives.clone,
        DeriveEligibility::Ineligible(CapabilityReason::MissingFact)
    );
    assert_eq!(
        row.derives.copy,
        DeriveEligibility::Ineligible(CapabilityReason::MissingFact)
    );
    assert_eq!(
        row.derives.eq,
        DeriveEligibility::Ineligible(CapabilityReason::MissingFact)
    );
}

#[test]
fn equality_alone_never_authorizes_hash() {
    let types = empty_table();
    let ty = TypeId(0);
    // Strict equality proven, hash eligibility not.
    let summary = proven_type_summary(ty, &[TypeCapabilityKind::StrictEquality]);
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            types: vec![summary],
            ..Default::default()
        },
    );
    assert_eq!(
        plan.types[&ty].derives.hash,
        DeriveEligibility::Ineligible(CapabilityReason::MissingFact)
    );
}

#[test]
fn hash_requires_both_hash_eligibility_and_strict_equality() {
    let types = empty_table();
    let ty = TypeId(0);
    let hash_only = proven_type_summary(ty, &[TypeCapabilityKind::CanonicalHashEligibility]);
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            types: vec![hash_only],
            ..Default::default()
        },
    );
    assert_eq!(
        plan.types[&ty].derives.hash,
        DeriveEligibility::Ineligible(CapabilityReason::MissingFact)
    );

    let both = proven_type_summary(
        ty,
        &[
            TypeCapabilityKind::CanonicalHashEligibility,
            TypeCapabilityKind::StrictEquality,
        ],
    );
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            types: vec![both],
            ..Default::default()
        },
    );
    assert_eq!(plan.types[&ty].derives.hash, DeriveEligibility::Eligible);
}

#[test]
fn copy_and_clone_stay_distinct() {
    let types = empty_table();
    let ty = TypeId(0);
    let explicit_only = proven_type_summary(ty, &[TypeCapabilityKind::ExplicitlyDuplicable]);
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            types: vec![explicit_only],
            ..Default::default()
        },
    );
    assert_eq!(plan.types[&ty].derives.clone, DeriveEligibility::Eligible);
    assert_eq!(
        plan.types[&ty].derives.copy,
        DeriveEligibility::Ineligible(CapabilityReason::MissingFact)
    );
}

#[test]
fn debug_fails_closed_on_closure_and_generic_carriers() {
    let mut types = empty_table();
    let func = types.intern(Type::Func(FuncSig {
        type_params: vec![],
        params: vec![],
        ret: TypeId(0),
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    }));
    let param = types.intern(Type::Param(Symbol(0)));
    let summary = |ty| proven_type_summary(ty, &[]);
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            types: vec![summary(func), summary(param)],
            ..Default::default()
        },
    );
    assert_eq!(
        plan.types[&func].derives.debug,
        DeriveEligibility::Ineligible(CapabilityReason::UnsupportedRepresentation)
    );
    assert_eq!(
        plan.types[&param].derives.debug,
        DeriveEligibility::Ineligible(CapabilityReason::UnconstrainedGeneric)
    );
}

// ── R-PLAN-05: preserve / checked / erase / refuse ───────────────────────────

#[test]
fn public_boundary_preserves_indexed_identity() {
    let types = empty_table();
    let ty = TypeId(0);
    let sizes = vec![IndexId(3), IndexId(7)];
    let summary = identity_with_sizes(ty, sizes.clone());
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            types: vec![summary],
            type_export: [(ty, ExportVisibility::Public)].into_iter().collect(),
            ..Default::default()
        },
    );
    let row = &plan.types[&ty];
    assert!(matches!(row.index_fidelity, IndexFidelity::Preserve(_)));
    assert_eq!(row.const_generics, sizes);
}

#[test]
fn package_boundary_checks_and_needs_runtime_with_attribute() {
    let types = empty_table();
    let ty = TypeId(0);
    let summary = identity_with_sizes(ty, vec![]);
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            types: vec![summary],
            type_export: [(ty, ExportVisibility::Package)].into_iter().collect(),
            ..Default::default()
        },
    );
    assert!(matches!(
        plan.types[&ty].index_fidelity,
        IndexFidelity::CheckedBoundary(_)
    ));
    assert!(plan.needs.needs_faber_runtime);
    assert_eq!(
        plan.attributes.get(&ty),
        Some(&PlanAttribute::ValidateIndexedBoundary)
    );
}

#[test]
fn closed_world_erase_requires_module_private_visibility() {
    let types = empty_table();
    let ty = TypeId(0);
    let summary = identity_with_sizes(ty, vec![]);
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            types: vec![summary],
            type_export: [(ty, ExportVisibility::Module)].into_iter().collect(),
            ..Default::default()
        },
    );
    let row = &plan.types[&ty];
    assert!(matches!(
        row.index_fidelity,
        IndexFidelity::ClosedWorldErase(_)
    ));
    assert!(row.const_generics.is_empty());
    assert!(!plan.needs.needs_faber_runtime);
}

#[test]
fn unknown_visibility_refuses_erase_and_preserves_instead() {
    let types = empty_table();
    let ty = TypeId(0);
    let summary = identity_with_sizes(ty, vec![]);
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            types: vec![summary],
            ..Default::default()
        },
    );
    assert!(matches!(
        plan.types[&ty].index_fidelity,
        IndexFidelity::Preserve(_)
    ));
}

#[test]
fn unspecified_observable_index_fails_closed() {
    let types = empty_table();
    let ty = TypeId(0);
    let mut summary = TypeCapabilitySummary::missing(ty);
    summary.solved_indexed_identity =
        CapabilityAnswer::Rejected(CapabilityReason::UnspecifiedObservableIndex);
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            types: vec![summary],
            ..Default::default()
        },
    );
    assert_eq!(
        plan.types[&ty].index_fidelity,
        IndexFidelity::Unsupported(CapabilityReason::UnspecifiedObservableIndex)
    );
}

// ── R-PLAN-04: conditional bounds and const generics ────────────────────────

#[test]
fn conditional_bound_requires_proven_capability() {
    let types = empty_table();
    let param = TypeId(0);
    let _unproven = TypeCapabilitySummary::missing(param);
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            conditional_bounds: vec![ConditionalBoundRequest {
                parameter: param,
                bound: ConditionalBound::Clone,
            }],
            ..Default::default()
        },
    );
    assert_eq!(
        plan.types[&param].generic_bounds,
        vec![GenericBoundDecision::BoundRefused {
            bound: ConditionalBound::Clone,
            reason: CapabilityReason::MissingFact,
        }]
    );
}

#[test]
fn copy_bound_requires_trivial_duplication_too() {
    let types = empty_table();
    let param = TypeId(0);
    let explicit_only = proven_type_summary(param, &[TypeCapabilityKind::ExplicitlyDuplicable]);
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            types: vec![explicit_only],
            conditional_bounds: vec![ConditionalBoundRequest {
                parameter: param,
                bound: ConditionalBound::Copy,
            }],
            ..Default::default()
        },
    );
    assert!(matches!(
        plan.types[&param].generic_bounds[0],
        GenericBoundDecision::BoundRefused { .. }
    ));

    let both = proven_type_summary(
        param,
        &[
            TypeCapabilityKind::ExplicitlyDuplicable,
            TypeCapabilityKind::TriviallyDuplicable,
        ],
    );
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            types: vec![both],
            conditional_bounds: vec![ConditionalBoundRequest {
                parameter: param,
                bound: ConditionalBound::Copy,
            }],
            ..Default::default()
        },
    );
    assert_eq!(
        plan.types[&param].generic_bounds,
        vec![GenericBoundDecision::BoundProven(ConditionalBound::Copy)]
    );
}

#[test]
fn hash_bound_requires_equality_too() {
    let types = empty_table();
    let param = TypeId(0);
    let hash_only = proven_type_summary(param, &[TypeCapabilityKind::CanonicalHashEligibility]);
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            types: vec![hash_only],
            conditional_bounds: vec![ConditionalBoundRequest {
                parameter: param,
                bound: ConditionalBound::Hash,
            }],
            ..Default::default()
        },
    );
    assert!(matches!(
        plan.types[&param].generic_bounds[0],
        GenericBoundDecision::BoundRefused { .. }
    ));
}

// ── R-PLAN-01: value forms ──────────────────────────────────────────────────

fn place(hir_id: u32, set: &[(PlaceCapabilityKind, PlaceCapabilityAnswer)]) -> PlaceUseSummary {
    let mut summary = PlaceUseSummary {
        hir_id: radix_hir::HirId(hir_id),
        source_type: None,
        readable: CapabilityAnswer::missing_fact(),
        writable: CapabilityAnswer::missing_fact(),
        mutable: CapabilityAnswer::missing_fact(),
        movable: CapabilityAnswer::missing_fact(),
        shared_borrowable: CapabilityAnswer::missing_fact(),
        mutably_borrowable: CapabilityAnswer::missing_fact(),
        duplicate_then_own: CapabilityAnswer::missing_fact(),
        liveness_at_use: CapabilityAnswer::missing_fact(),
    };
    for (kind, answer) in set {
        let slot = match kind {
            PlaceCapabilityKind::Readable => &mut summary.readable,
            PlaceCapabilityKind::Writable => &mut summary.writable,
            PlaceCapabilityKind::Mutable => &mut summary.mutable,
            PlaceCapabilityKind::Movable => &mut summary.movable,
            PlaceCapabilityKind::SharedBorrowable => &mut summary.shared_borrowable,
            PlaceCapabilityKind::MutablyBorrowable => &mut summary.mutably_borrowable,
            PlaceCapabilityKind::DuplicateThenOwn => &mut summary.duplicate_then_own,
            PlaceCapabilityKind::LivenessAtUse => &mut summary.liveness_at_use,
        };
        *slot = answer.clone();
    }
    summary
}

fn proven_place(kind: PlaceCapabilityProof) -> PlaceCapabilityAnswer {
    CapabilityAnswer::proven(kind)
}

#[test]
fn duplicate_then_own_splits_copied_and_cloned_by_type_law() {
    let types = empty_table();
    let trivial_ty = TypeId(1);
    let explicit_ty = TypeId(2);
    let mut trivial_place = place(1, &[]);
    trivial_place.duplicate_then_own = proven_place(PlaceCapabilityProof::DuplicateThenOwn);
    trivial_place.source_type = Some(trivial_ty);
    let mut explicit_place = place(2, &[]);
    explicit_place.duplicate_then_own = proven_place(PlaceCapabilityProof::DuplicateThenOwn);
    explicit_place.source_type = Some(explicit_ty);
    let trivial_type = proven_type_summary(trivial_ty, &[TypeCapabilityKind::TriviallyDuplicable]);
    let explicit_type =
        proven_type_summary(explicit_ty, &[TypeCapabilityKind::ExplicitlyDuplicable]);
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            types: vec![trivial_type, explicit_type],
            places: vec![trivial_place, explicit_place],
            ..Default::default()
        },
    );
    assert_eq!(
        plan.places[&radix_hir::HirId(1)].form,
        Ok(ValueForm::Copied)
    );
    assert_eq!(
        plan.places[&radix_hir::HirId(2)].form,
        Ok(ValueForm::Cloned)
    );
}

#[test]
fn live_source_mutable_borrow_plans_reborrow() {
    let types = empty_table();
    let mut site = place(3, &[]);
    site.mutably_borrowable = proven_place(PlaceCapabilityProof::MutablyBorrowable);
    site.liveness_at_use = proven_place(PlaceCapabilityProof::Liveness(Liveness::Live));
    let dead_site = {
        let mut dead = place(4, &[]);
        dead.mutably_borrowable = proven_place(PlaceCapabilityProof::MutablyBorrowable);
        dead.liveness_at_use = proven_place(PlaceCapabilityProof::Liveness(Liveness::Dead));
        dead
    };
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            places: vec![site, dead_site],
            ..Default::default()
        },
    );
    assert_eq!(
        plan.places[&radix_hir::HirId(3)].form,
        Ok(ValueForm::Reborrowed)
    );
    assert_eq!(
        plan.places[&radix_hir::HirId(4)].form,
        Ok(ValueForm::MutableBorrow)
    );
}

#[test]
fn shared_borrow_move_and_owned_forms_stay_distinct() {
    let types = empty_table();
    let shared = {
        let mut s = place(5, &[]);
        s.shared_borrowable = proven_place(PlaceCapabilityProof::SharedBorrowable);
        s
    };
    let moved = {
        let mut s = place(6, &[]);
        s.movable = proven_place(PlaceCapabilityProof::Movable);
        s
    };
    let owned = {
        let mut s = place(7, &[]);
        s.readable = proven_place(PlaceCapabilityProof::Readable);
        s
    };
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            places: vec![shared, moved, owned],
            ..Default::default()
        },
    );
    assert_eq!(
        plan.places[&radix_hir::HirId(5)].form,
        Ok(ValueForm::SharedBorrow)
    );
    assert_eq!(plan.places[&radix_hir::HirId(6)].form, Ok(ValueForm::Moved));
    assert_eq!(plan.places[&radix_hir::HirId(7)].form, Ok(ValueForm::Owned));
}

#[test]
fn undecided_site_fails_closed_with_classified_reason() {
    let types = empty_table();
    let site = place(8, &[]);
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            places: vec![site],
            ..Default::default()
        },
    );
    assert_eq!(
        plan.places[&radix_hir::HirId(8)].form,
        Err(CapabilityReason::MissingFact)
    );
}

// ── R-PLAN-02 / R-PLAN-07: signature lifetimes and visibility ───────────────

fn function_summary(def_id: u32) -> FunctionBoundarySummary {
    FunctionBoundarySummary {
        def_id: DefId(def_id),
        parameter_access_posture: CapabilityAnswer::proven(
            FunctionCapabilityProof::ParameterAccess(vec![ParameterAccess {
                parameter: DefId(def_id + 1),
                posture: ParameterAccessPosture::Shared,
            }]),
        ),
        capture_posture: CapabilityAnswer::missing_fact(),
        effects_and_alternate_exit: CapabilityAnswer::proven(FunctionCapabilityProof::Effects(
            EffectPosture {
                may_fail: false,
                may_suspend: false,
                is_generator: false,
                has_alternate_exit: false,
            },
        )),
        returned_borrow_provenance: CapabilityAnswer::proven(
            FunctionCapabilityProof::ReturnedBorrow(ReturnedBorrowProvenance::Parameter(DefId(
                def_id + 1,
            ))),
        ),
        required_region_relationships: CapabilityAnswer::proven(
            FunctionCapabilityProof::RequiredRegions(RequiredRegionRelationships {
                relationships: vec![RegionRelationship {
                    from: DefId(def_id + 1),
                    to: DefId(def_id),
                }],
            }),
        ),
        exported_visibility: CapabilityAnswer::proven(FunctionCapabilityProof::ExportedVisibility(
            ExportVisibility::Public,
        )),
    }
}

#[test]
fn signature_lifetimes_come_from_provenance_not_spelling() {
    let types = empty_table();
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            functions: vec![function_summary(10)],
            ..Default::default()
        },
    );
    let row = &plan.functions[&DefId(10)];
    assert_eq!(
        row.signature_lifetimes.returned_borrow,
        Ok(ReturnedBorrowProvenance::Parameter(DefId(11)))
    );
    assert_eq!(
        row.signature_lifetimes.required_relationships,
        Ok(vec![RegionRelationship {
            from: DefId(11),
            to: DefId(10)
        }])
    );
    assert_eq!(row.visibility, ItemVisibility::Public);
    assert_eq!(row.parameter_forms.len(), 1);
    assert_eq!(row.parameter_forms[0].form, Ok(ValueForm::SharedBorrow));
}

#[test]
fn absent_provenance_fails_closed_not_defaulted() {
    let types = empty_table();
    let mut summary = function_summary(20);
    summary.returned_borrow_provenance = CapabilityAnswer::missing_fact();
    summary.exported_visibility = CapabilityAnswer::missing_fact();
    summary.parameter_access_posture = CapabilityAnswer::missing_fact();
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            functions: vec![summary],
            ..Default::default()
        },
    );
    let row = &plan.functions[&DefId(20)];
    assert_eq!(
        row.signature_lifetimes.returned_borrow,
        Err(CapabilityReason::MissingFact)
    );
    assert_eq!(
        row.visibility,
        ItemVisibility::Unknown(CapabilityReason::MissingFact)
    );
    assert_eq!(
        row.parameter_access_reason,
        Some(CapabilityReason::MissingFact)
    );
    assert!(row.parameter_forms.is_empty());
}

#[test]
fn visibility_tiers_map_to_boundary_classes() {
    let types = empty_table();
    for (export, expected) in [
        (ExportVisibility::Public, ItemVisibility::Public),
        (ExportVisibility::Package, ItemVisibility::Package),
        (ExportVisibility::Module, ItemVisibility::ModulePrivate),
    ] {
        let mut summary = function_summary(30);
        summary.exported_visibility =
            CapabilityAnswer::proven(FunctionCapabilityProof::ExportedVisibility(export));
        let plan = build_representation_plan(
            &types,
            RepresentationPlanInputs {
                functions: vec![summary],
                ..Default::default()
            },
        );
        assert_eq!(plan.functions[&DefId(30)].visibility, expected);
    }
}

// ── R-PLAN-06: structured needs ─────────────────────────────────────────────

#[test]
fn base_needs_pass_through_untouched_when_no_decision_refines_them() {
    let types = empty_table();
    let mut needs = RustNeeds::default();
    needs.imports.insert("std::collections::HashMap".to_owned());
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            needs: needs.clone(),
            ..Default::default()
        },
    );
    assert_eq!(plan.needs, needs);
    assert!(plan.attributes.is_empty());
}

#[test]
fn dead_movable_source_precedes_duplication() {
    let types = empty_table();
    let mut dead = place(101, &[]);
    dead.duplicate_then_own = proven_place(PlaceCapabilityProof::DuplicateThenOwn);
    dead.movable = proven_place(PlaceCapabilityProof::Movable);
    dead.liveness_at_use = proven_place(PlaceCapabilityProof::Liveness(Liveness::Dead));
    let mut live = dead.clone();
    live.hir_id = radix_hir::HirId(102);
    live.liveness_at_use = proven_place(PlaceCapabilityProof::Liveness(Liveness::Live));
    let plan = build_representation_plan(
        &types,
        RepresentationPlanInputs {
            places: vec![dead, live],
            ..Default::default()
        },
    );
    assert_eq!(
        plan.places[&radix_hir::HirId(101)].form,
        Ok(ValueForm::Moved)
    );
    assert_eq!(
        plan.places[&radix_hir::HirId(102)].form,
        Ok(ValueForm::Cloned)
    );
}
