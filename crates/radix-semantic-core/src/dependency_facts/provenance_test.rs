//! Tests for dependency-fact provenance stamps, fail-closed omission checks,
//! and collision-safe `DefId` remapping.

use super::provenance::{
    DependencyEvidenceOrigin, DependencyFactInvalidation, DependencyFactProvenance,
    GAP_IMPORTED_AD_ROUTES, ValidatedDependencyFacts, hash_provider_revisions,
};
use super::remap::{
    REMAP_OWNER_COLLISION_REASON, REMAP_TARGET_COLLISION_REASON, remap_dependency_facts,
};
use super::routes::{
    HostContractFact, HostContractOrigin, LocalHandlerDeclaration, LocalHandlerRegistration,
    RouteIdentity,
};
use super::table::{
    DependencyFactTable, ImportBindingKind, ImportDeclarationFact, NestedCallableMetadata,
    OpenCallableKind, OpenCallableSet,
};
use super::type_refs::{TypeDemandRole, TypeDependencyFact};
use super::types::{
    DependencyEdge, DependencyEdgeKind, DependencyModuleKey, DependencyOwner, DependencyPhase,
    DependencyTarget, EvidenceStatus, IncompleteEvidenceReason,
};
use radix_hir::DefId;

fn live_provenance(unit_module: DependencyModuleKey) -> DependencyFactProvenance {
    DependencyFactProvenance {
        unit_module,
        analysis_stamp: 7,
        module_revision: "mod-rev-abc".to_owned(),
        provider_revision: hash_provider_revisions(&[("./a".to_owned(), "rev-1".to_owned())]),
        type_arena_revision: "ty-rev-xyz".to_owned(),
        origin: DependencyEvidenceOrigin::Live,
        presentation_attached: true,
        irrecoverable_gaps: Default::default(),
    }
}

#[test]
fn default_missing_and_gap_bearing_evidence_never_authorizes_omission() {
    let unit = DependencyModuleKey::LocalUnit;
    let owner = DependencyOwner::Function(DefId(1));

    let empty = ValidatedDependencyFacts::empty_unverified(unit.clone());
    let expected = live_provenance(unit.clone());
    assert_eq!(
        empty.validate_against(&expected),
        Err(DependencyFactInvalidation::DefaultOrEmptyEvidence)
    );
    assert!(!empty.can_authorize_omission(&owner, &expected));

    let mut table = DependencyFactTable::new(unit.clone());
    table.entry_row(owner.clone()); // present, Complete, empty

    let cases = [
        ("zero_stamp", {
            let mut p = live_provenance(unit.clone());
            p.analysis_stamp = 0;
            p
        }),
        ("empty_module_rev", {
            let mut p = live_provenance(unit.clone());
            p.module_revision.clear();
            p
        }),
        ("empty_provider_rev", {
            let mut p = live_provenance(unit.clone());
            p.provider_revision.clear();
            p
        }),
        ("empty_type_rev", {
            let mut p = live_provenance(unit.clone());
            p.type_arena_revision.clear();
            p
        }),
        ("no_presentation", {
            let mut p = live_provenance(unit.clone());
            p.presentation_attached = false;
            p
        }),
        ("reloaded_origin", {
            let mut p = live_provenance(unit.clone());
            p.origin = DependencyEvidenceOrigin::ReloadedSnapshot;
            p
        }),
        ("unverified_gap", {
            let mut p = live_provenance(unit.clone());
            p.record_gap(GAP_IMPORTED_AD_ROUTES);
            p
        }),
    ];

    for (label, prov) in cases {
        let wrapped = ValidatedDependencyFacts::from_table(table.clone(), prov.clone());
        assert!(
            !wrapped.can_authorize_omission(&owner, &prov),
            "{label} must fail closed even when self-matching"
        );
        assert!(
            !wrapped.can_authorize_omission(&owner, &expected),
            "{label} must fail closed against live expected provenance"
        );
    }
}

#[test]
fn live_gap_free_provenance_authorizes_only_verified_empty_present_owners() {
    let unit = DependencyModuleKey::LocalUnit;
    let prov = live_provenance(unit.clone());
    let empty_owner = DependencyOwner::Function(DefId(1));
    let missing_owner = DependencyOwner::Function(DefId(2));
    let incomplete_owner = DependencyOwner::Function(DefId(3));
    let nonempty_owner = DependencyOwner::Function(DefId(4));

    let mut table = DependencyFactTable::new(unit);
    table.entry_row(empty_owner.clone());
    table
        .entry_row(incomplete_owner.clone())
        .mark_incomplete(IncompleteEvidenceReason::IndirectCall);
    table.entry_row(nonempty_owner.clone()).insert_edge(
        DependencyEdge {
            target: DependencyTarget {
                module: DependencyModuleKey::LocalUnit,
                local_def: Some(DefId(9)),
                portable_key: None,
                decl_kind: None,
                member_name: None,
                namespace_binding: None,
            },
            kind: DependencyEdgeKind::DirectCall,
            phase: DependencyPhase::Runtime,
        },
        false,
    );

    let facts = ValidatedDependencyFacts::from_table(table, prov.clone());
    assert!(facts.can_authorize_omission(&empty_owner, &prov));
    assert!(!facts.can_authorize_omission(&missing_owner, &prov));
    assert!(!facts.can_authorize_omission(&incomplete_owner, &prov));
    assert!(!facts.can_authorize_omission(&nonempty_owner, &prov));
}

#[test]
fn validation_reports_exact_invalidation_for_every_dimension() {
    let unit = DependencyModuleKey::LocalUnit;
    let base = live_provenance(unit.clone());
    let wrapped =
        ValidatedDependencyFacts::from_table(DependencyFactTable::new(unit.clone()), base.clone());
    assert!(wrapped.validate_against(&base).is_ok());

    let mut other_mod = base.clone();
    other_mod.unit_module = DependencyModuleKey::Package {
        product: "app".to_owned(),
        module_path: vec!["main".to_owned()],
    };
    assert_eq!(
        wrapped.validate_against(&other_mod),
        Err(DependencyFactInvalidation::ModuleMismatch {
            expected: other_mod.unit_module,
            found: unit,
        })
    );

    let mut other_stamp = base.clone();
    other_stamp.analysis_stamp = 99;
    assert_eq!(
        wrapped.validate_against(&other_stamp),
        Err(DependencyFactInvalidation::AnalysisStampMismatch {
            expected: 99,
            found: 7
        })
    );

    let mut other_mod_rev = base.clone();
    other_mod_rev.module_revision = "mod-rev-changed".to_owned();
    assert_eq!(
        wrapped.validate_against(&other_mod_rev),
        Err(DependencyFactInvalidation::ModuleRevisionMismatch)
    );

    let mut other_prov_rev = base.clone();
    other_prov_rev.provider_revision = "prov-rev-changed".to_owned();
    assert_eq!(
        wrapped.validate_against(&other_prov_rev),
        Err(DependencyFactInvalidation::ProviderRevisionMismatch)
    );

    let mut other_ty_rev = base.clone();
    other_ty_rev.type_arena_revision = "ty-rev-changed".to_owned();
    assert_eq!(
        wrapped.validate_against(&other_ty_rev),
        Err(DependencyFactInvalidation::TypeArenaRevisionMismatch)
    );

    let mut other_origin = base.clone();
    other_origin.origin = DependencyEvidenceOrigin::ReloadedSnapshot;
    assert_eq!(
        wrapped.validate_against(&other_origin),
        Err(DependencyFactInvalidation::OriginMismatch {
            expected: DependencyEvidenceOrigin::ReloadedSnapshot,
            found: DependencyEvidenceOrigin::Live,
        })
    );

    let mut other_pres = base.clone();
    other_pres.presentation_attached = false;
    assert_eq!(
        wrapped.validate_against(&other_pres),
        Err(DependencyFactInvalidation::PresentationMismatch {
            expected: false,
            found: true,
        })
    );

    let mut other_gap = base;
    other_gap.record_gap(GAP_IMPORTED_AD_ROUTES);
    assert_eq!(
        wrapped.validate_against(&other_gap),
        Err(DependencyFactInvalidation::GapMismatch)
    );
}

#[test]
fn remap_preserves_colliding_cross_module_def_ids_and_rewrites_nested_keys() {
    let mod_a = DependencyModuleKey::Package {
        product: "app".to_owned(),
        module_path: vec!["a".to_owned()],
    };
    let mod_b = DependencyModuleKey::Package {
        product: "app".to_owned(),
        module_path: vec!["b".to_owned()],
    };
    let new_unit = DependencyModuleKey::Package {
        product: "app".to_owned(),
        module_path: vec!["main_remapped".to_owned()],
    };

    let mut table = DependencyFactTable::new(DependencyModuleKey::LocalUnit);
    let fn_owner = DependencyOwner::Function(DefId(7));
    let nested_owner = DependencyOwner::NestedCallable {
        parent: Box::new(fn_owner.clone()),
        ordinal: 0,
    };

    let row = table.entry_row(fn_owner.clone());
    row.record_namespace_binding_use(DefId(7));
    for (module, kind) in [
        (
            DependencyModuleKey::LocalUnit,
            DependencyEdgeKind::DirectCall,
        ),
        (mod_a.clone(), DependencyEdgeKind::ImportedMemberUse),
        (mod_b.clone(), DependencyEdgeKind::ImportedMemberUse),
    ] {
        row.insert_edge(
            DependencyEdge {
                target: DependencyTarget {
                    module,
                    local_def: Some(DefId(7)),
                    portable_key: None,
                    decl_kind: None,
                    member_name: None,
                    namespace_binding: Some(DefId(7)),
                },
                kind,
                phase: DependencyPhase::Runtime,
            },
            false,
        );
    }
    row.insert_edge(
        DependencyEdge {
            target: DependencyTarget {
                module: DependencyModuleKey::LocalUnit,
                local_def: None,
                portable_key: Some("fn:7::closure:0".to_owned()),
                decl_kind: Some("nested_callable".to_owned()),
                member_name: None,
                namespace_binding: None,
            },
            kind: DependencyEdgeKind::ClosureConstruct,
            phase: DependencyPhase::Runtime,
        },
        false,
    );
    row.open_callables.insert(OpenCallableSet {
        kind: OpenCallableKind::DynamicFunctionValue {
            binding: Some(DefId(7)),
        },
        reason: "local param".to_owned(),
        candidates: vec![],
        inside_handled_region: false,
    });
    row.insert_type_demand(TypeDependencyFact {
        target: DependencyTarget {
            module: mod_a.clone(),
            local_def: Some(DefId(7)),
            portable_key: None,
            decl_kind: None,
            member_name: None,
            namespace_binding: None,
        },
        role: TypeDemandRole::TypeSignature,
        phase: DependencyPhase::CompileTime,
    });

    let nested_row = table.entry_row(nested_owner);
    nested_row.nested_callable = Some(NestedCallableMetadata {
        parent: fn_owner.clone(),
        ordinal: 0,
        captured_bindings: vec![DefId(7)],
        escapes_immediate_call: false,
    });

    table.imports.insert(ImportDeclarationFact {
        source_module: mod_a.clone(),
        specifier: "./a".to_owned(),
        binding_kind: ImportBindingKind::Namespace,
        local_def: Some(DefId(7)),
        exported_name: "a".to_owned(),
        local_alias: None,
        portable_key: None,
        target_native: None,
    });
    table.local_handlers.insert(LocalHandlerDeclaration {
        owner: fn_owner,
        def_id: DefId(7),
        route: RouteIdentity::from_spellings("app:x", "app:x"),
        registration: LocalHandlerRegistration::ExplicitRegistration,
        head_form: true,
        is_async: false,
        is_generator: false,
        overrides_local_external: false,
        implements_imported_external: false,
    });
    table.host_contracts.insert(HostContractFact {
        route: RouteIdentity::from_spellings("host:x", "host:x"),
        origin: HostContractOrigin::LocalExternalDeclaration,
        declaring_def: Some(DefId(7)),
        overridden_locally: false,
        is_async: false,
        is_generator: false,
        has_error_channel: false,
    });

    let remapped = remap_dependency_facts(&table, new_unit.clone(), |id| DefId(id.0 + 100));

    let new_fn = DependencyOwner::Function(DefId(107));
    let new_nested = DependencyOwner::NestedCallable {
        parent: Box::new(new_fn.clone()),
        ordinal: 0,
    };
    assert_eq!(remapped.unit_module, new_unit);
    let r_row = remapped.get(&new_fn).expect("remapped function row");
    assert!(r_row.is_complete(), "disjoint remap must stay complete");
    assert!(r_row.uses_namespace_binding(DefId(107)));

    let locals: Vec<_> = r_row
        .edges
        .keys()
        .filter_map(|e| Some((e.target.module.clone(), e.target.local_def?)))
        .collect();
    assert_eq!(locals.len(), 3);
    assert!(locals.contains(&(new_unit, DefId(107))));
    assert!(locals.contains(&(mod_a.clone(), DefId(107))));
    assert!(locals.contains(&(mod_b, DefId(107))));

    assert!(r_row.edges.keys().any(|e| {
        e.kind == DependencyEdgeKind::ClosureConstruct
            && e.target.portable_key.as_deref() == Some("fn:107::closure:0")
    }));
    assert!(r_row.open_callables.iter().any(|o| {
        matches!(
            o.kind,
            OpenCallableKind::DynamicFunctionValue {
                binding: Some(DefId(107))
            }
        )
    }));
    assert!(
        r_row
            .type_demands
            .iter()
            .any(|d| { d.target.module == mod_a && d.target.local_def == Some(DefId(107)) })
    );

    let r_nested = remapped.get(&new_nested).expect("remapped nested row");
    let meta = r_nested.nested_callable.as_ref().expect("nested metadata");
    assert_eq!(meta.parent, new_fn);
    assert_eq!(meta.captured_bindings, vec![DefId(107)]);

    assert!(
        remapped
            .imports
            .iter()
            .any(|i| i.local_def == Some(DefId(107)))
    );
    assert!(
        remapped
            .local_handlers
            .iter()
            .any(|h| h.def_id == DefId(107) && h.owner == new_fn)
    );
    assert!(
        remapped
            .host_contracts
            .iter()
            .any(|h| h.declaring_def == Some(DefId(107)))
    );
}

#[test]
fn remap_preserves_unused_imports_for_selective_and_namespace_bindings() {
    let mod_a = DependencyModuleKey::Package {
        product: "app".to_owned(),
        module_path: vec!["a".to_owned()],
    };
    let mut table = DependencyFactTable::new(DependencyModuleKey::LocalUnit);
    table.imports.insert(ImportDeclarationFact {
        source_module: mod_a.clone(),
        specifier: "./a".to_owned(),
        binding_kind: ImportBindingKind::Selective,
        local_def: Some(DefId(10)),
        exported_name: "used_fn".to_owned(),
        local_alias: Some("u".to_owned()),
        portable_key: Some("package::app::a::used_fn".to_owned()),
        target_native: None,
    });
    table.imports.insert(ImportDeclarationFact {
        source_module: mod_a.clone(),
        specifier: "./a".to_owned(),
        binding_kind: ImportBindingKind::Selective,
        local_def: Some(DefId(11)),
        exported_name: "unused_fn".to_owned(),
        local_alias: None,
        portable_key: Some("package::app::a::unused_fn".to_owned()),
        target_native: None,
    });
    table.imports.insert(ImportDeclarationFact {
        source_module: mod_a.clone(),
        specifier: "./a".to_owned(),
        binding_kind: ImportBindingKind::Namespace,
        local_def: Some(DefId(12)),
        exported_name: "ns".to_owned(),
        local_alias: None,
        portable_key: None,
        target_native: None,
    });
    let row = table.entry_row(DependencyOwner::Function(DefId(1)));
    row.record_namespace_binding_use(DefId(12));
    row.insert_edge(
        DependencyEdge {
            target: DependencyTarget {
                module: mod_a,
                local_def: Some(DefId(10)),
                portable_key: Some("package::app::a::used_fn".to_owned()),
                decl_kind: None,
                member_name: Some("used_fn".to_owned()),
                namespace_binding: None,
            },
            kind: DependencyEdgeKind::ImportedMemberUse,
            phase: DependencyPhase::Runtime,
        },
        false,
    );
    let unused_before: Vec<_> = table
        .unused_imports()
        .into_iter()
        .map(|d| d.exported_name.clone())
        .collect();
    assert_eq!(unused_before, vec!["unused_fn".to_owned()]);

    let remapped = remap_dependency_facts(&table, DependencyModuleKey::LocalUnit, |id| {
        DefId(id.0 + 500)
    });
    let unused_after: Vec<_> = remapped
        .unused_imports()
        .into_iter()
        .map(|d| d.exported_name.clone())
        .collect();
    assert_eq!(unused_after, unused_before);
}

#[test]
fn remap_marks_owner_and_target_collisions_incomplete() {
    let unit = DependencyModuleKey::LocalUnit;
    let mut table = DependencyFactTable::new(unit.clone());

    let mk_target = |id| DependencyTarget {
        module: unit.clone(),
        local_def: Some(DefId(id)),
        portable_key: None,
        decl_kind: None,
        member_name: None,
        namespace_binding: None,
    };

    table
        .entry_row(DependencyOwner::Function(DefId(1)))
        .insert_edge(
            DependencyEdge {
                target: mk_target(10),
                kind: DependencyEdgeKind::DirectCall,
                phase: DependencyPhase::Runtime,
            },
            false,
        );
    table
        .entry_row(DependencyOwner::Function(DefId(1)))
        .insert_edge(
            DependencyEdge {
                target: mk_target(11),
                kind: DependencyEdgeKind::DirectCall,
                phase: DependencyPhase::Runtime,
            },
            true,
        );
    table
        .entry_row(DependencyOwner::Function(DefId(2)))
        .insert_edge(
            DependencyEdge {
                target: mk_target(12),
                kind: DependencyEdgeKind::DirectCall,
                phase: DependencyPhase::Runtime,
            },
            true,
        );

    let collided = remap_dependency_facts(&table, unit.clone(), |id| match id.0 {
        1 | 2 => DefId(99),
        10 | 11 => DefId(500),
        other => DefId(other),
    });

    let merged = collided
        .get(&DependencyOwner::Function(DefId(99)))
        .expect("merged owner");
    match &merged.status {
        EvidenceStatus::Incomplete(reasons) => {
            assert!(reasons.contains(&IncompleteEvidenceReason::SkippedForm(
                REMAP_OWNER_COLLISION_REASON.to_owned()
            )));
            assert!(reasons.contains(&IncompleteEvidenceReason::SkippedForm(
                REMAP_TARGET_COLLISION_REASON.to_owned()
            )));
        }
        EvidenceStatus::Complete => panic!("collided remap must never remain Complete"),
    }
    assert_eq!(merged.edges.len(), 2);

    // Colliding used_namespace_bindings and captured_bindings must also mark incomplete.
    let mut ns_table = DependencyFactTable::new(unit.clone());
    let ns_owner = DependencyOwner::NestedCallable {
        parent: Box::new(DependencyOwner::Function(DefId(5))),
        ordinal: 0,
    };
    let ns_row = ns_table.entry_row(ns_owner.clone());
    ns_row.record_namespace_binding_use(DefId(20));
    ns_row.record_namespace_binding_use(DefId(21));
    ns_row.nested_callable = Some(NestedCallableMetadata {
        parent: DependencyOwner::Function(DefId(5)),
        ordinal: 0,
        captured_bindings: vec![DefId(30), DefId(31)],
        escapes_immediate_call: false,
    });
    let ns_collided = remap_dependency_facts(&ns_table, unit, |id| match id.0 {
        20 | 21 => DefId(200),
        30 | 31 => DefId(300),
        other => DefId(other),
    });
    let remapped_ns = ns_collided.get(&ns_owner).expect("remapped nested row");
    match &remapped_ns.status {
        EvidenceStatus::Incomplete(reasons) => {
            assert!(reasons.contains(&IncompleteEvidenceReason::SkippedForm(
                REMAP_TARGET_COLLISION_REASON.to_owned()
            )));
        }
        EvidenceStatus::Complete => panic!("colliding namespace/capture remap must fail closed"),
    }
}
