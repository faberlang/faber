use std::collections::BTreeMap;

use radix_module::codegen::Target;
use radix_module::driver::{AnalyzeRequest, Config, ModuleImportContract, Session, analyze_source};

use super::{
    CanonicalExportKey, CanonicalTargetDescriptor, ConsumerRefId, ImportedReferenceRecord,
    ImportedReferenceTable, LocalIdSpace, ProviderExportEntry, ProviderExportMap,
    ProviderModuleExports, RELOCATION_SCHEMA_VERSION, ReferenceBindingMode, RelocationDeclKind,
    RelocationEligibility, RelocationError, RelocationIneligibilityReason, RelocationMissReason,
    ResolvedBindingKind, SyntheticTargetKind, compute_contract_digest, resolve_relocations,
};
use crate::file_interface::extract_file_interface_with_identity;
use crate::ir_cache::{
    DeclarationSummary, LogicalModuleId, PackageInstanceId, PayloadDigest, PayloadEncoding,
    Sha256Hex,
};

fn pkg(name: &str, version: &str, source_id: &str) -> PackageInstanceId {
    PackageInstanceId::new(name, version, source_id).expect("valid package id")
}

fn mod_id(package: &PackageInstanceId, source_path: &str) -> LogicalModuleId {
    LogicalModuleId::new(package.clone(), source_path).expect("valid logical module id")
}

fn payload_digest(label: &[u8]) -> PayloadDigest {
    PayloadDigest::compute(label, PayloadEncoding::Text)
}

fn contract_digest(label: &[u8]) -> Sha256Hex {
    Sha256Hex::of_bytes(label)
}

fn reloc_entry(
    kind: RelocationDeclKind,
    owner_path: Vec<&str>,
    name: &str,
    disambiguator: Option<&str>,
    id_space: LocalIdSpace,
    local_id: u32,
    digest: Sha256Hex,
) -> ProviderExportEntry {
    ProviderExportEntry {
        declaration_kind: kind,
        owner_path: owner_path.into_iter().map(str::to_owned).collect(),
        canonical_name: name.to_owned(),
        disambiguator: disambiguator.map(str::to_owned),
        id_space,
        local_id,
        contract_digest: digest,
        synthetic_kind: None,
    }
}

fn reloc_descriptor(
    package: &PackageInstanceId,
    module: &LogicalModuleId,
    kind: RelocationDeclKind,
    owner_path: Vec<&str>,
    name: &str,
    disambiguator: Option<&str>,
    expected_contract_digest: Sha256Hex,
) -> CanonicalTargetDescriptor {
    CanonicalTargetDescriptor {
        provider_package: package.clone(),
        provider_module: module.clone(),
        declaration_kind: kind,
        owner_path: owner_path.into_iter().map(str::to_owned).collect(),
        canonical_name: name.to_owned(),
        disambiguator: disambiguator.map(str::to_owned),
        expected_contract_digest,
        synthetic_kind: None,
    }
}

fn analyze_latin(source: &str, path: &str) -> radix_module::driver::AnalyzedModule {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirRust),
    );
    analyze_source(
        &session,
        path,
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: ModuleImportContract::default(),
        },
    )
    .expect("analysis should succeed")
}

#[test]
fn colliding_numeric_ids_and_short_names_across_providers_never_alias() {
    let consumer_pkg = pkg("app", "0.1.0", "root");
    let consumer_mod = mod_id(&consumer_pkg, "src/main.fab");

    let pkg_a = pkg("geom", "1.0.0", "registry:a");
    let mod_a = mod_id(&pkg_a, "src/point.fab");
    let snap_a = payload_digest(b"provider-a-snapshot-v1");
    let point_a_digest = contract_digest(b"geom-a::Point{x:i64,y:i64}");
    let run_a_digest = contract_digest(b"geom-a::run()->i64");

    let pkg_b = pkg("geom", "1.0.0", "registry:b");
    let mod_b = mod_id(&pkg_b, "src/point.fab");
    let snap_b = payload_digest(b"provider-b-snapshot-v1");
    let point_b_digest = contract_digest(b"geom-b::Point{x:f64,y:f64}");
    let run_b_digest = contract_digest(b"geom-b::run()->f64");

    let mut provider_a = ProviderModuleExports::new(pkg_a.clone(), mod_a.clone(), snap_a.clone())
        .expect("provider a");
    provider_a
        .insert_export(reloc_entry(
            RelocationDeclKind::Struct,
            vec![],
            "Point",
            None,
            LocalIdSpace::DefId,
            7,
            point_a_digest.clone(),
        ))
        .expect("insert Point A");
    provider_a
        .insert_export(reloc_entry(
            RelocationDeclKind::Function,
            vec![],
            "run",
            None,
            LocalIdSpace::DefId,
            8,
            run_a_digest.clone(),
        ))
        .expect("insert run A");

    let mut provider_b = ProviderModuleExports::new(pkg_b.clone(), mod_b.clone(), snap_b.clone())
        .expect("provider b");
    provider_b
        .insert_export(reloc_entry(
            RelocationDeclKind::Struct,
            vec![],
            "Point",
            None,
            LocalIdSpace::DefId,
            7,
            point_b_digest.clone(),
        ))
        .expect("insert Point B");
    provider_b
        .insert_export(reloc_entry(
            RelocationDeclKind::Function,
            vec![],
            "run",
            None,
            LocalIdSpace::DefId,
            8,
            run_b_digest.clone(),
        ))
        .expect("insert run B");

    let mut providers = ProviderExportMap::new();
    providers.insert_provider(provider_a).expect("add A");
    providers.insert_provider(provider_b).expect("add B");

    // Unqualified numeric lookup MUST reject DefId(7) because two distinct providers carry it.
    let err = providers
        .reject_unqualified_numeric_id(&mod_a, ConsumerRefId::def_id(7))
        .expect_err("unqualified numeric lookup must reject collision");
    match err {
        RelocationMissReason::CollidingNumericIdRejected {
            id_space,
            numeric_id,
            expected_provider,
            colliding_providers,
        } => {
            assert_eq!(id_space, LocalIdSpace::DefId);
            assert_eq!(numeric_id, 7);
            assert_eq!(expected_provider, mod_a);
            assert_eq!(colliding_providers.len(), 2);
            assert!(colliding_providers.contains(&mod_a));
            assert!(colliding_providers.contains(&mod_b));
        }
        other => panic!("expected CollidingNumericIdRejected, got {other:?}"),
    }

    // Qualified references (both ExactSnapshot and Relocatable) resolve strictly to their provider.
    let table = ImportedReferenceTable::new(
        consumer_mod,
        vec![
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 101,
                import_alias: Some("pa".to_owned()),
                binding: ReferenceBindingMode::ExactSnapshot {
                    provider_package: pkg_a.clone(),
                    provider_module: mod_a.clone(),
                    provider_artifact_digest: snap_a,
                    provider_local_id: 7,
                },
            },
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 102,
                import_alias: Some("pb".to_owned()),
                binding: ReferenceBindingMode::ExactSnapshot {
                    provider_package: pkg_b.clone(),
                    provider_module: mod_b.clone(),
                    provider_artifact_digest: snap_b,
                    provider_local_id: 7,
                },
            },
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 103,
                import_alias: Some("pa".to_owned()),
                binding: ReferenceBindingMode::Relocatable(reloc_descriptor(
                    &pkg_a,
                    &mod_a,
                    RelocationDeclKind::Function,
                    vec![],
                    "run",
                    None,
                    run_a_digest,
                )),
            },
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 104,
                import_alias: Some("pb".to_owned()),
                binding: ReferenceBindingMode::Relocatable(reloc_descriptor(
                    &pkg_b,
                    &mod_b,
                    RelocationDeclKind::Function,
                    vec![],
                    "run",
                    None,
                    run_b_digest,
                )),
            },
        ],
    )
    .expect("build table");

    let resolved = resolve_relocations(&table, &providers).expect("resolve");
    assert!(resolved.is_complete());
    assert_eq!(
        resolved.target_location(ConsumerRefId::def_id(101)),
        Some((&mod_a, 7))
    );
    assert_eq!(
        resolved.target_location(ConsumerRefId::def_id(102)),
        Some((&mod_b, 7))
    );
    assert_eq!(
        resolved.target_location(ConsumerRefId::def_id(103)),
        Some((&mod_a, 8))
    );
    assert_eq!(
        resolved.target_location(ConsumerRefId::def_id(104)),
        Some((&mod_b, 8))
    );
    assert_eq!(
        resolved
            .get(ConsumerRefId::def_id(101))
            .map(|r| r.binding_kind),
        Some(ResolvedBindingKind::ExactSnapshot)
    );
    assert_eq!(
        resolved
            .get(ConsumerRefId::def_id(103))
            .map(|r| r.binding_kind),
        Some(ResolvedBindingKind::Relocated)
    );
    assert_ne!(
        resolved.get(ConsumerRefId::def_id(101)),
        resolved.get(ConsumerRefId::def_id(102))
    );
}

#[test]
fn two_import_aliases_to_same_provider_unify_to_one_canonical_identity() {
    let consumer_pkg = pkg("app", "0.1.0", "root");
    let consumer_mod = mod_id(&consumer_pkg, "src/main.fab");
    let lib_pkg = pkg("math", "2.0.0", "lock:deadbeef");
    let lib_mod = mod_id(&lib_pkg, "src/vec.fab");
    let snap = payload_digest(b"math-vec-v2");
    let fn_digest = contract_digest(b"math::dot(Vec,Vec)->f64");

    let descriptor_one = reloc_descriptor(
        &lib_pkg,
        &lib_mod,
        RelocationDeclKind::Function,
        vec![],
        "dot",
        None,
        fn_digest.clone(),
    );
    let descriptor_two = reloc_descriptor(
        &lib_pkg,
        &lib_mod,
        RelocationDeclKind::Function,
        vec![],
        "dot",
        None,
        fn_digest.clone(),
    );
    assert_eq!(descriptor_one, descriptor_two);
    assert_eq!(
        descriptor_one.canonical_label(),
        descriptor_two.canonical_label()
    );

    let table = ImportedReferenceTable::new(
        consumer_mod,
        vec![
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 21,
                import_alias: Some("alpha_math".to_owned()),
                binding: ReferenceBindingMode::Relocatable(descriptor_one),
            },
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 22,
                import_alias: Some("beta_math".to_owned()),
                binding: ReferenceBindingMode::Relocatable(descriptor_two),
            },
        ],
    )
    .expect("build alias table");

    assert_eq!(table.canonical_provider_modules().len(), 1);
    assert!(table.canonical_provider_modules().contains(&lib_mod));

    let mut provider =
        ProviderModuleExports::new(lib_pkg, lib_mod.clone(), snap).expect("provider");
    provider
        .insert_export(reloc_entry(
            RelocationDeclKind::Function,
            vec![],
            "dot",
            None,
            LocalIdSpace::DefId,
            42,
            fn_digest,
        ))
        .expect("insert dot");
    let mut providers = ProviderExportMap::new();
    providers.insert_provider(provider).expect("add provider");

    let resolved = resolve_relocations(&table, &providers).expect("resolve");
    assert!(resolved.is_complete());
    assert_eq!(
        resolved.get(ConsumerRefId::def_id(21)),
        resolved.get(ConsumerRefId::def_id(22))
    );
    assert_eq!(
        resolved.target_location(ConsumerRefId::def_id(21)),
        Some((&lib_mod, 42))
    );
}

#[test]
fn declaration_reordering_relocates_when_contract_digest_matches() {
    let consumer_pkg = pkg("app", "0.1.0", "root");
    let consumer_mod = mod_id(&consumer_pkg, "src/main.fab");
    let lib_pkg = pkg("util", "1.0.0", "local:util");
    let lib_mod = mod_id(&lib_pkg, "src/lib.fab");

    let src_v1 = r"@ publica
functio alpha(signatus x) → signatus {
    redde x + 1
}

@ publica
functio beta(signatus x) → signatus {
    redde x * 2
}
";
    // Reordered AND body changed, signatures unchanged!
    let src_v2 = r"@ publica
functio beta(signatus x) → signatus {
    redde x + x
}

@ publica
functio alpha(signatus x) → signatus {
    redde 1 + x
}
";
    // Signature changed for `beta`!
    let src_v3 = r"@ publica
functio beta(textus x) → textus {
    redde x
}

@ publica
functio alpha(signatus x) → signatus {
    redde 1 + x
}
";

    let build_provider = |src: &str, snap_tag: &[u8], alpha_id: u32, beta_id: u32| {
        let analyzed = analyze_latin(src, "src/lib.fab");
        let iface = extract_file_interface_with_identity(
            &analyzed,
            &["alpha".to_owned(), "beta".to_owned()],
            "src/lib.fab",
            None,
        )
        .expect("extract iface");
        let summary = DeclarationSummary::from_file_interface(lib_mod.clone(), &iface)
            .expect("build summary");
        let mut local_ids = BTreeMap::new();
        local_ids.insert(
            CanonicalExportKey::top_level(RelocationDeclKind::Function, "alpha"),
            ConsumerRefId::def_id(alpha_id),
        );
        local_ids.insert(
            CanonicalExportKey::top_level(RelocationDeclKind::Function, "beta"),
            ConsumerRefId::def_id(beta_id),
        );
        ProviderModuleExports::from_declaration_summary(
            &summary,
            payload_digest(snap_tag),
            &local_ids,
        )
        .expect("provider from summary")
    };

    // v1: alpha -> DefId(3), beta -> DefId(4)
    let provider_v1 = build_provider(src_v1, b"snap-v1", 3, 4);
    let alpha_digest = provider_v1
        .exports
        .iter()
        .find(|e| e.canonical_name == "alpha")
        .expect("alpha")
        .contract_digest
        .clone();
    let beta_digest = provider_v1
        .exports
        .iter()
        .find(|e| e.canonical_name == "beta")
        .expect("beta")
        .contract_digest
        .clone();

    let table = ImportedReferenceTable::new(
        consumer_mod,
        vec![
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 10,
                import_alias: Some("u".to_owned()),
                binding: ReferenceBindingMode::Relocatable(reloc_descriptor(
                    &lib_pkg,
                    &lib_mod,
                    RelocationDeclKind::Function,
                    vec![],
                    "alpha",
                    None,
                    alpha_digest.clone(),
                )),
            },
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 11,
                import_alias: Some("u".to_owned()),
                binding: ReferenceBindingMode::Relocatable(reloc_descriptor(
                    &lib_pkg,
                    &lib_mod,
                    RelocationDeclKind::Function,
                    vec![],
                    "beta",
                    None,
                    beta_digest.clone(),
                )),
            },
        ],
    )
    .expect("table");

    // v2: swapped numeric IDs (alpha -> DefId(4), beta -> DefId(3)) with matching contracts.
    let provider_v2 = build_provider(src_v2, b"snap-v2", 4, 3);
    let mut providers_v2 = ProviderExportMap::new();
    providers_v2
        .insert_provider(provider_v2)
        .expect("insert v2");

    let resolved_v2 = resolve_relocations(&table, &providers_v2).expect("resolve v2");
    assert!(resolved_v2.is_complete());
    assert_eq!(
        resolved_v2.target_location(ConsumerRefId::def_id(10)),
        Some((&lib_mod, 4))
    );
    assert_eq!(
        resolved_v2.target_location(ConsumerRefId::def_id(11)),
        Some((&lib_mod, 3))
    );

    // v3: `alpha` still matches and relocates; `beta`'s contract changed -> deterministic miss!
    let provider_v3 = build_provider(src_v3, b"snap-v3", 4, 3);
    let expected_new_beta_digest = provider_v3
        .exports
        .iter()
        .find(|e| e.canonical_name == "beta")
        .expect("beta v3")
        .contract_digest
        .clone();
    assert_ne!(beta_digest, expected_new_beta_digest);

    let mut providers_v3 = ProviderExportMap::new();
    providers_v3
        .insert_provider(provider_v3)
        .expect("insert v3");

    let resolved_v3 = resolve_relocations(&table, &providers_v3).expect("resolve v3");
    assert!(!resolved_v3.is_complete());
    assert_eq!(
        resolved_v3.target_location(ConsumerRefId::def_id(10)),
        Some((&lib_mod, 4))
    );
    assert_eq!(
        resolved_v3.miss(ConsumerRefId::def_id(11)),
        Some(&RelocationMissReason::ContractDigestMismatch {
            provider_module: lib_mod,
            expected: beta_digest,
            found: expected_new_beta_digest,
        })
    );
}

#[test]
fn enum_variant_relocates_and_unidentifiable_synthetic_fails_closed() {
    let consumer_pkg = pkg("app", "0.1.0", "root");
    let consumer_mod = mod_id(&consumer_pkg, "src/main.fab");
    let lib_pkg = pkg("model", "1.0.0", "local:model");
    let lib_mod = mod_id(&lib_pkg, "src/state.fab");
    let snap = payload_digest(b"model-snap-v2");

    let variant_digest = contract_digest(b"State::Ready{code:i64}");
    let companion_digest = contract_digest(b"loss::backward");
    let synth_digest = contract_digest(b"anon_synth_42");

    let variant_desc = CanonicalTargetDescriptor::enum_variant(
        lib_pkg.clone(),
        lib_mod.clone(),
        "State",
        "Ready",
        Some("tag=1".to_owned()),
        variant_digest.clone(),
    );
    assert_eq!(variant_desc.owner_path, vec!["State".to_owned()]);
    assert_eq!(variant_desc.declaration_kind, RelocationDeclKind::Variant);
    assert_eq!(variant_desc.eligibility(), RelocationEligibility::Eligible);

    let companion_desc = CanonicalTargetDescriptor {
        provider_package: lib_pkg.clone(),
        provider_module: lib_mod.clone(),
        declaration_kind: RelocationDeclKind::Synthetic,
        owner_path: vec!["loss".to_owned()],
        canonical_name: "loss_backward".to_owned(),
        disambiguator: Some("rev".to_owned()),
        expected_contract_digest: companion_digest.clone(),
        synthetic_kind: Some(SyntheticTargetKind::GeneratedCompanion {
            role: "backward".to_owned(),
        }),
    };
    assert_eq!(
        companion_desc.eligibility(),
        RelocationEligibility::Eligible
    );

    let unidentifiable_desc = CanonicalTargetDescriptor::unidentifiable_synthetic(
        lib_pkg.clone(),
        lib_mod.clone(),
        "<anonymous_closure_3>",
        "compiler-synthesized closure lacks stable name",
        synth_digest.clone(),
    );
    assert_eq!(
        unidentifiable_desc.eligibility(),
        RelocationEligibility::RequiresFreshAnalysis(
            RelocationIneligibilityReason::SyntheticTargetUnidentifiable
        )
    );

    let bare_synth_desc = CanonicalTargetDescriptor {
        provider_package: lib_pkg.clone(),
        provider_module: lib_mod.clone(),
        declaration_kind: RelocationDeclKind::Synthetic,
        owner_path: vec![],
        canonical_name: "mystery".to_owned(),
        disambiguator: None,
        expected_contract_digest: synth_digest,
        synthetic_kind: None,
    };
    assert_eq!(
        bare_synth_desc.eligibility(),
        RelocationEligibility::RequiresFreshAnalysis(
            RelocationIneligibilityReason::SyntheticTargetUnidentifiable
        )
    );

    let table = ImportedReferenceTable::new(
        consumer_mod,
        vec![
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 1,
                import_alias: Some("m".to_owned()),
                binding: ReferenceBindingMode::Relocatable(variant_desc),
            },
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 2,
                import_alias: Some("m".to_owned()),
                binding: ReferenceBindingMode::Relocatable(companion_desc),
            },
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 3,
                import_alias: Some("m".to_owned()),
                binding: ReferenceBindingMode::Relocatable(unidentifiable_desc.clone()),
            },
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 4,
                import_alias: Some("m".to_owned()),
                binding: ReferenceBindingMode::Relocatable(bare_synth_desc.clone()),
            },
        ],
    )
    .expect("table");

    let mut provider =
        ProviderModuleExports::new(lib_pkg, lib_mod.clone(), snap).expect("provider");
    provider
        .insert_export(reloc_entry(
            RelocationDeclKind::Variant,
            vec!["State"],
            "Ready",
            Some("tag=1"),
            LocalIdSpace::DefId,
            55,
            variant_digest,
        ))
        .expect("insert variant");
    provider
        .insert_export(ProviderExportEntry {
            declaration_kind: RelocationDeclKind::Synthetic,
            owner_path: vec!["loss".to_owned()],
            canonical_name: "loss_backward".to_owned(),
            disambiguator: Some("rev".to_owned()),
            id_space: LocalIdSpace::DefId,
            local_id: 77,
            contract_digest: companion_digest,
            synthetic_kind: Some(SyntheticTargetKind::GeneratedCompanion {
                role: "backward".to_owned(),
            }),
        })
        .expect("insert generated companion");

    let mut providers = ProviderExportMap::new();
    providers.insert_provider(provider).expect("add provider");

    let resolved = resolve_relocations(&table, &providers).expect("resolve");
    assert!(!resolved.is_complete());
    assert_eq!(
        resolved.target_location(ConsumerRefId::def_id(1)),
        Some((&lib_mod, 55))
    );
    assert_eq!(
        resolved.target_location(ConsumerRefId::def_id(2)),
        Some((&lib_mod, 77))
    );
    assert_eq!(
        resolved.miss(ConsumerRefId::def_id(3)),
        Some(&RelocationMissReason::UnidentifiableSyntheticTarget {
            provider_module: lib_mod.clone(),
            target_label: unidentifiable_desc.canonical_label(),
        })
    );
    assert_eq!(
        resolved.miss(ConsumerRefId::def_id(4)),
        Some(&RelocationMissReason::UnidentifiableSyntheticTarget {
            provider_module: lib_mod,
            target_label: bare_synth_desc.canonical_label(),
        })
    );
}

#[test]
fn exact_snapshot_rejects_different_artifact_digest_and_internal_id_collision() {
    let consumer_pkg = pkg("app", "0.1.0", "root");
    let consumer_mod = mod_id(&consumer_pkg, "src/main.fab");
    let lib_pkg = pkg("core", "1.0.0", "builtin:core");
    let lib_mod = mod_id(&lib_pkg, "src/types.fab");

    let old_snap = payload_digest(b"core-types-snapshot-old");
    let new_snap = payload_digest(b"core-types-snapshot-new");

    let table = ImportedReferenceTable::new(
        consumer_mod,
        vec![
            ImportedReferenceRecord {
                id_space: LocalIdSpace::TypeId,
                consumer_local_id: 1,
                import_alias: None,
                binding: ReferenceBindingMode::ExactSnapshot {
                    provider_package: lib_pkg.clone(),
                    provider_module: lib_mod.clone(),
                    provider_artifact_digest: old_snap.clone(),
                    provider_local_id: 9,
                },
            },
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 1,
                import_alias: None,
                binding: ReferenceBindingMode::ExactSnapshot {
                    provider_package: lib_pkg.clone(),
                    provider_module: lib_mod.clone(),
                    provider_artifact_digest: old_snap.clone(),
                    provider_local_id: 9,
                },
            },
        ],
    )
    .expect("table with distinct id spaces");

    // Different snapshot digest, EVEN with matching TypeId(9) and DefId(9), MUST miss!
    let mut rebuilt =
        ProviderModuleExports::new(lib_pkg.clone(), lib_mod.clone(), new_snap.clone())
            .expect("rebuilt");
    rebuilt.register_exact_local_id(ConsumerRefId::type_id(9));
    rebuilt.register_exact_local_id(ConsumerRefId::def_id(9));
    let mut providers_rebuilt = ProviderExportMap::new();
    providers_rebuilt
        .insert_provider(rebuilt)
        .expect("insert rebuilt");

    let res_mismatch = resolve_relocations(&table, &providers_rebuilt).expect("resolve");
    assert!(!res_mismatch.is_complete());
    assert_eq!(
        res_mismatch.miss(ConsumerRefId::type_id(1)),
        Some(&RelocationMissReason::SnapshotDigestMismatch {
            provider_module: lib_mod.clone(),
            expected_digest: old_snap.clone(),
            found_digest: new_snap.clone(),
        })
    );
    assert_eq!(
        res_mismatch.miss(ConsumerRefId::def_id(1)),
        Some(&RelocationMissReason::SnapshotDigestMismatch {
            provider_module: lib_mod.clone(),
            expected_digest: old_snap.clone(),
            found_digest: new_snap,
        })
    );

    // Matching snapshot digest where DefId(9) collided internally MUST fail closed while TypeId(9) succeeds.
    let mut same_snap =
        ProviderModuleExports::new(lib_pkg, lib_mod.clone(), old_snap).expect("same");
    same_snap.register_exact_local_id(ConsumerRefId::type_id(9));
    same_snap
        .insert_export(reloc_entry(
            RelocationDeclKind::Function,
            vec![],
            "first",
            None,
            LocalIdSpace::DefId,
            9,
            contract_digest(b"first"),
        ))
        .expect("first");
    same_snap
        .insert_export(reloc_entry(
            RelocationDeclKind::Function,
            vec![],
            "second",
            None,
            LocalIdSpace::DefId,
            9,
            contract_digest(b"second"),
        ))
        .expect("second collides on DefId(9)");
    let mut providers_same = ProviderExportMap::new();
    providers_same
        .insert_provider(same_snap)
        .expect("insert same");

    let res_same = resolve_relocations(&table, &providers_same).expect("resolve");
    assert_eq!(
        res_same.target_location(ConsumerRefId::type_id(1)),
        Some((&lib_mod, 9))
    );
    match res_same.miss(ConsumerRefId::def_id(1)) {
        Some(RelocationMissReason::CollidingNumericIdRejected {
            id_space,
            numeric_id,
            expected_provider,
            ..
        }) => {
            assert_eq!(*id_space, LocalIdSpace::DefId);
            assert_eq!(*numeric_id, 9);
            assert_eq!(*expected_provider, lib_mod);
        }
        other => panic!("expected CollidingNumericIdRejected, got {other:?}"),
    }
}

#[test]
fn missing_provider_missing_target_kind_mismatch_and_ambiguity_fail_closed() {
    let consumer_pkg = pkg("app", "0.1.0", "root");
    let consumer_mod = mod_id(&consumer_pkg, "src/main.fab");
    let lib_pkg = pkg("lib", "1.0.0", "local:lib");
    let lib_mod = mod_id(&lib_pkg, "src/a.fab");
    let absent_mod = mod_id(&lib_pkg, "src/absent.fab");
    let digest = contract_digest(b"sig");

    let mut provider = ProviderModuleExports::new(
        lib_pkg.clone(),
        lib_mod.clone(),
        payload_digest(b"lib-snap"),
    )
    .expect("provider");
    // Export `item` as Const (triggers DeclarationKindMismatch when caller asks for Function).
    provider
        .insert_export(reloc_entry(
            RelocationDeclKind::Const,
            vec![],
            "item",
            None,
            LocalIdSpace::DefId,
            1,
            digest.clone(),
        ))
        .expect("insert const");
    // Insert two identical `dup` exports (triggers AmbiguousTarget).
    provider
        .insert_export(reloc_entry(
            RelocationDeclKind::Function,
            vec![],
            "dup",
            None,
            LocalIdSpace::DefId,
            2,
            digest.clone(),
        ))
        .expect("insert dup 1");
    provider
        .insert_export(reloc_entry(
            RelocationDeclKind::Function,
            vec![],
            "dup",
            None,
            LocalIdSpace::DefId,
            3,
            digest.clone(),
        ))
        .expect("insert dup 2");

    let mut providers = ProviderExportMap::new();
    providers.insert_provider(provider).expect("add provider");

    let missing_target_desc = reloc_descriptor(
        &lib_pkg,
        &lib_mod,
        RelocationDeclKind::Function,
        vec![],
        "nope",
        None,
        digest.clone(),
    );
    let dup_desc = reloc_descriptor(
        &lib_pkg,
        &lib_mod,
        RelocationDeclKind::Function,
        vec![],
        "dup",
        None,
        digest.clone(),
    );

    let table = ImportedReferenceTable::new(
        consumer_mod,
        vec![
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 1,
                import_alias: None,
                binding: ReferenceBindingMode::Relocatable(reloc_descriptor(
                    &lib_pkg,
                    &absent_mod,
                    RelocationDeclKind::Function,
                    vec![],
                    "f",
                    None,
                    digest.clone(),
                )),
            },
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 2,
                import_alias: None,
                binding: ReferenceBindingMode::Relocatable(missing_target_desc.clone()),
            },
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 3,
                import_alias: None,
                binding: ReferenceBindingMode::Relocatable(reloc_descriptor(
                    &lib_pkg,
                    &lib_mod,
                    RelocationDeclKind::Function,
                    vec![],
                    "item",
                    None,
                    digest,
                )),
            },
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 4,
                import_alias: None,
                binding: ReferenceBindingMode::Relocatable(dup_desc.clone()),
            },
        ],
    )
    .expect("table");

    let res = resolve_relocations(&table, &providers).expect("resolve");
    assert_eq!(res.remapped.len(), 0);
    assert_eq!(
        res.miss(ConsumerRefId::def_id(1)),
        Some(&RelocationMissReason::MissingProvider {
            provider_package: lib_pkg,
            provider_module: absent_mod,
        })
    );
    assert_eq!(
        res.miss(ConsumerRefId::def_id(2)),
        Some(&RelocationMissReason::MissingTarget {
            provider_module: lib_mod.clone(),
            target_label: missing_target_desc.canonical_label(),
        })
    );
    assert_eq!(
        res.miss(ConsumerRefId::def_id(3)),
        Some(&RelocationMissReason::DeclarationKindMismatch {
            provider_module: lib_mod.clone(),
            expected: RelocationDeclKind::Function,
            found: vec![RelocationDeclKind::Const],
        })
    );
    assert_eq!(
        res.miss(ConsumerRefId::def_id(4)),
        Some(&RelocationMissReason::AmbiguousTarget {
            provider_module: lib_mod,
            target_label: dup_desc.canonical_label(),
            match_count: 2,
        })
    );
}

#[test]
fn canonical_json_schema_version_check_and_integrity_digest_are_strict() {
    let consumer_pkg = pkg("app", "0.1.0", "root");
    let consumer_mod = mod_id(&consumer_pkg, "src/main.fab");
    let lib_pkg = pkg("lib", "1.0.0", "lock:abc");
    let lib_mod = mod_id(&lib_pkg, "src/lib.fab");

    let key = CanonicalExportKey::top_level(RelocationDeclKind::Function, "hello");
    let digest = compute_contract_digest(&lib_mod, &key, &"()->void").expect("contract digest");

    // Supply records in reverse order; `new` must canonically sort them deterministically.
    let table_a = ImportedReferenceTable::new(
        consumer_mod.clone(),
        vec![
            ImportedReferenceRecord {
                id_space: LocalIdSpace::TypeId,
                consumer_local_id: 2,
                import_alias: Some("lib".to_owned()),
                binding: ReferenceBindingMode::ExactSnapshot {
                    provider_package: lib_pkg.clone(),
                    provider_module: lib_mod.clone(),
                    provider_artifact_digest: payload_digest(b"snap"),
                    provider_local_id: 4,
                },
            },
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: 5,
                import_alias: Some("lib".to_owned()),
                binding: ReferenceBindingMode::Relocatable(reloc_descriptor(
                    &lib_pkg,
                    &lib_mod,
                    RelocationDeclKind::Function,
                    vec![],
                    "hello",
                    None,
                    digest,
                )),
            },
        ],
    )
    .expect("table_a");

    let mut reversed = table_a.records.clone();
    reversed.reverse();
    let table_b = ImportedReferenceTable::new(consumer_mod, reversed).expect("table_b");
    assert_eq!(table_a.digest, table_b.digest);

    let json = table_a.to_canonical_json().expect("encode");
    let decoded = ImportedReferenceTable::from_canonical_json(&json).expect("decode");
    assert_eq!(decoded, table_a);
    assert_eq!(decoded.to_canonical_json().expect("re-encode"), json);

    // Schema version is checked BEFORE decoding fields.
    assert_eq!(
        ImportedReferenceTable::from_canonical_json(r#"{"records":[]}"#),
        Err(RelocationError::MissingSchemaVersion)
    );
    assert!(matches!(
        ImportedReferenceTable::from_canonical_json(r#"{"schema_version":"1"}"#),
        Err(RelocationError::InvalidSchemaVersion { .. })
    ));
    assert_eq!(
        ImportedReferenceTable::from_canonical_json(
            r#"{"schema_version":999,"future_field":true}"#
        ),
        Err(RelocationError::UnsupportedSchemaVersion {
            found: 999,
            expected: RELOCATION_SCHEMA_VERSION,
        })
    );

    // Unknown fields rejected.
    let mut with_unknown: serde_json::Value = serde_json::from_str(&json).expect("parse value");
    with_unknown["unexpected"] = serde_json::json!(true);
    let unknown_json = serde_json::to_string(&with_unknown).expect("re-serialize");
    assert!(matches!(
        ImportedReferenceTable::from_canonical_json(&unknown_json),
        Err(RelocationError::Contract(_))
    ));

    // Tampered integrity digest rejected.
    let mut tampered = table_a;
    tampered.digest = Sha256Hex::of_bytes(b"wrong-digest");
    assert!(matches!(
        tampered.validate(),
        Err(RelocationError::DigestMismatch { .. })
    ));
}

#[test]
fn validation_rejects_duplicates_unsorted_and_missing_owner_paths() {
    let consumer_pkg = pkg("app", "0.1.0", "root");
    let consumer_mod = mod_id(&consumer_pkg, "src/main.fab");
    let lib_pkg = pkg("lib", "1.0.0", "local:lib");
    let lib_mod = mod_id(&lib_pkg, "src/lib.fab");
    let other_pkg = pkg("other", "1.0.0", "local:other");
    let digest = contract_digest(b"sig");

    let rec = ImportedReferenceRecord {
        id_space: LocalIdSpace::DefId,
        consumer_local_id: 3,
        import_alias: None,
        binding: ReferenceBindingMode::ExactSnapshot {
            provider_package: lib_pkg.clone(),
            provider_module: lib_mod.clone(),
            provider_artifact_digest: payload_digest(b"snap"),
            provider_local_id: 1,
        },
    };
    assert_eq!(
        ImportedReferenceTable::new(consumer_mod.clone(), vec![rec.clone(), rec]),
        Err(RelocationError::DuplicateConsumerRef {
            consumer_ref: ConsumerRefId::def_id(3),
        })
    );

    // Variant without owner_path is rejected.
    let bad_variant = ImportedReferenceRecord {
        id_space: LocalIdSpace::DefId,
        consumer_local_id: 1,
        import_alias: None,
        binding: ReferenceBindingMode::Relocatable(reloc_descriptor(
            &lib_pkg,
            &lib_mod,
            RelocationDeclKind::Variant,
            vec![],
            "Ready",
            None,
            digest.clone(),
        )),
    };
    assert!(matches!(
        ImportedReferenceTable::new(consumer_mod.clone(), vec![bad_variant]),
        Err(RelocationError::InvalidRecord { .. })
    ));

    // Package mismatch between provider_package and provider_module.package is rejected.
    let bad_pkg = ImportedReferenceRecord {
        id_space: LocalIdSpace::DefId,
        consumer_local_id: 1,
        import_alias: None,
        binding: ReferenceBindingMode::Relocatable(reloc_descriptor(
            &other_pkg,
            &lib_mod,
            RelocationDeclKind::Function,
            vec![],
            "f",
            None,
            digest,
        )),
    };
    assert!(matches!(
        ImportedReferenceTable::new(consumer_mod.clone(), vec![bad_pkg]),
        Err(RelocationError::InvalidRecord { .. })
    ));

    // Unsorted raw table JSON rejected on decode.
    let rec_high = ImportedReferenceRecord {
        id_space: LocalIdSpace::DefId,
        consumer_local_id: 10,
        import_alias: None,
        binding: ReferenceBindingMode::ExactSnapshot {
            provider_package: lib_pkg.clone(),
            provider_module: lib_mod.clone(),
            provider_artifact_digest: payload_digest(b"s"),
            provider_local_id: 1,
        },
    };
    let rec_low = ImportedReferenceRecord {
        id_space: LocalIdSpace::DefId,
        consumer_local_id: 2,
        import_alias: None,
        binding: ReferenceBindingMode::ExactSnapshot {
            provider_package: lib_pkg,
            provider_module: lib_mod,
            provider_artifact_digest: payload_digest(b"s"),
            provider_local_id: 2,
        },
    };
    let mut unsorted = ImportedReferenceTable {
        schema_version: RELOCATION_SCHEMA_VERSION,
        consumer_module: consumer_mod,
        records: vec![rec_high, rec_low],
        digest: Sha256Hex::of_bytes(b""),
    };
    unsorted.digest = unsorted.compute_digest();
    assert_eq!(unsorted.validate(), Err(RelocationError::UnsortedRecords));
}
