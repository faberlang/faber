//! End-to-end tests bridging `#340` relocation records into `#341` package-scoped
//! `radix-hir-fhir` integrity validation.

use std::collections::BTreeMap;

use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind,
    HirLiteral, HirMatchArm, HirModule, HirPattern, HirPresentation, HirStatement,
    HirStatementKind, LibraryRegistry,
};
use radix_hir_fhir::{
    ContractRolesWire, DisplayTokensWire, EligibilityReasonWire, EligibilityStatusWire,
    FileExportSnapshot, FileInterfaceSnapshot, FunctionEligibilityWire, FunctionFactTableWire,
    FunctionProvenanceTableWire, HirArtifact, HirArtifactError, InterfaceLibraryIdentityWire,
    KernelEligibilityWire, KernelRequirementsWire, ResolverSnapshot, SCHEMA_VERSION,
    ShapeObligationTableWire, SourceIdentity, TensorEdgePolicyTableWire, decode_sexp, encode_sexp,
    validate_hir_artifact, wire_shape_hash,
};
use radix_module::lexer::{Span, Symbol};
use radix_types::{DefId, FuncSig, Type, TypeId, TypeTable, TypeTableSnapshot, USER_DEF_ID_BASE};

use super::{
    ExternalDefValidationError, build_external_definition_map, decode_package_hir_sexp,
    validate_package_hir_artifact,
};
use crate::ir_cache::digest::{PayloadDigest, PayloadEncoding, Sha256Hex};
use crate::ir_cache::identity::{LogicalModuleId, PackageInstanceId};
use crate::ir_cache::relocation::{
    CanonicalTargetDescriptor, ConsumerRefId, ImportedReferenceRecord, ImportedReferenceTable,
    LocalIdSpace, ProviderExportEntry, ProviderExportMap, ProviderModuleExports,
    ReferenceBindingMode, RelocationDeclKind, RelocationMissReason,
};

fn pkg(name: &str, version: &str) -> PackageInstanceId {
    PackageInstanceId::new(name, version, Sha256Hex::of_bytes(name.as_bytes()).as_str())
        .expect("valid package instance")
}

fn module(package: &PackageInstanceId, path: &str) -> LogicalModuleId {
    LogicalModuleId::new(package.clone(), path).expect("valid logical module")
}

fn payload_digest(label: &str) -> PayloadDigest {
    PayloadDigest::compute(label.as_bytes(), PayloadEncoding::Text)
}

fn minimal_artifact() -> HirArtifact {
    let item_def = DefId(USER_DEF_ID_BASE + 1);
    let item = HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id: item_def,
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: Symbol(0),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: None,
            err_ty: None,
            body: None,
            posture: radix_module::syntax::CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_kernel: false,
            test: None,
            field_walk_template: false,
            field_walk_instance: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena: false,
        })),
        span: Span::default(),
    };
    HirArtifact {
        schema_version: SCHEMA_VERSION,
        portable_policy: String::new(),
        shape_hash: wire_shape_hash(),
        source_identity: SourceIdentity {
            content_hash: "abc123".to_owned(),
            relative_path: "consumer.faber".to_owned(),
        },
        hir: HirModule {
            items: vec![item],
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        },
        presentation: HirPresentation::empty(),
        cli_program: None,
        types: TypeTable::new().snapshot(),
        authored_wide_int: None,
        resolved_generic_calls: Vec::new(),
        conversion_policy_verdicts: Vec::new(),
        radix_lanes: Vec::new(),
        interner: vec!["main".to_owned()],
        resolver: ResolverSnapshot {
            namespace_exports: Vec::new(),
            file_interfaces: Vec::new(),
            used_namespaces: Vec::new(),
            imported_nominal_types: Vec::new(),
            ambiguous_imported_nominal_types: Vec::new(),
            conversion_rows: Vec::new(),
            module_bindings: Vec::new(),
            selective_shader_contract_roles: Vec::new(),
        },
        libraries: LibraryRegistry::default(),
        function_facts: FunctionFactTableWire {
            entries: Vec::new(),
            entry: None,
        },
        resolved_uses: Vec::new(),
        analysis_stamp: 1,
        gpu_builtins: Vec::new(),
        capability_provenance: FunctionProvenanceTableWire::default(),
        provider_units: BTreeMap::new(),
        local_constant_facts: Vec::new(),
        shape_obligations: ShapeObligationTableWire::default(),
        contract_roles: ContractRolesWire::default(),
        kernel_requirements: KernelRequirementsWire::default(),
        kernel_eligibility: KernelEligibilityWire {
            functions: vec![(
                item_def,
                FunctionEligibilityWire {
                    status: EligibilityStatusWire::Unproven,
                    reasons: vec![EligibilityReasonWire::MissingBody],
                    dependencies: Vec::new(),
                },
            )],
        },
        tensor_edge_policies: TensorEdgePolicyTableWire::default(),
        display_tokens: DisplayTokensWire {
            true_: "true".to_owned(),
            false_: "false".to_owned(),
            none: "none".to_owned(),
            tuple: "tuple".to_owned(),
        },
        conversation_constructor: None,
        discard_binding_exprs: Vec::new(),
        callable_discipline: Vec::new(),
        deprecations: Default::default(),
    }
}

fn intern(artifact: &mut HirArtifact, value: &str) -> Symbol {
    if let Some(idx) = artifact.interner.iter().position(|s| s == value) {
        return Symbol(idx as u32);
    }
    let idx = artifact.interner.len() as u32;
    artifact.interner.push(value.to_owned());
    Symbol(idx)
}

fn push_type(snapshot: &TypeTableSnapshot, ty: Type) -> (TypeTableSnapshot, TypeId) {
    let mut types = snapshot.types().to_vec();
    let id = TypeId(types.len() as u32);
    types.push(ty);
    let updated = TypeTableSnapshot::from_parts(
        types,
        snapshot.indices().to_vec(),
        snapshot.unspecified_shape(),
        snapshot.next_index_var(),
        snapshot.authored_bits(),
        snapshot.authored_page_width(),
    )
    .with_assoc_size_value_indices(snapshot.assoc_size_value_indices().to_vec())
    .with_forwarded_builtin_policy_words(snapshot.forwarded_builtin_policy_words().to_vec());
    (updated, id)
}

fn artifact_with_imported_sig_struct(ext_struct: DefId) -> HirArtifact {
    let mut artifact = minimal_artifact();
    let ns_sym = intern(&mut artifact, "prov");
    let fn_sym = intern(&mut artifact, "make_point");
    let (types, struct_ty) = push_type(&artifact.types, Type::Struct(ext_struct));
    artifact.types = types;
    artifact.resolver.file_interfaces.push((
        ns_sym,
        FileInterfaceSnapshot {
            eligibility_contracts: Vec::new(),
            device_contracts: Vec::new(),
            exports: vec![(
                fn_sym,
                FileExportSnapshot::Function(FuncSig {
                    type_params: Vec::new(),
                    params: Vec::new(),
                    ret: struct_ty,
                    err: None,
                    is_async: false,
                    is_generator: false,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: false,
                    is_static: false,
                }),
            )],
            unavailable: Vec::new(),
            const_values: Vec::new(),
            const_members: Vec::new(),
            canonical_exports: Vec::new(),
            tensor_edge_policy_requirements: Vec::new(),
            field_walk_templates: Vec::new(),
            air_callables: Vec::new(),
            identity: Some(InterfaceLibraryIdentityWire {
                provider: "prov".to_owned(),
                package: Some("pkg".to_owned()),
                module_path: vec!["point".to_owned()],
            }),
            shader_contract_roles: Vec::new(),
            module_deprecation: None,
            deprecated: Vec::new(),
            deprecated_members: Vec::new(),
        },
    ));
    artifact
}

fn artifact_with_variant_match(ext_variant: DefId) -> HirArtifact {
    let mut artifact = minimal_artifact();
    let match_expr = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Match {
            scrutinees: vec![HirExpression {
                id: HirId(11),
                kind: HirExpressionKind::Literal(HirLiteral::Int(1)),
                ty: None,
                span: Span::default(),
            }],
            arms: vec![HirMatchArm {
                patterns: vec![HirPattern::Variant(ext_variant, Vec::new())],
                body: HirExpression {
                    id: HirId(12),
                    kind: HirExpressionKind::Literal(HirLiteral::Int(0)),
                    ty: None,
                    span: Span::default(),
                },
                span: Span::default(),
            }],
            exhaustive: true,
        },
        ty: None,
        span: Span::default(),
    };
    if let HirItemKind::Function(func) = &mut artifact.hir.items[0].kind {
        func.body = Some(HirBlock {
            statements: vec![HirStatement {
                id: HirId(13),
                kind: HirStatementKind::Expr(match_expr),
                span: Span::default(),
            }],
            expr: None,
            span: Span::default(),
            ..Default::default()
        });
    }
    artifact
}

fn export_entry(
    kind: RelocationDeclKind,
    owner_path: &[&str],
    name: &str,
    local_id: u32,
    digest: Sha256Hex,
) -> ProviderExportEntry {
    ProviderExportEntry {
        declaration_kind: kind,
        owner_path: owner_path.iter().map(|s| (*s).to_owned()).collect(),
        canonical_name: name.to_owned(),
        disambiguator: None,
        id_space: LocalIdSpace::DefId,
        local_id,
        contract_digest: digest,
        synthetic_kind: None,
    }
}

fn reloc_descriptor(
    provider_pkg: &PackageInstanceId,
    provider_mod: &LogicalModuleId,
    kind: RelocationDeclKind,
    owner_path: &[&str],
    name: &str,
    digest: Sha256Hex,
) -> CanonicalTargetDescriptor {
    CanonicalTargetDescriptor {
        provider_package: provider_pkg.clone(),
        provider_module: provider_mod.clone(),
        declaration_kind: kind,
        owner_path: owner_path.iter().map(|s| (*s).to_owned()).collect(),
        canonical_name: name.to_owned(),
        disambiguator: None,
        expected_contract_digest: digest,
        synthetic_kind: None,
    }
}

#[test]
fn nominal_in_imported_signature_validates_with_relocation_while_standalone_rejects() {
    let prov_pkg = pkg("geometry", "1.0.0");
    let prov_mod = module(&prov_pkg, "src/point.fab");
    let cons_pkg = pkg("app", "1.0.0");
    let cons_mod = module(&cons_pkg, "src/main.fab");
    let point_digest = Sha256Hex::of_bytes(b"struct Point { x: i32, y: i32 }");
    let consumer_id = USER_DEF_ID_BASE + 500;
    let provider_id = USER_DEF_ID_BASE + 42;

    let mut prov = ProviderModuleExports::new(
        prov_pkg.clone(),
        prov_mod.clone(),
        payload_digest("geometry-v1"),
    )
    .expect("provider");
    prov.insert_export(export_entry(
        RelocationDeclKind::Struct,
        &[],
        "Point",
        provider_id,
        point_digest.clone(),
    ))
    .expect("insert Point");

    let mut providers = ProviderExportMap::new();
    providers.insert_provider(prov).expect("insert provider");

    let table = ImportedReferenceTable::new(
        cons_mod,
        vec![ImportedReferenceRecord {
            id_space: LocalIdSpace::DefId,
            consumer_local_id: consumer_id,
            import_alias: Some("Pt".to_owned()),
            binding: ReferenceBindingMode::Relocatable(reloc_descriptor(
                &prov_pkg,
                &prov_mod,
                RelocationDeclKind::Struct,
                &[],
                "Point",
                point_digest,
            )),
        }],
    )
    .expect("table");

    let artifact = artifact_with_imported_sig_struct(DefId(consumer_id));
    let encoded = encode_sexp(&artifact).expect("encode");

    // Standalone validation and decode_sexp MUST remain strictly rejecting.
    assert!(matches!(
        validate_hir_artifact(&artifact),
        Err(HirArtifactError::DanglingIndex { kind: "DefId", index, .. }) if index == consumer_id
    ));
    assert!(matches!(
        decode_sexp(&encoded),
        Err(HirArtifactError::DanglingIndex { kind: "DefId", index, .. }) if index == consumer_id
    ));

    // Package-scoped validation and sexp decoding succeed with complete evidence.
    let validated =
        validate_package_hir_artifact(&artifact, &table, &providers).expect("package valid");
    assert_eq!(
        validated
            .resolved_target(ConsumerRefId::def_id(consumer_id))
            .map(|r| r.provider_local_id),
        Some(provider_id)
    );
    let (_decoded, decoded_validated) =
        decode_package_hir_sexp(&encoded, &table, &providers).expect("package sexp decode");
    assert_eq!(decoded_validated, validated);
}

#[test]
fn handles_reordered_declarations_and_rejects_swapped_providers_with_matching_integers() {
    let prov_a_pkg = pkg("alpha", "1.0.0");
    let prov_a_mod = module(&prov_a_pkg, "src/types.fab");
    let prov_b_pkg = pkg("beta", "1.0.0");
    let prov_b_mod = module(&prov_b_pkg, "src/types.fab");
    let cons_pkg = pkg("app", "1.0.0");
    let cons_mod = module(&cons_pkg, "src/main.fab");

    let point_digest = Sha256Hex::of_bytes(b"struct Point");
    let color_digest = Sha256Hex::of_bytes(b"enum Color");
    let id_one = USER_DEF_ID_BASE + 100;
    let id_two = USER_DEF_ID_BASE + 101;

    // Reordered rebuild: Point moved from id_one -> id_two; Color moved from id_two -> id_one.
    let mut prov_a_v2 = ProviderModuleExports::new(
        prov_a_pkg.clone(),
        prov_a_mod.clone(),
        payload_digest("alpha-v2"),
    )
    .expect("alpha v2");
    prov_a_v2
        .insert_export(export_entry(
            RelocationDeclKind::Enum,
            &[],
            "Color",
            id_one,
            color_digest.clone(),
        ))
        .expect("insert Color");
    prov_a_v2
        .insert_export(export_entry(
            RelocationDeclKind::Struct,
            &[],
            "Point",
            id_two,
            point_digest.clone(),
        ))
        .expect("insert Point");

    let mut providers_v2 = ProviderExportMap::new();
    providers_v2.insert_provider(prov_a_v2).expect("insert");

    let table = ImportedReferenceTable::new(
        cons_mod.clone(),
        vec![
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: id_one,
                import_alias: None,
                binding: ReferenceBindingMode::Relocatable(reloc_descriptor(
                    &prov_a_pkg,
                    &prov_a_mod,
                    RelocationDeclKind::Struct,
                    &[],
                    "Point",
                    point_digest.clone(),
                )),
            },
            ImportedReferenceRecord {
                id_space: LocalIdSpace::DefId,
                consumer_local_id: id_two,
                import_alias: None,
                binding: ReferenceBindingMode::Relocatable(reloc_descriptor(
                    &prov_a_pkg,
                    &prov_a_mod,
                    RelocationDeclKind::Enum,
                    &[],
                    "Color",
                    color_digest,
                )),
            },
        ],
    )
    .expect("table");

    let mut artifact = artifact_with_imported_sig_struct(DefId(id_one));
    let (types, _enum_ty) = push_type(&artifact.types, Type::Enum(DefId(id_two)));
    artifact.types = types;

    let validated =
        validate_package_hir_artifact(&artifact, &table, &providers_v2).expect("reordered passes");
    assert_eq!(
        validated
            .resolved_target(ConsumerRefId::def_id(id_one))
            .map(|r| r.provider_local_id),
        Some(id_two)
    );
    assert_eq!(
        validated
            .resolved_target(ConsumerRefId::def_id(id_two))
            .map(|r| r.provider_local_id),
        Some(id_one)
    );

    // Swap provider A with provider B carrying identical numeric IDs and even identical names.
    let mut prov_b =
        ProviderModuleExports::new(prov_b_pkg.clone(), prov_b_mod, payload_digest("beta-v1"))
            .expect("beta");
    prov_b
        .insert_export(export_entry(
            RelocationDeclKind::Struct,
            &[],
            "Point",
            id_one,
            point_digest,
        ))
        .expect("insert beta Point");
    let mut swapped_providers = ProviderExportMap::new();
    swapped_providers.insert_provider(prov_b).expect("insert");

    let err = validate_package_hir_artifact(&artifact, &table, &swapped_providers)
        .expect_err("swapped provider must fail");
    assert!(matches!(
        err,
        ExternalDefValidationError::IncompleteRelocation { ref misses }
            if matches!(
                misses.get(&ConsumerRefId::def_id(id_one)),
                Some(RelocationMissReason::MissingProvider { .. })
            )
    ));

    // ExactSnapshot swap: same provider identity & numeric ID, different snapshot digest.
    let exact_table = ImportedReferenceTable::new(
        cons_mod,
        vec![ImportedReferenceRecord {
            id_space: LocalIdSpace::DefId,
            consumer_local_id: id_one,
            import_alias: None,
            binding: ReferenceBindingMode::ExactSnapshot {
                provider_package: prov_a_pkg,
                provider_module: prov_a_mod,
                provider_artifact_digest: payload_digest("alpha-v1-stale"),
                provider_local_id: id_one,
            },
        }],
    )
    .expect("exact table");
    let stale_err = build_external_definition_map(&exact_table, &providers_v2)
        .expect_err("stale exact snapshot must fail");
    assert!(matches!(
        stale_err,
        ExternalDefValidationError::IncompleteRelocation { ref misses }
            if matches!(
                misses.get(&ConsumerRefId::def_id(id_one)),
                Some(RelocationMissReason::SnapshotDigestMismatch { .. })
            )
    ));
}

#[test]
fn rejects_wrong_kind_variant_ambiguous_absent_and_stale_identities() {
    let prov_pkg = pkg("enums", "1.0.0");
    let prov_mod = module(&prov_pkg, "src/color.fab");
    let cons_pkg = pkg("app", "1.0.0");
    let cons_mod = module(&cons_pkg, "src/main.fab");
    let ext_id = USER_DEF_ID_BASE + 600;
    let digest = Sha256Hex::of_bytes(b"v1");

    // 1. Wrong-kind variant: relocation resolves ext_id as Struct, HIR uses it as Variant.
    let mut prov_struct =
        ProviderModuleExports::new(prov_pkg.clone(), prov_mod.clone(), payload_digest("s1"))
            .expect("prov");
    prov_struct
        .insert_export(export_entry(
            RelocationDeclKind::Struct,
            &[],
            "Red",
            ext_id,
            digest.clone(),
        ))
        .expect("insert");
    let mut providers_struct = ProviderExportMap::new();
    providers_struct.insert_provider(prov_struct).expect("ins");

    let table_struct = ImportedReferenceTable::new(
        cons_mod.clone(),
        vec![ImportedReferenceRecord {
            id_space: LocalIdSpace::DefId,
            consumer_local_id: ext_id,
            import_alias: None,
            binding: ReferenceBindingMode::Relocatable(reloc_descriptor(
                &prov_pkg,
                &prov_mod,
                RelocationDeclKind::Struct,
                &[],
                "Red",
                digest.clone(),
            )),
        }],
    )
    .expect("table");

    let variant_artifact = artifact_with_variant_match(DefId(ext_id));
    let kind_err =
        validate_package_hir_artifact(&variant_artifact, &table_struct, &providers_struct)
            .expect_err("wrong-kind variant must fail");
    assert!(matches!(
        kind_err,
        ExternalDefValidationError::ArtifactValidation(HirArtifactError::MalformedSnapshot {
            kind: "external definitions",
            ref detail,
        }) if detail.contains("Struct") && detail.contains("Variant")
    ));

    // 2. Absent provider.
    let empty_providers = ProviderExportMap::new();
    let absent_err = build_external_definition_map(&table_struct, &empty_providers)
        .expect_err("absent provider must fail");
    assert!(matches!(
        absent_err,
        ExternalDefValidationError::IncompleteRelocation { ref misses }
            if matches!(
                misses.get(&ConsumerRefId::def_id(ext_id)),
                Some(RelocationMissReason::MissingProvider { .. })
            )
    ));

    // 3. Stale contract digest.
    let mut prov_stale =
        ProviderModuleExports::new(prov_pkg.clone(), prov_mod.clone(), payload_digest("s2"))
            .expect("prov");
    prov_stale
        .insert_export(export_entry(
            RelocationDeclKind::Struct,
            &[],
            "Red",
            ext_id,
            Sha256Hex::of_bytes(b"v2-changed"),
        ))
        .expect("insert");
    let mut stale_providers = ProviderExportMap::new();
    stale_providers.insert_provider(prov_stale).expect("ins");
    let stale_err = build_external_definition_map(&table_struct, &stale_providers)
        .expect_err("stale contract digest must fail");
    assert!(matches!(
        stale_err,
        ExternalDefValidationError::IncompleteRelocation { ref misses }
            if matches!(
                misses.get(&ConsumerRefId::def_id(ext_id)),
                Some(RelocationMissReason::ContractDigestMismatch { .. })
            )
    ));

    // 4. Ambiguous provider exports.
    let mut prov_ambig =
        ProviderModuleExports::new(prov_pkg.clone(), prov_mod.clone(), payload_digest("s3"))
            .expect("prov");
    prov_ambig
        .insert_export(export_entry(
            RelocationDeclKind::Struct,
            &[],
            "Red",
            ext_id,
            digest.clone(),
        ))
        .expect("insert 1");
    prov_ambig
        .insert_export(export_entry(
            RelocationDeclKind::Struct,
            &[],
            "Red",
            ext_id + 1,
            digest,
        ))
        .expect("insert 2");
    let mut ambig_providers = ProviderExportMap::new();
    ambig_providers.insert_provider(prov_ambig).expect("ins");
    let ambig_err = build_external_definition_map(&table_struct, &ambig_providers)
        .expect_err("ambiguous provider must fail");
    assert!(matches!(
        ambig_err,
        ExternalDefValidationError::IncompleteRelocation { ref misses }
            if matches!(
                misses.get(&ConsumerRefId::def_id(ext_id)),
                Some(RelocationMissReason::AmbiguousTarget { .. })
            )
    ));

    // 5. Exact-snapshot DefId missing ProviderExportEntry (cannot verify kind).
    let snap_digest = payload_digest("exact-missing-export");
    let mut prov_exact_bare =
        ProviderModuleExports::new(prov_pkg.clone(), prov_mod.clone(), snap_digest.clone())
            .expect("prov");
    prov_exact_bare.register_exact_local_id(ConsumerRefId::def_id(ext_id));
    let mut bare_providers = ProviderExportMap::new();
    bare_providers
        .insert_provider(prov_exact_bare)
        .expect("ins");
    let bare_table = ImportedReferenceTable::new(
        cons_mod,
        vec![ImportedReferenceRecord {
            id_space: LocalIdSpace::DefId,
            consumer_local_id: ext_id,
            import_alias: None,
            binding: ReferenceBindingMode::ExactSnapshot {
                provider_package: prov_pkg,
                provider_module: prov_mod,
                provider_artifact_digest: snap_digest,
                provider_local_id: ext_id,
            },
        }],
    )
    .expect("bare table");
    let missing_export_err = build_external_definition_map(&bare_table, &bare_providers)
        .expect_err("exact snapshot without export entry must fail closed");
    assert!(matches!(
        missing_export_err,
        ExternalDefValidationError::MissingExactSnapshotExport {
            provider_local_id, ..
        } if provider_local_id == ext_id
    ));
}

#[test]
fn space_external_def_validates_and_rejects_kind_mismatch() {
    let prov_pkg = pkg("space-prov", "1.0.0");
    let prov_mod = module(&prov_pkg, "src/grid.fab");
    let cons_pkg = pkg("space-cons", "1.0.0");
    let cons_mod = module(&cons_pkg, "src/main.fab");

    let ext_space_id = DefId(USER_DEF_ID_BASE + 700);
    let space_digest = Sha256Hex::of_bytes(b"space:Grid");

    let mut prov_exports =
        ProviderModuleExports::new(prov_pkg.clone(), prov_mod.clone(), payload_digest("snap"))
            .expect("prov");
    prov_exports
        .insert_export(ProviderExportEntry {
            declaration_kind: RelocationDeclKind::Space,
            owner_path: Vec::new(),
            canonical_name: "Grid".to_owned(),
            disambiguator: None,
            id_space: LocalIdSpace::DefId,
            local_id: ext_space_id.0,
            contract_digest: space_digest.clone(),
            synthetic_kind: None,
        })
        .expect("insert space export");
    let mut providers = ProviderExportMap::new();
    providers
        .insert_provider(prov_exports)
        .expect("insert prov");

    let table = ImportedReferenceTable::new(
        cons_mod.clone(),
        vec![ImportedReferenceRecord {
            id_space: LocalIdSpace::DefId,
            consumer_local_id: ext_space_id.0,
            import_alias: None,
            binding: ReferenceBindingMode::Relocatable(reloc_descriptor(
                &prov_pkg,
                &prov_mod,
                RelocationDeclKind::Space,
                &[],
                "Grid",
                space_digest.clone(),
            )),
        }],
    )
    .expect("table");

    let mut artifact = minimal_artifact();
    let mut tt = TypeTable::new();
    let space_ty = tt.intern(Type::Space(ext_space_id));
    let point_ty = tt.intern(Type::Point(radix_types::SpaceRef::Named(ext_space_id)));
    artifact.types = tt.snapshot();
    if let HirItemKind::Function(func) = &mut artifact.hir.items[0].kind {
        func.ret_ty = Some(point_ty);
    }
    let _ = space_ty;
    let sexp = encode_sexp(&artifact).expect("encode");

    let (_decoded, validated) = decode_package_hir_sexp(&sexp, &table, &providers)
        .expect("space external def must validate");
    assert_eq!(validated.external_defs.len(), 1);

    // Mismatched provider export kind (Struct instead of Space) must fail validation.
    let mut bad_prov =
        ProviderModuleExports::new(prov_pkg.clone(), prov_mod.clone(), payload_digest("bad"))
            .expect("bad prov");
    bad_prov
        .insert_export(ProviderExportEntry {
            declaration_kind: RelocationDeclKind::Struct,
            owner_path: Vec::new(),
            canonical_name: "Grid".to_owned(),
            disambiguator: None,
            id_space: LocalIdSpace::DefId,
            local_id: ext_space_id.0,
            contract_digest: space_digest,
            synthetic_kind: None,
        })
        .expect("insert bad struct");
    let mut bad_providers = ProviderExportMap::new();
    bad_providers.insert_provider(bad_prov).expect("ins");
    assert!(
        decode_package_hir_sexp(&sexp, &table, &bad_providers).is_err(),
        "mismatched kind for imported space must fail closed"
    );
}
