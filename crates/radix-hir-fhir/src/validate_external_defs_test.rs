//! Tests for package-scoped external-definition validation (`validate_hir_artifact_with_external_defs`).

use crate::artifact::{
    FileExportSnapshot, FileInterfaceSnapshot, InterfaceLibraryIdentityWire,
    ProviderCarriageEntryWire, ProviderUnitWire,
};
use crate::error::HirArtifactError;
use crate::test_support::text_stub_artifact;
use crate::{
    ExternalDefExpectation, ExternalDefKind, ExternalDefinitionMap, SCHEMA_VERSION, decode_sexp,
    decode_sexp_with_external_defs, encode_sexp, validate_hir_artifact,
    validate_hir_artifact_with_external_defs, wire_shape_hash,
};
use radix_hir::{
    HirBlock, HirExpression, HirExpressionKind, HirId, HirItemKind, HirMatchArm, HirPattern,
    HirStatement, HirStatementKind,
};
use radix_lexer::{Span, Symbol};
use radix_types::{DefId, FuncSig, Type, TypeId, TypeTable, TypeTableSnapshot, USER_DEF_ID_BASE};
use std::collections::BTreeMap;

fn intern(artifact: &mut crate::HirArtifact, value: &str) -> Symbol {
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

fn empty_interface(identity: InterfaceLibraryIdentityWire) -> FileInterfaceSnapshot {
    FileInterfaceSnapshot {
        eligibility_contracts: Vec::new(),
        device_contracts: Vec::new(),
        exports: Vec::new(),
        unavailable: Vec::new(),
        const_values: Vec::new(),
        const_members: Vec::new(),
        canonical_exports: Vec::new(),
        tensor_edge_policy_requirements: Vec::new(),
        field_walk_templates: Vec::new(),
        air_callables: Vec::new(),
        identity: Some(identity),
        shader_contract_roles: Vec::new(),
        module_deprecation: None,
        deprecated: Vec::new(),
        deprecated_members: Vec::new(),
    }
}

fn artifact_with_imported_sig_struct(ext_struct: DefId) -> crate::HirArtifact {
    let mut artifact = text_stub_artifact();
    let ns_sym = intern(&mut artifact, "prov");
    let fn_sym = intern(&mut artifact, "make_point");
    let (types, struct_ty) = push_type(&artifact.types, Type::Struct(ext_struct));
    artifact.types = types;

    let mut iface = empty_interface(InterfaceLibraryIdentityWire {
        provider: "prov".to_owned(),
        package: Some("pkg".to_owned()),
        module_path: vec!["point".to_owned()],
    });
    iface.exports.push((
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
    ));
    artifact.resolver.file_interfaces.push((ns_sym, iface));
    artifact
}

fn expect_entry(kind: ExternalDefKind, provider: &str, target: &str) -> ExternalDefExpectation {
    ExternalDefExpectation {
        kind,
        provider: provider.to_owned(),
        target: target.to_owned(),
    }
}

#[test]
fn imported_sig_nominal_passes_with_external_defs_but_standalone_still_rejects() {
    let ext_struct = DefId(USER_DEF_ID_BASE + 500);
    let artifact = artifact_with_imported_sig_struct(ext_struct);

    // Standalone validation and decode_sexp MUST remain strictly rejecting!
    let standalone_err =
        validate_hir_artifact(&artifact).expect_err("standalone validation must reject");
    assert!(matches!(
        standalone_err,
        HirArtifactError::DanglingIndex { kind: "DefId", index, .. } if index == ext_struct.0
    ));
    let encoded = encode_sexp(&artifact).expect("artifact encodes");
    let decode_err = decode_sexp(&encoded).expect_err("decode_sexp must reject");
    assert!(matches!(
        decode_err,
        HirArtifactError::DanglingIndex { kind: "DefId", index, .. } if index == ext_struct.0
    ));

    // Package-scoped validation and decode_sexp_with_external_defs accept with explicit matching kind.
    let mut external_defs = ExternalDefinitionMap::new();
    external_defs
        .insert(
            ext_struct,
            expect_entry(ExternalDefKind::Struct, "pkg::point", "struct:Point"),
        )
        .expect("insert valid external struct");
    validate_hir_artifact_with_external_defs(&artifact, &external_defs)
        .expect("package validation accepts verified external struct");
    decode_sexp_with_external_defs(&encoded, &external_defs)
        .expect("decode_sexp_with_external_defs accepts verified external struct");

    // Wrong kind must also fail through decode_sexp_with_external_defs.
    let mut wrong_defs = ExternalDefinitionMap::new();
    wrong_defs
        .insert(
            ext_struct,
            expect_entry(ExternalDefKind::Enum, "pkg::point", "enum:Point"),
        )
        .expect("insert wrong kind");
    let decode_wrong_err = decode_sexp_with_external_defs(&encoded, &wrong_defs)
        .expect_err("decode_sexp_with_external_defs must reject wrong kind");
    assert!(matches!(
        decode_wrong_err,
        HirArtifactError::MalformedSnapshot { kind: "external definitions", ref detail }
            if detail.contains("Enum") && detail.contains("Struct")
    ));
}

#[test]
fn rejects_wrong_kind_for_nominal_and_variant_references() {
    let ext_id = DefId(USER_DEF_ID_BASE + 600);
    let struct_artifact = artifact_with_imported_sig_struct(ext_id);

    let mut wrong_struct = ExternalDefinitionMap::new();
    wrong_struct
        .insert(
            ext_id,
            expect_entry(ExternalDefKind::Enum, "pkg::point", "enum:Point"),
        )
        .expect("insert");
    let err = validate_hir_artifact_with_external_defs(&struct_artifact, &wrong_struct)
        .expect_err("wrong kind must fail");
    assert!(matches!(
        err,
        HirArtifactError::MalformedSnapshot { kind: "external definitions", ref detail }
            if detail.contains("Enum") && detail.contains("Struct")
    ));

    // Variant pattern expecting Variant must reject Struct.
    let mut variant_artifact = text_stub_artifact();
    let match_expr = HirExpression {
        id: HirId(10),
        kind: HirExpressionKind::Match {
            scrutinees: vec![HirExpression {
                id: HirId(11),
                kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(1)),
                ty: None,
                span: Span::default(),
            }],
            arms: vec![HirMatchArm {
                patterns: vec![HirPattern::Variant(ext_id, Vec::new())],
                body: HirExpression {
                    id: HirId(12),
                    kind: HirExpressionKind::Literal(radix_hir::HirLiteral::Int(0)),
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
    if let HirItemKind::Function(func) = &mut variant_artifact.hir.items[0].kind {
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

    let mut ok_variant = ExternalDefinitionMap::new();
    ok_variant
        .insert(
            ext_id,
            expect_entry(ExternalDefKind::Variant, "pkg::color", "variant:Color::Red"),
        )
        .expect("insert");
    validate_hir_artifact_with_external_defs(&variant_artifact, &ok_variant)
        .expect("matching Variant passes");

    let mut wrong_variant = ExternalDefinitionMap::new();
    wrong_variant
        .insert(
            ext_id,
            expect_entry(ExternalDefKind::Struct, "pkg::color", "struct:Red"),
        )
        .expect("insert");
    let err = validate_hir_artifact_with_external_defs(&variant_artifact, &wrong_variant)
        .expect_err("wrong kind variant must fail");
    assert!(matches!(
        err,
        HirArtifactError::MalformedSnapshot { kind: "external definitions", ref detail }
            if detail.contains("Struct") && detail.contains("Variant")
    ));
}

#[test]
fn rejects_unrecorded_out_of_bounds_def_id_even_when_other_externals_present() {
    let ext_recorded = DefId(USER_DEF_ID_BASE + 700);
    let ext_unrecorded = DefId(USER_DEF_ID_BASE + 701);
    let artifact = artifact_with_imported_sig_struct(ext_unrecorded);

    let mut external_defs = ExternalDefinitionMap::new();
    external_defs
        .insert(
            ext_recorded,
            expect_entry(ExternalDefKind::Struct, "pkg::other", "struct:Other"),
        )
        .expect("insert");
    let err = validate_hir_artifact_with_external_defs(&artifact, &external_defs)
        .expect_err("unrecorded DefId must fail");
    assert!(matches!(
        err,
        HirArtifactError::DanglingIndex { kind: "DefId", index, .. } if index == ext_unrecorded.0
    ));
}

#[test]
fn rejects_sentinel_builtin_empty_and_ambiguous_external_entries() {
    let mut map = ExternalDefinitionMap::new();
    assert!(matches!(
        map.insert(
            DefId(0),
            expect_entry(ExternalDefKind::Struct, "pkg::m", "struct:A"),
        ),
        Err(HirArtifactError::MalformedSnapshot {
            kind: "external definitions",
            ..
        })
    ));
    assert!(matches!(
        map.insert(
            DefId::INVALID,
            expect_entry(ExternalDefKind::Struct, "pkg::m", "struct:A"),
        ),
        Err(HirArtifactError::MalformedSnapshot {
            kind: "external definitions",
            ..
        })
    ));
    assert!(matches!(
        map.insert(
            DefId(1),
            expect_entry(ExternalDefKind::Struct, "pkg::m", "struct:A"),
        ),
        Err(HirArtifactError::MalformedSnapshot {
            kind: "external definitions",
            ..
        })
    ));
    assert!(matches!(
        map.insert(
            DefId(USER_DEF_ID_BASE + 10),
            expect_entry(ExternalDefKind::Struct, "", "struct:A"),
        ),
        Err(HirArtifactError::MalformedSnapshot {
            kind: "external definitions",
            ..
        })
    ));
    assert!(matches!(
        map.insert(
            DefId(USER_DEF_ID_BASE + 10),
            expect_entry(ExternalDefKind::Struct, "pkg::m", ""),
        ),
        Err(HirArtifactError::MalformedSnapshot {
            kind: "external definitions",
            ..
        })
    ));
    assert!(matches!(
        map.insert(
            DefId(USER_DEF_ID_BASE + 10),
            expect_entry(ExternalDefKind::Struct, "pkg\0m", "struct:A"),
        ),
        Err(HirArtifactError::MalformedSnapshot {
            kind: "external definitions",
            ..
        })
    ));
    assert!(matches!(
        map.insert(
            DefId(USER_DEF_ID_BASE + 10),
            expect_entry(ExternalDefKind::Struct, "pkg::m", "struct\0A"),
        ),
        Err(HirArtifactError::MalformedSnapshot {
            kind: "external definitions",
            ..
        })
    ));

    let id = DefId(USER_DEF_ID_BASE + 10);
    map.insert(
        id,
        expect_entry(ExternalDefKind::Struct, "pkg::a", "struct:Point"),
    )
    .expect("first insert");
    // Idempotent duplicate is allowed.
    map.insert(
        id,
        expect_entry(ExternalDefKind::Struct, "pkg::a", "struct:Point"),
    )
    .expect("identical duplicate is idempotent");
    // Conflicting duplicate is rejected as ambiguous.
    assert!(matches!(
        map.insert(
            id,
            expect_entry(ExternalDefKind::Struct, "pkg::b", "struct:Point"),
        ),
        Err(HirArtifactError::MalformedSnapshot { kind: "external definitions", ref detail })
            if detail.contains("ambiguous")
    ));

    // Sentinel DefId in artifact itself is rejected by package-scoped validation.
    let sentinel_artifact = artifact_with_imported_sig_struct(DefId(0));
    assert!(matches!(
        validate_hir_artifact_with_external_defs(&sentinel_artifact, &map),
        Err(HirArtifactError::MalformedSnapshot { kind: "external definitions", ref detail })
            if detail.contains("sentinel")
    ));
    let invalid_artifact = artifact_with_imported_sig_struct(DefId::INVALID);
    assert!(matches!(
        validate_hir_artifact_with_external_defs(&invalid_artifact, &map),
        Err(HirArtifactError::MalformedSnapshot { kind: "external definitions", ref detail })
            if detail.contains("sentinel")
    ));
}

#[test]
fn preserves_schema_wire_shape_and_isolated_provider_validation() {
    let ext = DefId(USER_DEF_ID_BASE + 800);
    let mut external_defs = ExternalDefinitionMap::new();
    external_defs
        .insert(
            ext,
            expect_entry(ExternalDefKind::Struct, "pkg::p", "struct:P"),
        )
        .expect("insert");

    let mut bad_schema = text_stub_artifact();
    bad_schema.schema_version = SCHEMA_VERSION + 1;
    assert!(matches!(
        validate_hir_artifact_with_external_defs(&bad_schema, &external_defs),
        Err(HirArtifactError::UnsupportedSchemaVersion { .. })
    ));

    let mut bad_shape = text_stub_artifact();
    bad_shape.shape_hash = wire_shape_hash().wrapping_add(1);
    assert!(matches!(
        validate_hir_artifact_with_external_defs(&bad_shape, &external_defs),
        Err(HirArtifactError::UnsupportedWireShape { .. })
    ));

    // Carried provider unit MUST NOT inherit consumer's external_defs!
    let mut artifact = text_stub_artifact();
    let base = text_stub_artifact();
    let (prov_types, _) = push_type(&TypeTable::new().snapshot(), Type::Struct(ext));
    artifact.provider_units.insert(
        "prov".to_owned(),
        ProviderCarriageEntryWire::Unit(Box::new(ProviderUnitWire {
            hir: base.hir,
            types: prov_types,
            authored_wide_int: base.authored_wide_int,
            resolved_generic_calls: base.resolved_generic_calls,
            conversion_policy_verdicts: base.conversion_policy_verdicts,
            interner: base.interner,
            resolver: base.resolver,
            conversation_constructor: base.conversation_constructor,
            tensor_edge_policies: base.tensor_edge_policies,
            shape_obligations: base.shape_obligations,
            radix_lanes: base.radix_lanes,
            kernel_eligibility: base.kernel_eligibility,
            nested: BTreeMap::new(),
            local_constant_facts: base.local_constant_facts,
        })),
    );
    let err = validate_hir_artifact_with_external_defs(&artifact, &external_defs)
        .expect_err("carried provider must not borrow consumer external_defs");
    assert!(matches!(
        err,
        HirArtifactError::DanglingIndex { kind: "DefId", index, .. } if index == ext.0
    ));
}

#[test]
fn rejects_external_def_colliding_with_local_hir_declaration() {
    let artifact = text_stub_artifact();
    let local_id = artifact.hir.items[0].def_id;
    let mut external_defs = ExternalDefinitionMap::new();
    external_defs
        .insert(
            local_id,
            expect_entry(ExternalDefKind::Function, "pkg::other", "fn:shadow"),
        )
        .expect("insert non-sentinel id");
    let err = validate_hir_artifact_with_external_defs(&artifact, &external_defs)
        .expect_err("external DefId colliding with local item must fail");
    assert!(matches!(
        err,
        HirArtifactError::MalformedSnapshot { kind: "external definitions", ref detail }
            if detail.contains("collides with local HIR declaration")
    ));
}

#[test]
fn rejects_wrong_kind_for_contract_roles() {
    let ext_role = DefId(USER_DEF_ID_BASE + 900);
    let mut artifact = text_stub_artifact();
    artifact.contract_roles.ordering = Some(ext_role);

    let mut ok = ExternalDefinitionMap::new();
    ok.insert(
        ext_role,
        expect_entry(ExternalDefKind::Interface, "pkg::order", "interface:Ord"),
    )
    .expect("insert interface");
    validate_hir_artifact_with_external_defs(&artifact, &ok)
        .expect("interface satisfies contract role");

    let mut wrong = ExternalDefinitionMap::new();
    wrong
        .insert(
            ext_role,
            expect_entry(ExternalDefKind::Struct, "pkg::order", "struct:Ord"),
        )
        .expect("insert struct");
    let err = validate_hir_artifact_with_external_defs(&artifact, &wrong)
        .expect_err("struct must not satisfy contract role");
    assert!(matches!(
        err,
        HirArtifactError::MalformedSnapshot { kind: "external definitions", ref detail }
            if detail.contains("Struct") && detail.contains("Interface")
    ));

    // Standalone validation must still reject the external contract role.
    let standalone_err =
        validate_hir_artifact(&artifact).expect_err("standalone must reject external role");
    assert!(matches!(
        standalone_err,
        HirArtifactError::DanglingIndex { kind: "DefId", index, .. } if index == ext_role.0
    ));
}
