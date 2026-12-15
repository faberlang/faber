use crate::artifact::{FileExportSnapshot, FileInterfaceSnapshot, ResolverSnapshot};
use crate::test_support::text_stub_artifact;
use crate::{HirArtifactError, SCHEMA_VERSION, decode_sexp, encode_sexp};
use radix_hir::HirItemKind;
use radix_lexer::Symbol;
use radix_types::{FuncSig, ParamType, SemanticParamMode, Type, TypeTable};

fn rational_fixture() -> crate::HirArtifact {
    let mut artifact = text_stub_artifact();
    let mut types = TypeTable::new();
    let rational = types.rational();
    let optional = types.option(rational);
    let map = types.map(rational, optional);
    let sig = FuncSig {
        type_params: vec![],
        params: vec![ParamType {
            ty: map,
            mode: SemanticParamMode::Owned,
            optional: false,
            sponte: false,
        }],
        ret: optional,
        err: None,
        is_async: false,
        is_generator: false,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let callback = types.function(sig.clone());
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("function fixture")
    };
    function.ret_ty = Some(callback);
    artifact.types = types.snapshot();
    artifact.resolver = ResolverSnapshot {
        namespace_exports: vec![],
        file_interfaces: vec![(
            Symbol(0),
            FileInterfaceSnapshot {
                shader_contract_roles: vec![],
                module_deprecation: None,
                deprecated: vec![],
                deprecated_members: vec![],
                eligibility_contracts: vec![],
                device_contracts: vec![],
                exports: vec![(Symbol(1), FileExportSnapshot::Function(sig))],
                unavailable: vec![],
                const_values: vec![],
                const_members: vec![],
                canonical_exports: vec![],
                tensor_edge_policy_requirements: vec![],
                field_walk_templates: vec![],
                air_callables: vec![],
                identity: None,
            },
        )],
        used_namespaces: vec![],
        imported_nominal_types: vec![],
        ambiguous_imported_nominal_types: vec![],
        conversion_rows: vec![],
        module_bindings: vec![],
        selective_shader_contract_roles: vec![],
    };
    let provider = crate::ProviderUnitWire {
        hir: artifact.hir.clone(),
        types: artifact.types.clone(),
        authored_wide_int: None,
        resolved_generic_calls: vec![],
        conversion_policy_verdicts: vec![],
        interner: artifact.interner.clone(),
        resolver: artifact.resolver.clone(),
        conversation_constructor: artifact.conversation_constructor,
        tensor_edge_policies: artifact.tensor_edge_policies.clone(),
        radix_lanes: vec![],
        kernel_eligibility: artifact.kernel_eligibility.clone(),
        shape_obligations: artifact.shape_obligations.clone(),
        nested: Default::default(),
        local_constant_facts: vec![],
    };
    artifact.provider_units.insert(
        "provider".to_owned(),
        crate::ProviderCarriageEntryWire::Unit(Box::new(provider)),
    );
    artifact
}

#[test]
fn rational_round_trip_nested_hir_and_imported_function() {
    let artifact = rational_fixture();
    let text = encode_sexp(&artifact).unwrap();
    assert!(text.contains("(rational)"));
    let decoded = decode_sexp(&text).unwrap();
    assert_eq!(decoded, artifact);
    let types = TypeTable::from_snapshot(decoded.types).unwrap();
    let HirItemKind::Function(function) = &decoded.hir.items[0].kind else {
        panic!("function")
    };
    let Type::Func(sig) = types.get(function.ret_ty.unwrap()) else {
        panic!("callback")
    };
    let Type::Map(key, value) = types.get(sig.params[0].ty) else {
        panic!("map")
    };
    assert_eq!(types.get(*key), &Type::Rational);
    assert_eq!(types.get(*value), &Type::Option(*key));
    assert_eq!(sig.ret, *value);
    let FileExportSnapshot::Function(imported) =
        &decoded.resolver.file_interfaces[0].1.exports[0].1
    else {
        panic!("import")
    };
    assert_eq!(imported, sig);
    let loaded = crate::loaded::load_sexp(&text).unwrap();
    let crate::loaded::LoadedProviderEntry::Unit(provider) = &loaded.provider_units["provider"]
    else {
        panic!("provider")
    };
    let HirItemKind::Function(provider_function) = &provider.artifact.hir.items[0].kind else {
        panic!("provider function")
    };
    let Type::Func(provider_sig) = provider.types.get(provider_function.ret_ty.unwrap()) else {
        panic!("provider callback")
    };
    let Type::Map(provider_key, provider_value) = provider.types.get(provider_sig.params[0].ty)
    else {
        panic!("provider map")
    };
    assert_eq!(provider.types.get(*provider_key), &Type::Rational);
    assert_eq!(
        provider.types.get(*provider_value),
        &Type::Option(*provider_key)
    );
}

#[test]
fn rational_rejects_old_version_and_malformed_tags() {
    const { assert!(SCHEMA_VERSION >= 161) };
    let mut artifact = rational_fixture();
    artifact.schema_version = SCHEMA_VERSION - 1;
    let old = encode_sexp(&artifact).unwrap();
    assert!(
        matches!(decode_sexp(&old), Err(HirArtifactError::UnsupportedSchemaVersion { found, expected }) if found == SCHEMA_VERSION - 1 && expected == SCHEMA_VERSION)
    );
    artifact.schema_version = SCHEMA_VERSION;
    let text = encode_sexp(&artifact).unwrap();
    for malformed in ["(rational 1)", "(rational-unknown)"] {
        let bad = text.replacen("(rational)", malformed, 1);
        assert_ne!(bad, text);
        assert!(decode_sexp(&bad).is_err(), "accepted {malformed}");
    }
}
