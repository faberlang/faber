use std::collections::BTreeMap;

use radix_hir::{
    HirFunction, HirId, HirItem, HirItemKind, HirModule, HirPresentation, LibraryRegistry,
};
use radix_hir_fhir::{
    ContractRolesWire, DisplayTokensWire, EligibilityReasonWire, EligibilityStatusWire,
    FunctionEligibilityWire, FunctionFactTableWire, FunctionProvenanceTableWire, HirArtifact,
    HirArtifactError, KernelEligibilityWire, KernelRequirementsWire, ResolverSnapshot,
    SCHEMA_VERSION, ShapeObligationTableWire, SourceIdentity, TensorEdgePolicyTableWire,
    decode_sexp, encode_sexp, wire_shape_hash,
};
use radix_lexer::{Span, Symbol};
use radix_sexp::sexp::Sexp;
use radix_syntax::CallablePosture;
use radix_types::{DefId, TypeTable};

fn sample_artifact(is_arena: bool) -> HirArtifact {
    let item = HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id: DefId(radix_types::USER_DEF_ID_BASE),
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: Symbol(0),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty: None,
            err_ty: None,
            body: None,
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: false,
            is_readonly: false,
            is_static: false,
            is_arena,
            is_kernel: false,
            field_walk_template: false,
            field_walk_instance: false,
            test: None,
        })),
        span: Span::default(),
    };
    HirArtifact {
        schema_version: SCHEMA_VERSION,
        portable_policy: String::new(),
        shape_hash: wire_shape_hash(),
        source_identity: SourceIdentity {
            content_hash: "abc123".to_string(),
            relative_path: "test.faber".to_string(),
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
        interner: vec!["f".to_string()],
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
                DefId(radix_types::USER_DEF_ID_BASE),
                FunctionEligibilityWire {
                    status: EligibilityStatusWire::Unproven,
                    reasons: vec![EligibilityReasonWire::MissingBody],
                    dependencies: Vec::new(),
                },
            )],
        },
        tensor_edge_policies: TensorEdgePolicyTableWire::default(),
        display_tokens: DisplayTokensWire {
            true_: "true".to_string(),
            false_: "false".to_string(),
            none: "none".to_string(),
            tuple: "tuple".to_string(),
        },
        conversation_constructor: None,
        discard_binding_exprs: Vec::new(),
        callable_discipline: Vec::new(),
        deprecations: Default::default(),
    }
}

fn find_flags_mut(v: &mut Sexp) -> Option<&mut Vec<Sexp>> {
    let Sexp::List(items) = v else {
        return None;
    };
    if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "flags") {
        return Some(items);
    }
    items.iter_mut().find_map(find_flags_mut)
}

#[test]
fn hir_function_is_arena_roundtrips_at_current_schema() {
    assert_eq!(SCHEMA_VERSION, 178);
    // The artifact-root reflection currently omits HirSpaceExprKind; its
    // Mapping and Relation variants are checked separately by direct reflection.
    assert_eq!(wire_shape_hash(), 9_948_451_955_429_106_386);

    for is_arena in [false, true] {
        let artifact = sample_artifact(is_arena);
        let text = encode_sexp(&artifact).expect("encode artifact");
        let mut sexp = radix_hir_fhir::sexp::parse_text(&text).expect("parse sexp");
        let flags = find_flags_mut(&mut sexp).expect("function flags node");
        assert_eq!(flags.len(), 11, "flags tag + 10 booleans");
        assert_eq!(flags[10], Sexp::Bool(is_arena));

        let decoded = decode_sexp(&text).expect("decode artifact");
        assert_eq!(decoded.schema_version, SCHEMA_VERSION);
        assert_eq!(decoded.shape_hash, wire_shape_hash());
        let HirItemKind::Function(func) = &decoded.hir.items[0].kind else {
            panic!("expected function item");
        };
        assert_eq!(func.is_arena, is_arena);
        assert!(!func.is_async);
        assert!(!func.is_generator);
        assert!(!func.is_capturing);
        assert!(!func.is_pure);
        assert!(!func.is_readonly);
        assert!(!func.is_static);
        assert!(!func.is_kernel);
        assert!(!func.field_walk_template);
        assert!(!func.field_walk_instance);
    }

    let artifact = sample_artifact(true);
    let text = encode_sexp(&artifact).expect("encode artifact");
    let mut sexp = radix_hir_fhir::sexp::parse_text(&text).expect("parse sexp");
    let flags = find_flags_mut(&mut sexp).expect("function flags node");
    flags.pop();
    assert_eq!(flags.len(), 10);
    let short_text = sexp.to_string_pretty();
    assert!(matches!(
        decode_sexp(&short_text),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));

    let mut old = sample_artifact(false);
    old.schema_version = 177;
    let old_bytes = encode_sexp(&old).expect("encode old schema");
    assert!(matches!(
        decode_sexp(&old_bytes),
        Err(HirArtifactError::UnsupportedSchemaVersion {
            found: 177,
            expected,
        }) if expected == SCHEMA_VERSION
    ));
}
