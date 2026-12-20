use std::collections::BTreeMap;

use radix_hir::{
    HirFunction, HirId, HirItem, HirItemKind, HirModule, HirPresentation, LibraryRegistry,
};
use radix_hir_fhir::{
    ContractRolesWire, DisplayTokensWire, EligibilityReasonWire, EligibilityStatusWire,
    FunctionEligibilityWire, FunctionFactTableWire, FunctionProvenanceTableWire, HirArtifact,
    KernelEligibilityWire, KernelExtentConditionWire, KernelNumericPolicyWire, KernelPrimitiveWire,
    KernelRangeExprWire, KernelRequirementFailureWire, KernelRequirementWire,
    KernelRequirementsWire, KernelTargetRequirementWire, KernelTargetWire, KernelTrappingStoreWire,
    KernelValueRangeWire, KernelWideIntermediateWire, KernelWidthRequirementWire, ResolverSnapshot,
    SCHEMA_VERSION, ShapeObligationTableWire, SourceIdentity, TensorEdgePolicyTableWire,
    decode_sexp, decode_sexp_with_kernel_facts, encode_sexp, wire_shape_hash,
};
use radix_lexer::{Span, Symbol};
use radix_syntax::CallablePosture;
use radix_types::{DefId, NumericWidth, TypeTable};

fn sample_artifact(kernel_def: DefId) -> HirArtifact {
    let item = HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id: kernel_def,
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
            is_arena: false,
            is_kernel: true,
            field_walk_template: false,
            field_walk_instance: false,
            test: None,
        })),
        span: Span::default(),
    };
    HirArtifact {
        schema_version: SCHEMA_VERSION,
        shape_hash: wire_shape_hash(),
        source_identity: SourceIdentity {
            content_hash: "abc123".to_string(),
            relative_path: "test.faber".to_string(),
        },
        portable_policy: String::new(),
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
        interner: vec!["k".to_owned()],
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
        callable_discipline: Vec::new(),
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
                kernel_def,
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
        deprecations: Default::default(),
    }
}

#[test]
fn canonical_kernel_requirements_omit_hardcoded_targets_and_keep_schema_169_shape() {
    assert_eq!(SCHEMA_VERSION, 169);
    assert_eq!(wire_shape_hash(), 8_636_301_201_451_487_047);

    let kernel_def = DefId(radix_types::USER_DEF_ID_BASE);
    let mut artifact = sample_artifact(kernel_def);
    let span = Span::new(1, 5);
    let width_u64 = KernelWidthRequirementWire {
        span,
        primitive: KernelPrimitiveWire::Numerus,
        width: NumericWidth::U64,
        policy: KernelNumericPolicyWire::Exact,
    };
    let trap = KernelTrappingStoreWire {
        span: Span::new(6, 10),
        width: NumericWidth::I8,
    };
    let extent = KernelExtentConditionWire {
        span: Span::new(11, 15),
        range: KernelValueRangeWire {
            minimum: KernelRangeExprWire::Constant(0),
            maximum: KernelRangeExprWire::Constant(16),
        },
        minimum: 0,
        maximum: 16,
    };
    let wide_native_span = Span::new(20, 24);
    let wide_non_native_span = Span::new(25, 29);
    let divide_failure = KernelRequirementFailureWire::DivideByZeroPossible {
        span: Span::new(30, 34),
    };
    artifact
        .kernel_requirements
        .kernels
        .push(KernelRequirementWire {
            def_id: kernel_def,
            name: "k".into(),
            carried_intermediates: vec![],
            target_reports: vec![
                KernelTargetRequirementWire {
                    target: KernelTargetWire::MirAmd,
                    admitted: false,
                    recursive: false,
                    callees: vec![],
                    widths: vec![width_u64.clone()],
                    extent_conditions: vec![extent.clone()],
                    trapping_stores: vec![trap.clone()],
                    failures: vec![
                        divide_failure.clone(),
                        KernelRequirementFailureWire::CheckedStoreLoweringUnsupported {
                            span: trap.span,
                            width: trap.width,
                        },
                        KernelRequirementFailureWire::UnsupportedIntegerWidth {
                            span: width_u64.span,
                            width: width_u64.width,
                        },
                        KernelRequirementFailureWire::UnsupportedIntegerWidth {
                            span: wide_native_span,
                            width: NumericWidth::U64,
                        },
                        KernelRequirementFailureWire::UnsupportedIntegerWidth {
                            span: wide_non_native_span,
                            width: NumericWidth::U64,
                        },
                    ],
                },
                KernelTargetRequirementWire {
                    target: KernelTargetWire::MirMetal,
                    admitted: false,
                    recursive: false,
                    callees: vec![],
                    widths: vec![width_u64.clone()],
                    extent_conditions: vec![extent.clone()],
                    trapping_stores: vec![trap.clone()],
                    failures: vec![
                        divide_failure.clone(),
                        KernelRequirementFailureWire::UnsupportedIntegerWidth {
                            span: wide_non_native_span,
                            width: NumericWidth::U64,
                        },
                    ],
                },
            ],
        });

    let encoded = encode_sexp(&artifact).expect("encode canonical HIR");
    let section_start = encoded
        .find("kernel-requirements")
        .and_then(|pos| encoded[..pos].rfind('('))
        .expect("kernel-requirements section present");
    let section_slice = &encoded[section_start..];
    let section_end = section_slice
        .find("(discard-exprs")
        .expect("discard-exprs section follows kernel-requirements");
    let kernel_section = &section_slice[..section_end];
    assert!(
        !kernel_section.contains("mir-amd"),
        "canonical kernel-requirements must not contain mir-amd: {kernel_section}"
    );
    assert!(
        !kernel_section.contains("mir-metal"),
        "canonical kernel-requirements must not contain mir-metal: {kernel_section}"
    );
    assert!(
        !kernel_section.contains("report "),
        "canonical kernel-requirements must not contain per-target report nodes: {kernel_section}"
    );
    assert!(
        kernel_section.contains("facts"),
        "canonical kernel-requirements must encode target-neutral facts: {kernel_section}"
    );

    let (decoded, neutral_facts) =
        decode_sexp_with_kernel_facts(&encoded).expect("decode canonical HIR");
    assert!(
        decoded.kernel_requirements.kernels[0]
            .target_reports
            .is_empty(),
        "canonical decode must not materialize hardcoded target reports"
    );
    assert_eq!(neutral_facts.len(), 1);
    let facts = &neutral_facts[0];
    assert_eq!(facts.def_id, kernel_def);
    assert_eq!(facts.widths, vec![width_u64]);
    assert_eq!(facts.extent_conditions, vec![extent]);
    assert_eq!(facts.trapping_stores, vec![trap]);
    assert_eq!(facts.failures, vec![divide_failure]);
    assert_eq!(
        facts.wide_intermediates,
        vec![
            KernelWideIntermediateWire {
                span: wide_native_span,
                width: NumericWidth::U64,
                native: true,
            },
            KernelWideIntermediateWire {
                span: wide_non_native_span,
                width: NumericWidth::U64,
                native: false,
            },
        ]
    );

    // Dangling callee in neutral facts must be rejected by integrity validation.
    let bad_callee = encoded.replace("(callees)", "(callees (def user 999))");
    assert_ne!(bad_callee, encoded);
    assert!(
        decode_sexp(&bad_callee).is_err(),
        "dangling callee DefId in neutral facts must fail decode"
    );

    // Legacy schema-169 `(reports (report mir-amd ...))` payloads must still decode.
    let legacy = format!(
        "{}(kernel-requirements (kernel (def user {}) \"k\" (reports (report mir-amd #true #false (callees) (widths) (extents) (traps) (failures))) (carried)))\n{}",
        &encoded[..section_start],
        kernel_def.0 - radix_types::USER_DEF_ID_BASE,
        &section_slice[section_end..],
    );
    let (legacy_decoded, legacy_neutral) =
        decode_sexp_with_kernel_facts(&legacy).expect("legacy reports node must decode");
    assert!(legacy_neutral.is_empty());
    assert_eq!(
        legacy_decoded.kernel_requirements.kernels[0]
            .target_reports
            .len(),
        1
    );
    assert_eq!(
        legacy_decoded.kernel_requirements.kernels[0].target_reports[0].target,
        KernelTargetWire::MirAmd
    );
}
