//! Round-trip, forward-compatibility, and header-admission tests for Canonical HIR `format 1`.

use std::collections::BTreeMap;

use radix_hir::{
    HirExpression, HirExpressionKind, HirField, HirFunction, HirId, HirItem, HirItemKind,
    HirLiteral, HirMethod, HirModule, HirPresentation, HirReceiver, HirStruct, LibraryBinding,
    LibraryIdentity, LibraryItem, LibraryItemKind, LibraryProvider, LibraryRegistry,
};
use radix_hir_fhir::{
    CANONICAL_FORMAT_VERSION, ContractRolesWire, DisplayTokensWire, EligibilityReasonWire,
    EligibilityStatusWire, FEATURE_RATIONAL_V1, FEATURE_TARGETED_BREAK_V1, FunctionEligibilityWire,
    FunctionFactTableWire, FunctionProvenanceTableWire, HirArtifact, HirArtifactError,
    KernelEligibilityWire, KernelNumericPolicyWire, KernelPrimitiveWire,
    KernelRequirementFailureWire, KernelRequirementWire, KernelRequirementsWire,
    KernelTargetRequirementWire, KernelTargetWire, KernelWidthRequirementWire,
    ProviderCarriageEntryWire, ProviderUnitWire, ResolverSnapshot, SCHEMA_VERSION,
    ShapeObligationTableWire, SourceIdentity, TensorEdgePolicyTableWire,
    compute_required_feature_tags, compute_required_features, decode_canonical_bfab,
    decode_canonical_header_bfab, decode_canonical_header_sexp, decode_canonical_sexp, decode_sexp,
    encode_canonical_bfab, encode_canonical_sexp, encode_canonical_sexp_compact, encode_sexp,
    sexp::parse_text, wire_shape_hash,
};
use radix_lexer::{Span, Symbol};
use radix_sexp::bfab::{
    BfabLimits, SECTION_FLAG_ITEM_INDEX, SexpSectionSpec, decode_sexp_container,
    encode_sexp_container,
};
use radix_sexp::sexp::Sexp;
use radix_syntax::CallablePosture;
use radix_types::{DefId, Type, TypeTable, USER_DEF_ID_BASE};

fn empty_resolver() -> ResolverSnapshot {
    ResolverSnapshot {
        namespace_exports: Vec::new(),
        file_interfaces: Vec::new(),
        used_namespaces: Vec::new(),
        imported_nominal_types: Vec::new(),
        ambiguous_imported_nominal_types: Vec::new(),
        conversion_rows: Vec::new(),
        module_bindings: Vec::new(),
        selective_shader_contract_roles: Vec::new(),
    }
}

fn sample_canonical_artifact(
    is_arena: bool,
    with_rational: bool,
    with_provider_rational: bool,
) -> HirArtifact {
    let fn_def = DefId(USER_DEF_ID_BASE);
    let struct_def = DefId(USER_DEF_ID_BASE + 1);
    let method_def = DefId(USER_DEF_ID_BASE + 2);
    let lib_def = DefId(USER_DEF_ID_BASE + 3);
    let lib_item_def = DefId(USER_DEF_ID_BASE + 4);
    let field_def = DefId(USER_DEF_ID_BASE + 5);

    let mut types = TypeTable::new();
    let int_ty = types.intern(Type::Primitive(radix_types::Primitive::Int));
    let ret_ty = if with_rational {
        Some(types.intern(Type::Rational))
    } else {
        Some(int_ty)
    };

    let func = HirItem {
        annotations: Vec::new(),
        id: HirId(0),
        def_id: fn_def,
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: Symbol(0),
            type_params: Vec::new(),
            params: Vec::new(),
            cli_args: None,
            ret_ty,
            err_ty: None,
            body: None,
            posture: CallablePosture::SyncFinite,
            is_async: false,
            is_generator: false,
            is_capturing: false,
            is_pure: true,
            is_readonly: false,
            is_static: false,
            is_arena,
            is_kernel: true,
            field_walk_template: false,
            field_walk_instance: false,
            test: None,
        })),
        span: Span::new(10, 24),
    };
    let struct_item = HirItem {
        annotations: Vec::new(),
        id: HirId(1),
        def_id: struct_def,
        kind: HirItemKind::Struct(HirStruct {
            name: Symbol(1),
            type_params: Vec::new(),
            fields: vec![HirField {
                def_id: field_def,
                name: Symbol(2),
                ty: int_ty,
                modifier: None,
                sponte: false,
                annotations: Vec::new(),
                init: None,
                span: Span::new(30, 35),
            }],
            methods: vec![HirMethod {
                def_id: method_def,
                func: HirFunction {
                    name: Symbol(3),
                    type_params: Vec::new(),
                    params: Vec::new(),
                    cli_args: None,
                    ret_ty: Some(int_ty),
                    err_ty: None,
                    body: None,
                    posture: CallablePosture::SyncFinite,
                    is_async: false,
                    is_generator: false,
                    is_capturing: false,
                    is_pure: false,
                    is_readonly: true,
                    is_static: false,
                    is_arena,
                    is_kernel: false,
                    field_walk_template: false,
                    field_walk_instance: false,
                    test: None,
                },
                annotations: Vec::new(),
                receiver: HirReceiver::Ref,
                span: Span::new(40, 50),
            }],
            implements: Vec::new(),
        }),
        span: Span::new(25, 55),
    };

    let mut libraries = LibraryRegistry::default();
    let lib_identity = LibraryIdentity {
        provider: LibraryProvider::Builtin("norma".to_owned()),
        module_path: vec!["json".to_owned()],
    };
    libraries.bindings.insert(
        lib_def,
        LibraryBinding {
            local_def_id: lib_def,
            identity: lib_identity.clone(),
            rust_runtime_module: Some("legacy_rust_rt::json".to_owned()),
            rust_runtime_methods: BTreeMap::from([("parse".to_owned(), "rt_parse".to_owned())]),
        },
    );
    libraries.items.insert(
        lib_item_def,
        LibraryItem {
            def_id: lib_item_def,
            identity: lib_identity,
            exported_name: "JsonValue".to_owned(),
            kind: LibraryItemKind::Struct,
            is_failable: false,
            is_async: false,
            rust_runtime_type: Some("legacy_rust_rt::Value".to_owned()),
            elide_rust_decl: true,
        },
    );
    libraries
        .exports
        .insert(lib_def, ["JsonValue".to_owned()].into_iter().collect());
    libraries
        .reexports
        .insert((lib_def, "JsonValue".to_owned()), "norma:json".to_owned());

    let mut kernel_requirements = KernelRequirementsWire::default();
    kernel_requirements.kernels.push(KernelRequirementWire {
        def_id: fn_def,
        name: "k".to_owned(),
        carried_intermediates: Vec::new(),
        target_reports: vec![
            KernelTargetRequirementWire {
                target: KernelTargetWire::MirAmd,
                admitted: false,
                recursive: false,
                callees: Vec::new(),
                widths: vec![KernelWidthRequirementWire {
                    span: Span::new(12, 18),
                    primitive: KernelPrimitiveWire::Numerus,
                    width: radix_types::NumericWidth::I64,
                    policy: KernelNumericPolicyWire::Exact,
                }],
                extent_conditions: Vec::new(),
                trapping_stores: Vec::new(),
                failures: vec![KernelRequirementFailureWire::DivideByZeroPossible {
                    span: Span::new(12, 18),
                }],
            },
            KernelTargetRequirementWire {
                target: KernelTargetWire::MirMetal,
                admitted: false,
                recursive: false,
                callees: Vec::new(),
                widths: vec![KernelWidthRequirementWire {
                    span: Span::new(12, 18),
                    primitive: KernelPrimitiveWire::Numerus,
                    width: radix_types::NumericWidth::I64,
                    policy: KernelNumericPolicyWire::Exact,
                }],
                extent_conditions: Vec::new(),
                trapping_stores: Vec::new(),
                failures: vec![KernelRequirementFailureWire::DivideByZeroPossible {
                    span: Span::new(12, 18),
                }],
            },
        ],
    });

    let mut provider_units = BTreeMap::new();
    if with_provider_rational {
        let mut p_types = TypeTable::new();
        let _ = p_types.intern(Type::Rational);
        let p_def = DefId(USER_DEF_ID_BASE + 10);
        provider_units.insert(
            "./helper".to_owned(),
            ProviderCarriageEntryWire::Unit(Box::new(ProviderUnitWire {
                hir: HirModule {
                    items: vec![HirItem {
                        annotations: Vec::new(),
                        id: HirId(0),
                        def_id: p_def,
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
                    }],
                    entry: None,
                    entry_annotations: Vec::new(),
                    entry_args_name: None,
                    entry_is_async: false,
                },
                types: p_types.snapshot(),
                authored_wide_int: None,
                resolved_generic_calls: Vec::new(),
                conversion_policy_verdicts: Vec::new(),
                interner: vec!["helper_fn".to_owned()],
                resolver: empty_resolver(),
                conversation_constructor: None,
                tensor_edge_policies: TensorEdgePolicyTableWire::default(),
                radix_lanes: Vec::new(),
                kernel_eligibility: KernelEligibilityWire {
                    functions: vec![(
                        p_def,
                        FunctionEligibilityWire {
                            status: EligibilityStatusWire::Unproven,
                            reasons: vec![EligibilityReasonWire::MissingBody],
                            dependencies: Vec::new(),
                        },
                    )],
                },
                shape_obligations: ShapeObligationTableWire::default(),
                nested: BTreeMap::new(),
                local_constant_facts: Vec::new(),
            })),
        );
    }

    HirArtifact {
        schema_version: SCHEMA_VERSION,
        shape_hash: wire_shape_hash(),
        source_identity: SourceIdentity {
            content_hash: "deadbeef".to_owned(),
            relative_path: "src/sample.fab".to_owned(),
        },
        portable_policy: String::new(),
        hir: HirModule {
            items: vec![func, struct_item],
            entry: None,
            entry_annotations: Vec::new(),
            entry_args_name: None,
            entry_is_async: false,
        },
        presentation: HirPresentation::empty(),
        cli_program: None,
        types: types.snapshot(),
        authored_wide_int: None,
        resolved_generic_calls: Vec::new(),
        conversion_policy_verdicts: Vec::new(),
        radix_lanes: Vec::new(),
        interner: vec![
            "k".to_owned(),
            "Boxed".to_owned(),
            "x".to_owned(),
            "m".to_owned(),
        ],
        resolver: empty_resolver(),
        libraries,
        function_facts: FunctionFactTableWire {
            entries: Vec::new(),
            entry: None,
        },
        callable_discipline: Vec::new(),
        resolved_uses: Vec::new(),
        analysis_stamp: 0,
        gpu_builtins: Vec::new(),
        capability_provenance: FunctionProvenanceTableWire::default(),
        provider_units,
        local_constant_facts: Vec::new(),
        shape_obligations: ShapeObligationTableWire::default(),
        contract_roles: ContractRolesWire::default(),
        kernel_requirements,
        kernel_eligibility: KernelEligibilityWire {
            functions: vec![
                (
                    fn_def,
                    FunctionEligibilityWire {
                        status: EligibilityStatusWire::Unproven,
                        reasons: vec![EligibilityReasonWire::MissingBody],
                        dependencies: Vec::new(),
                    },
                ),
                (
                    method_def,
                    FunctionEligibilityWire {
                        status: EligibilityStatusWire::Unproven,
                        reasons: vec![EligibilityReasonWire::MissingBody],
                        dependencies: Vec::new(),
                    },
                ),
            ],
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
        deprecations: Default::default(),
    }
}

fn find_nodes_mut<'a>(root: &'a mut Sexp, tag: &str, out: &mut Vec<&'a mut Vec<Sexp>>) {
    let Sexp::List(items) = root else {
        return;
    };
    if matches!(items.first(), Some(Sexp::Symbol(actual)) if actual == tag) {
        out.push(items);
        return;
    }
    for item in items {
        find_nodes_mut(item, tag, out);
    }
}

fn collect_function_nodes(root: &Sexp) -> Vec<&[Sexp]> {
    let mut out = Vec::new();
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        if let Sexp::List(items) = node {
            if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "function") {
                out.push(items.as_slice());
            } else {
                for item in items {
                    stack.push(item);
                }
            }
        }
    }
    out
}

#[test]
fn canonical_format_1_roundtrips_text_and_bfab_without_wire_shape_or_legacy_slots() {
    assert_eq!(CANONICAL_FORMAT_VERSION, 1);
    assert_eq!(SCHEMA_VERSION, 172);
    assert_eq!(wire_shape_hash(), 8_886_903_966_102_475_540);

    for is_arena in [false, true] {
        let artifact = sample_canonical_artifact(is_arena, false, false);
        assert!(compute_required_feature_tags(&artifact).is_empty());

        let pretty = encode_canonical_sexp(&artifact).expect("encode canonical pretty");
        let compact = encode_canonical_sexp_compact(&artifact).expect("encode canonical compact");
        let bfab = encode_canonical_bfab(&artifact).expect("encode canonical bfab");

        // Header shape: `(hir (format 1) (requires ()) ...)`, zero wire_shape_hash,
        // zero retired Rust runtime mappings, zero hardcoded kernel targets.
        let shape_hash_decimal = wire_shape_hash().to_string();
        assert!(
            !pretty.contains(&shape_hash_decimal),
            "wire_shape_hash leaked into canonical HIR"
        );
        assert!(
            !pretty.contains("legacy_rust_rt"),
            "retired rust_runtime_* leaked"
        );
        assert!(!pretty.contains("mir-amd"), "hardcoded mir-amd leaked");
        assert!(!pretty.contains("mir-metal"), "hardcoded mir-metal leaked");
        assert!(
            !pretty.contains("(report "),
            "legacy per-target report node leaked"
        );
        assert!(
            compact.starts_with("(hir (format 1) (requires ())"),
            "canonical compact root header mismatch: {}",
            &compact[..compact.len().min(60)]
        );
        assert!(
            pretty.contains("(format 1)"),
            "canonical header must carry `(format 1)`"
        );
        assert!(
            pretty.contains("(requires ())"),
            "plain program must emit `(requires ())`"
        );

        let header_text = decode_canonical_header_sexp(&pretty).expect("header sexp");
        assert_eq!(header_text.format, 1);
        assert!(header_text.requires.is_empty());

        // BFAB v1 container framing + O(1) header seek via ITEM_INDEX.
        let container =
            decode_sexp_container(&bfab, &BfabLimits::default()).expect("decode container");
        assert_eq!(container.sections.len(), 1);
        assert_eq!(container.sections[0].entry.name, "hir");
        assert_eq!(container.sections[0].entry.tier_schema_version, 1);
        assert_eq!(
            container.sections[0].entry.encoding_flags,
            SECTION_FLAG_ITEM_INDEX
        );

        let header_bfab = decode_canonical_header_bfab(&bfab).expect("header bfab");
        assert_eq!(header_bfab, header_text);

        // Verify `is_arena` uses tagged `(meta (is-arena #true))` instead of positional flags[9].
        let tree = parse_text(&pretty).expect("parse canonical");
        let fns = collect_function_nodes(&tree);
        assert_eq!(fns.len(), 2, "root fn + struct method");
        for fn_node in fns {
            let Sexp::List(flags) = &fn_node[9] else {
                panic!("expected flags list");
            };
            assert_eq!(
                flags.len(),
                10,
                "flags tag + 9 core booleans (no positional is_arena)"
            );
            if is_arena {
                assert_eq!(fn_node.len(), 12, "function + trailing meta node");
                assert_eq!(
                    fn_node[11],
                    Sexp::List(vec![
                        Sexp::Symbol("meta".to_owned()),
                        Sexp::List(vec![Sexp::Symbol("is-arena".to_owned()), Sexp::Bool(true),]),
                    ])
                );
            } else {
                assert_eq!(fn_node.len(), 11, "default is_arena=false omits meta node");
            }
        }

        // Round-trip both text and BFAB identically.
        let from_pretty = decode_canonical_sexp(&pretty).expect("decode canonical pretty");
        let from_compact = decode_canonical_sexp(&compact).expect("decode canonical compact");
        let from_bfab = decode_canonical_bfab(&bfab).expect("decode canonical bfab");
        assert_eq!(from_pretty, from_compact);
        assert_eq!(from_pretty, from_bfab);
        assert_eq!(from_pretty.format, 1);
        assert!(from_pretty.requires.is_empty());
        assert_eq!(from_pretty.kernel_facts.len(), 1);
        assert!(
            from_pretty.artifact.kernel_requirements.kernels[0]
                .target_reports
                .is_empty()
        );

        // Retired Rust-runtime slots default empty/false after canonical decode.
        for binding in from_pretty.artifact.libraries.bindings.values() {
            assert!(binding.rust_runtime_module.is_none());
            assert!(binding.rust_runtime_methods.is_empty());
        }
        for item in from_pretty.artifact.libraries.items.values() {
            assert!(item.rust_runtime_type.is_none());
            assert!(!item.elide_rust_decl);
        }
        assert_eq!(
            from_pretty.artifact.libraries.reexports,
            artifact.libraries.reexports
        );

        let HirItemKind::Function(decoded_fn) = &from_pretty.artifact.hir.items[0].kind else {
            panic!("expected function");
        };
        assert_eq!(decoded_fn.is_arena, is_arena);
        let HirItemKind::Struct(decoded_struct) = &from_pretty.artifact.hir.items[1].kind else {
            panic!("expected struct");
        };
        assert_eq!(decoded_struct.methods[0].func.is_arena, is_arena);

        // Legacy schema-172 codec continues working unchanged on the same artifact.
        let legacy_text = encode_sexp(&artifact).expect("encode legacy 172");
        assert!(legacy_text.contains("artifact"));
        assert!(legacy_text.contains("(header 172"));
        let decoded_legacy = decode_sexp(&legacy_text).expect("decode legacy 172");
        assert_eq!(decoded_legacy.schema_version, 172);
    }
}

#[test]
fn canonical_requires_tracks_rational_in_root_and_provider() {
    let plain = sample_canonical_artifact(false, false, false);
    assert!(compute_required_features(&plain).is_empty());

    let root_rat = sample_canonical_artifact(false, true, false);
    let root_reqs = compute_required_features(&root_rat);
    assert_eq!(root_reqs.len(), 1);
    assert_eq!(root_reqs[0].tag, FEATURE_RATIONAL_V1);
    assert_eq!(root_reqs[0].span, Some(Span::new(10, 24)));
    assert_eq!(root_reqs[0].file.as_deref(), Some("src/sample.fab"));

    let text = encode_canonical_sexp(&root_rat).expect("encode root rational");
    assert!(text.contains("(requires (rational-v1))"));
    let bfab = encode_canonical_bfab(&root_rat).expect("encode root rational bfab");
    assert_eq!(
        decode_canonical_header_bfab(&bfab)
            .expect("bfab header")
            .requires,
        vec![FEATURE_RATIONAL_V1.to_owned()]
    );
    let decoded = decode_canonical_bfab(&bfab).expect("decode root rational bfab");
    assert_eq!(decoded.requires, vec![FEATURE_RATIONAL_V1.to_owned()]);

    // Rational inside a carried provider unit also surfaces in root `(requires (...))`.
    let prov_rat = sample_canonical_artifact(true, false, true);
    let prov_text = encode_canonical_sexp(&prov_rat).expect("encode provider rational");
    assert!(prov_text.contains("(requires (rational-v1))"));
    let prov_decoded = decode_canonical_sexp(&prov_text).expect("decode provider rational");
    assert_eq!(prov_decoded.requires, vec![FEATURE_RATIONAL_V1.to_owned()]);
}

#[test]
fn canonical_meta_skips_unknown_advisory_tags_and_rejects_duplicates_and_deep_nesting() {
    let artifact = sample_canonical_artifact(true, false, false);
    let pretty = encode_canonical_sexp(&artifact).expect("encode");
    let mut tree = parse_text(&pretty).expect("parse");

    // Add unknown advisory tags inside the first `(function ...)` `(meta ...)` node AND at root.
    let mut fns = Vec::new();
    find_nodes_mut(&mut tree, "function", &mut fns);
    assert!(!fns.is_empty());
    let Some(Sexp::List(fn_meta)) = fns[0].last_mut() else {
        panic!("expected trailing meta node on function");
    };
    fn_meta.insert(
        1,
        Sexp::List(vec![
            Sexp::Symbol("doc-hint".to_owned()),
            Sexp::Str("future helper".to_owned()),
        ]),
    );
    fn_meta.push(Sexp::List(vec![
        Sexp::Symbol("provenance-hint".to_owned()),
        Sexp::List(vec![Sexp::Uint(42), Sexp::Str("ok".to_owned())]),
    ]));
    if let Sexp::List(root_items) = &mut tree {
        root_items.push(Sexp::List(vec![
            Sexp::Symbol("meta".to_owned()),
            Sexp::List(vec![
                Sexp::Symbol("future-root-hint".to_owned()),
                Sexp::Bool(true),
            ]),
        ]));
    }

    let extended_text = tree.to_string_pretty();
    let decoded_text =
        decode_canonical_sexp(&extended_text).expect("unknown advisory tags must be skipped");
    let HirItemKind::Function(func) = &decoded_text.artifact.hir.items[0].kind else {
        panic!("expected function");
    };
    assert!(func.is_arena, "known is-arena tag must still be preserved");

    // Same unknown advisory tags inside BFAB v1 container also skip cleanly.
    let extended_bfab = encode_sexp_container(&[SexpSectionSpec {
        name: "hir",
        tier_schema_version: 1,
        include_item_index: true,
        root: &tree,
    }])
    .expect("encode extended bfab");
    let decoded_bfab = decode_canonical_bfab(&extended_bfab).expect("bfab skips unknown tags");
    assert_eq!(decoded_bfab, decoded_text);

    // Duplicate advisory tag in function `(meta ...)` MUST be rejected.
    let mut dup_tree = tree.clone();
    let mut dup_fns = Vec::new();
    find_nodes_mut(&mut dup_tree, "function", &mut dup_fns);
    if let Some(Sexp::List(fn_meta)) = dup_fns[0].last_mut() {
        fn_meta.push(Sexp::List(vec![
            Sexp::Symbol("doc-hint".to_owned()),
            Sexp::Str("duplicate".to_owned()),
        ]));
    }
    assert!(matches!(
        decode_canonical_sexp(&dup_tree.to_string_pretty()),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));

    // Deeply nested unknown advisory tag exceeding bounded depth limit MUST be rejected.
    let mut deep_tree = parse_text(&pretty).expect("parse");
    let mut payload = Sexp::Uint(1);
    for _ in 0..80 {
        payload = Sexp::List(vec![Sexp::Symbol("x".to_owned()), payload]);
    }
    if let Sexp::List(root_items) = &mut deep_tree {
        root_items.push(Sexp::List(vec![
            Sexp::Symbol("meta".to_owned()),
            Sexp::List(vec![Sexp::Symbol("deep-hint".to_owned()), payload]),
        ]));
    }
    assert!(matches!(
        decode_canonical_sexp(&deep_tree.to_string_pretty()),
        Err(HirArtifactError::MalformedSnapshot { kind: "sexp", .. })
    ));
}

#[test]
fn canonical_decoder_rejects_legacy_envelopes_wrong_format_and_bad_requires() {
    let artifact = sample_canonical_artifact(false, false, false);
    let legacy_text = encode_sexp(&artifact).expect("legacy");
    assert!(decode_canonical_sexp(&legacy_text).is_err());
    assert!(decode_canonical_header_sexp(&legacy_text).is_err());

    let canonical_text = encode_canonical_sexp(&artifact).expect("canonical");
    assert!(decode_sexp(&canonical_text).is_err());

    let bad_format = canonical_text.replacen("(format 1)", "(format 2)", 1);
    assert!(matches!(
        decode_canonical_sexp(&bad_format),
        Err(HirArtifactError::UnsupportedSchemaVersion {
            found: 2,
            expected: 1,
        })
    ));

    let zero_format = canonical_text.replacen("(format 1)", "(format 0)", 1);
    assert!(decode_canonical_sexp(&zero_format).is_err());

    let unsorted = canonical_text.replacen(
        "(requires ())",
        "(requires (targeted-break-v1 rational-v1))",
        1,
    );
    assert!(decode_canonical_sexp(&unsorted).is_err());

    let duplicate =
        canonical_text.replacen("(requires ())", "(requires (rational-v1 rational-v1))", 1);
    assert!(decode_canonical_sexp(&duplicate).is_err());

    let bad_tag = canonical_text.replacen("(requires ())", "(requires (Rational-v1))", 1);
    assert!(decode_canonical_sexp(&bad_tag).is_err());

    // Legacy `(reports ...)` node inside canonical HIR format 1 MUST be rejected.
    let mut tree = parse_text(&canonical_text).expect("parse");
    let mut kernels = Vec::new();
    find_nodes_mut(&mut tree, "kernel", &mut kernels);
    assert_eq!(kernels.len(), 1);
    kernels[0][3] = parse_text(
        "(reports (report mir-amd #false #false (callees) (widths) (extents) (traps) (failures)))",
    )
    .expect("parse legacy reports");
    assert!(decode_canonical_sexp(&tree.to_string_pretty()).is_err());

    // Unused expression helper check keeps test fixture realistic with HirExpression import.
    let _expr = HirExpression {
        id: HirId(99),
        kind: HirExpressionKind::Literal(HirLiteral::Bool(true)),
        ty: None,
        span: Span::default(),
    };
}

#[test]
fn canonical_requires_tracks_targeted_break_v1_only_for_targeted_jumps() {
    use radix_hir::{ControlTargetId, HirBlock, HirControlTarget, HirStatement, HirStatementKind};

    let mut plain = sample_canonical_artifact(false, false, false);
    plain.hir.entry = Some(HirBlock::simple(
        vec![
            HirStatement {
                id: HirId(10),
                kind: HirStatementKind::Break(None),
                span: Span::new(5, 10),
            },
            HirStatement {
                id: HirId(11),
                kind: HirStatementKind::Continue(None),
                span: Span::new(12, 20),
            },
        ],
        None,
        Span::new(0, 22),
    ));
    assert!(compute_required_feature_tags(&plain).is_empty());

    let targeted_stmt = HirStatement {
        id: HirId(12),
        kind: HirStatementKind::Break(Some(HirControlTarget {
            coordinates: vec![(DefId(USER_DEF_ID_BASE), Symbol(0))],
            target_id: Some(ControlTargetId::Sequential(HirId(0), 0)),
        })),
        span: Span::new(25, 39),
    };

    let mut targeted = sample_canonical_artifact(false, false, false);
    targeted.hir.entry = Some(HirBlock::simple(
        vec![targeted_stmt.clone()],
        None,
        Span::new(20, 40),
    ));
    let reqs = compute_required_features(&targeted);
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].tag, FEATURE_TARGETED_BREAK_V1);
    assert_eq!(reqs[0].span, Some(Span::new(25, 39)));
    let encoded = encode_canonical_sexp(&targeted).expect("encode targeted");
    assert!(
        encoded.contains("(requires (targeted-break-v1))"),
        "{encoded}"
    );
    let decoded = decode_canonical_sexp(&encoded).expect("decode targeted");
    assert_eq!(decoded.requires, vec![FEATURE_TARGETED_BREAK_V1.to_owned()]);

    let mut both = sample_canonical_artifact(false, true, false);
    both.hir.entry = Some(HirBlock::simple(
        vec![HirStatement {
            id: HirId(13),
            kind: HirStatementKind::Continue(Some(HirControlTarget {
                coordinates: vec![(DefId(USER_DEF_ID_BASE), Symbol(0))],
                target_id: Some(ControlTargetId::Lane(HirId(0))),
            })),
            span: Span::new(41, 60),
        }],
        None,
        Span::new(40, 62),
    ));
    assert_eq!(
        compute_required_feature_tags(&both),
        vec![
            FEATURE_RATIONAL_V1.to_owned(),
            FEATURE_TARGETED_BREAK_V1.to_owned(),
        ]
    );
    let both_encoded = encode_canonical_sexp(&both).expect("encode both");
    assert!(
        both_encoded.contains("(requires (rational-v1 targeted-break-v1))"),
        "{both_encoded}"
    );
}
