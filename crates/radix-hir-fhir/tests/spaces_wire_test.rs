//! Round-trip and fail-closed rejection tests for HIR space declarations,
//! space algebra expressions, point construction, and `Type::Space` /
//! `Type::Point` across all FHIR artifact paths (`#3030`).

use std::collections::BTreeMap;

use handroll::FxHashMap;
use radix_hir::{
    HirAnnotation, HirAnnotationField, HirAnnotationValue, HirBinOp, HirBlock, HirExpression,
    HirExpressionKind, HirFunction, HirId, HirItem, HirItemKind, HirLiteral, HirObjectField,
    HirObjectKey, HirParam, HirParamMode, HirPresentation, HirRangeKind, HirRangeStepFact,
    HirSpaceAxis, HirSpaceConstraint, HirSpaceDecl, HirSpaceExpr, HirSpaceExprKind, HirSpaceMethod,
    HirStatement, HirStatementKind, HirTypeParam, HirTypeParamConstraint, LibraryRegistry,
};
use radix_hir_fhir::{
    ContractRolesWire, DisplayTokensWire, EligibilityStatusWire, ExternalDefExpectation,
    ExternalDefKind, ExternalDefinitionMap, FunctionEligibilityWire, FunctionFactTableWire,
    FunctionProvenanceTableWire, HirArtifact, HirArtifactError, KernelEligibilityWire,
    KernelRequirementsWire, ResolverSnapshot, SCHEMA_VERSION, ShapeObligationTableWire,
    SourceIdentity, TensorEdgePolicyTableWire, decode_canonical_bfab_with_external_defs,
    decode_canonical_sexp_with_external_defs, decode_sexp, decode_sexp_with_external_defs,
    encode_canonical_bfab, encode_canonical_sexp, encode_format2_sexp, encode_sexp,
    sexp::parse_text, validate_hir_artifact, validate_hir_artifact_with_external_defs,
    wire_shape_hash,
};
use radix_lexer::{Span, Symbol};
use radix_sexp::sexp::Sexp;
use radix_syntax::{CallablePosture, GenericParamKind, SpaceBinOp, SpaceConstraintPolarity};
use radix_types::{
    AppliedArg, DefId, IndexExpr, Primitive, SpaceRef, Type, TypeTable, USER_DEF_ID_BASE,
};

fn build_interner() -> Vec<String> {
    [
        "Grid",     // 0
        "N",        // 1
        "row",      // 2
        "col",      // 3
        "area",     // 4
        "SubGrid",  // 5
        "provider", // 6
        "sample",   // 7
        "p",        // 8
        "axis_tag", // 9
        "bound",    // 10
        "pure",     // 11
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

fn sym(idx: u32) -> Symbol {
    Symbol(idx)
}

fn lit_int(id: u32, ty: radix_types::TypeId, value: u64, span: Span) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Literal(HirLiteral::Int(value)),
        ty: Some(ty),
        span,
    }
}

fn path_expr(id: u32, ty: radix_types::TypeId, def_id: DefId, span: Span) -> HirExpression {
    HirExpression {
        id: HirId(id),
        kind: HirExpressionKind::Path(def_id),
        ty: Some(ty),
        span,
    }
}

fn sample_space_fixture(
    provider_space_def: DefId,
) -> (HirArtifact, ExternalDefinitionMap, DefId, DefId, DefId) {
    let mut types = TypeTable::new();
    let int_ty = types.intern(Type::Primitive(Primitive::Int));
    let bool_ty = types.intern(Type::Primitive(Primitive::Bool));
    let size_idx = types.intern_index(IndexExpr::Literal(4));
    let provider_space_ty = types.intern(Type::Space(provider_space_def));
    let point_ty = types.intern(Type::Point(SpaceRef::Refine {
        base: Box::new(SpaceRef::Specialize {
            base: Box::new(SpaceRef::Binary {
                left: Box::new(SpaceRef::Named(provider_space_def)),
                op: SpaceBinOp::Intersection,
                right: Box::new(SpaceRef::Named(provider_space_def)),
            }),
            args: vec![AppliedArg::Size(size_idx)],
        }),
        span: (20, 40),
    }));

    let local_grid_def = DefId(USER_DEF_ID_BASE + 1);
    let n_param_def = DefId(USER_DEF_ID_BASE + 2);
    let row_axis_def = DefId(USER_DEF_ID_BASE + 3);
    let col_axis_def = DefId(USER_DEF_ID_BASE + 4);
    let area_method_def = DefId(USER_DEF_ID_BASE + 5);
    let subgrid_def = DefId(USER_DEF_ID_BASE + 6);
    let fn_def = DefId(USER_DEF_ID_BASE + 7);
    let param_def = DefId(USER_DEF_ID_BASE + 8);

    let mut axis_lookup = FxHashMap::default();
    axis_lookup.insert(sym(2), row_axis_def);
    axis_lookup.insert(sym(3), col_axis_def);

    let mut method_lookup = FxHashMap::default();
    method_lookup.insert(sym(4), area_method_def);

    let domain_row = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Range {
            start: Box::new(lit_int(2, int_ty, 0, Span::new(10, 11))),
            end: Box::new(lit_int(3, int_ty, 8, Span::new(13, 14))),
            step: None,
            implied_start: false,
            descending: false,
            kind: HirRangeKind::Exclusive,
            step_fact: HirRangeStepFact::Absent,
        },
        ty: Some(int_ty),
        span: Span::new(10, 14),
    };
    let domain_col = HirExpression {
        id: HirId(4),
        kind: HirExpressionKind::Range {
            start: Box::new(lit_int(5, int_ty, 0, Span::new(20, 21))),
            end: Box::new(lit_int(6, int_ty, 16, Span::new(23, 25))),
            step: None,
            implied_start: false,
            descending: false,
            kind: HirRangeKind::Inclusive,
            step_fact: HirRangeStepFact::Absent,
        },
        ty: Some(int_ty),
        span: Span::new(20, 25),
    };

    let constraint_with = HirSpaceConstraint {
        polarity: SpaceConstraintPolarity::With,
        annotations: vec![HirAnnotation::with_fields(
            sym(10),
            vec![HirAnnotationField {
                name: sym(10),
                value: HirAnnotationValue::Bool(true),
                span: Span::new(26, 32),
            }],
            Span::new(26, 32),
        )],
        predicate: HirExpression {
            id: HirId(7),
            kind: HirExpressionKind::Binary(
                HirBinOp::Lt,
                Box::new(path_expr(8, int_ty, row_axis_def, Span::new(33, 36))),
                Box::new(path_expr(9, int_ty, col_axis_def, Span::new(39, 42))),
            ),
            ty: Some(bool_ty),
            span: Span::new(33, 42),
        },
        span: Span::new(26, 42),
    };
    let constraint_without = HirSpaceConstraint {
        polarity: SpaceConstraintPolarity::Without,
        annotations: Vec::new(),
        predicate: HirExpression {
            id: HirId(10),
            kind: HirExpressionKind::Binary(
                HirBinOp::Eq,
                Box::new(path_expr(11, int_ty, row_axis_def, Span::new(45, 48))),
                Box::new(lit_int(12, int_ty, 0, Span::new(52, 53))),
            ),
            ty: Some(bool_ty),
            span: Span::new(45, 53),
        },
        span: Span::new(43, 53),
    };

    let area_body = HirExpression {
        id: HirId(13),
        kind: HirExpressionKind::Binary(
            HirBinOp::Mul,
            Box::new(path_expr(14, int_ty, row_axis_def, Span::new(60, 63))),
            Box::new(path_expr(15, int_ty, col_axis_def, Span::new(66, 69))),
        ),
        ty: Some(int_ty),
        span: Span::new(60, 69),
    };

    let grid_item = HirItem {
        id: HirId(16),
        def_id: local_grid_def,
        annotations: Vec::new(),
        kind: HirItemKind::Space(HirSpaceDecl {
            name: sym(0),
            type_params: vec![HirTypeParam {
                def_id: n_param_def,
                kind: GenericParamKind::Size,
                name: sym(1),
                span: Span::new(5, 6),
                constraint: HirTypeParamConstraint::Any,
                default: None,
                domain: None,
            }],
            witness_kinds: vec![None],
            value_params: Vec::new(),
            derived: None,
            axes: vec![
                HirSpaceAxis {
                    def_id: row_axis_def,
                    name: sym(2),
                    ty: int_ty,
                    domain: domain_row,
                    annotations: vec![HirAnnotation::with_fields(
                        sym(9),
                        Vec::new(),
                        Span::new(7, 10),
                    )],
                    order: 0,
                    span: Span::new(7, 14),
                },
                HirSpaceAxis {
                    def_id: col_axis_def,
                    name: sym(3),
                    ty: int_ty,
                    domain: domain_col,
                    annotations: Vec::new(),
                    order: 1,
                    span: Span::new(16, 25),
                },
            ],
            axis_lookup,
            constraints: vec![constraint_with.clone(), constraint_without],
            methods: vec![HirSpaceMethod {
                def_id: area_method_def,
                name: sym(4),
                ret_ty: int_ty,
                body: area_body,
                annotations: vec![HirAnnotation::with_fields(
                    sym(11),
                    Vec::new(),
                    Span::new(55, 59),
                )],
                span: Span::new(55, 69),
                axis_deps: vec![row_axis_def, col_axis_def],
            }],
            method_lookup,
        }),
        span: Span::new(0, 70),
    };

    // Derived space referencing imported provider space (`provider.Grid`) via Paren + Binary + Specialize + Refine.
    let derived_expr = HirSpaceExpr {
        id: HirId(20),
        kind: HirSpaceExprKind::Refine {
            base: Box::new(HirSpaceExpr {
                id: HirId(21),
                kind: HirSpaceExprKind::Specialize {
                    base: Box::new(HirSpaceExpr {
                        id: HirId(22),
                        kind: HirSpaceExprKind::Paren(Box::new(HirSpaceExpr {
                            id: HirId(23),
                            kind: HirSpaceExprKind::Binary {
                                left: Box::new(HirSpaceExpr {
                                    id: HirId(24),
                                    kind: HirSpaceExprKind::Named {
                                        def_id: Some(provider_space_def),
                                        path: vec![sym(6), sym(0)],
                                    },
                                    span: Span::new(80, 93),
                                }),
                                op: SpaceBinOp::Intersection,
                                right: Box::new(HirSpaceExpr {
                                    id: HirId(25),
                                    kind: HirSpaceExprKind::Named {
                                        def_id: Some(local_grid_def),
                                        path: vec![sym(0)],
                                    },
                                    span: Span::new(96, 100),
                                }),
                            },
                            span: Span::new(80, 100),
                        })),
                        span: Span::new(79, 101),
                    }),
                    args: vec![AppliedArg::Size(size_idx)],
                },
                span: Span::new(79, 104),
            }),
            constraints: vec![constraint_with],
        },
        span: Span::new(79, 120),
    };

    let subgrid_item = HirItem {
        id: HirId(26),
        def_id: subgrid_def,
        annotations: Vec::new(),
        kind: HirItemKind::Space(HirSpaceDecl {
            name: sym(5),
            type_params: Vec::new(),
            witness_kinds: Vec::new(),
            value_params: Vec::new(),
            derived: Some(derived_expr.clone()),
            axes: Vec::new(),
            axis_lookup: FxHashMap::default(),
            constraints: Vec::new(),
            methods: Vec::new(),
            method_lookup: FxHashMap::default(),
        }),
        span: Span::new(75, 120),
    };

    let point_construct = HirExpression {
        id: HirId(27),
        kind: HirExpressionKind::PointConstruct {
            space: derived_expr,
            target: point_ty,
            fields: vec![
                HirObjectField {
                    key: HirObjectKey::Ident(sym(2)),
                    value: Some(lit_int(28, int_ty, 1, Span::new(135, 136))),
                },
                HirObjectField {
                    key: HirObjectKey::Ident(sym(3)),
                    value: Some(lit_int(29, int_ty, 2, Span::new(142, 143))),
                },
            ],
        },
        ty: Some(point_ty),
        span: Span::new(125, 145),
    };

    let sample_fn = HirItem {
        id: HirId(30),
        def_id: fn_def,
        annotations: Vec::new(),
        kind: HirItemKind::Function(Box::new(HirFunction {
            name: sym(7),
            type_params: Vec::new(),
            params: vec![HirParam {
                def_id: param_def,
                name: sym(8),
                ty: provider_space_ty,
                mode: HirParamMode::Owned,
                optional: false,
                default: None,
                sponte: false,
                span: Span::new(122, 124),
            }],
            cli_args: None,
            ret_ty: Some(point_ty),
            err_ty: None,
            body: Some(HirBlock {
                statements: vec![HirStatement {
                    id: HirId(31),
                    kind: HirStatementKind::Return(Some(point_construct)),
                    span: Span::new(125, 146),
                }],
                expr: None,
                discipline: Default::default(),
                breakable: None,
                end: None,
                span: Span::new(121, 147),
            }),
            posture: CallablePosture::SyncFinite,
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
        span: Span::new(120, 148),
    };

    let artifact = HirArtifact {
        schema_version: SCHEMA_VERSION,
        portable_policy: String::new(),
        shape_hash: wire_shape_hash(),
        source_identity: SourceIdentity {
            content_hash: "space-fixture-hash".to_owned(),
            relative_path: "src/consumer.fab".to_owned(),
        },
        hir: radix_hir::HirModule {
            items: vec![grid_item, subgrid_item, sample_fn],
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
        interner: build_interner(),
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
        analysis_stamp: 0,
        gpu_builtins: Vec::new(),
        capability_provenance: FunctionProvenanceTableWire::default(),
        provider_units: BTreeMap::new(),
        local_constant_facts: Vec::new(),
        shape_obligations: ShapeObligationTableWire::default(),
        contract_roles: ContractRolesWire::default(),
        kernel_requirements: KernelRequirementsWire::default(),
        kernel_eligibility: KernelEligibilityWire {
            functions: vec![(
                fn_def,
                FunctionEligibilityWire {
                    status: EligibilityStatusWire::Proven,
                    reasons: Vec::new(),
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
        deprecations: Default::default(),
    };

    let mut ext = ExternalDefinitionMap::default();
    ext.insert(
        provider_space_def,
        ExternalDefExpectation {
            kind: ExternalDefKind::Space,
            provider: "pkg::provider".to_owned(),
            target: "space:Grid".to_owned(),
        },
    )
    .expect("insert external space def");
    (artifact, ext, local_grid_def, row_axis_def, area_method_def)
}

#[test]
fn mapping_space_roundtrips_wire_formats() {
    let provider = DefId(USER_DEF_ID_BASE + 900);
    let (mut artifact, ext, _, _, _) = sample_space_fixture(provider);
    let mut types = TypeTable::from_snapshot(artifact.types.clone()).expect("restore types");
    let mapping = SpaceRef::Mapping {
        domain: Box::new(SpaceRef::Named(provider)),
        codomain: Box::new(SpaceRef::Mapping {
            domain: Box::new(SpaceRef::Named(provider)),
            codomain: Box::new(SpaceRef::Named(provider)),
        }),
    };
    let mapping_ty = types.point(mapping.clone());
    artifact.types = types.snapshot();
    let HirItemKind::Space(sub) = &mut artifact.hir.items[1].kind else {
        panic!("space")
    };
    let derived = sub.derived.as_mut().unwrap();
    let HirSpaceExprKind::Refine { base, .. } = &mut derived.kind else {
        panic!("refine")
    };
    let HirSpaceExprKind::Specialize { base, .. } = &mut base.kind else {
        panic!("specialize")
    };
    let HirSpaceExprKind::Paren(inner) = &mut base.kind else {
        panic!("paren")
    };
    let HirSpaceExprKind::Binary { left, right, .. } = &inner.kind else {
        panic!("binary")
    };
    inner.kind = HirSpaceExprKind::Mapping {
        domain: left.clone(),
        codomain: right.clone(),
    };

    validate_hir_artifact_with_external_defs(&artifact, &ext).expect("mapping validates");
    let text = encode_sexp(&artifact).expect("encode");
    assert!(text.contains("mapping"));
    let decoded = decode_sexp_with_external_defs(&text, &ext).expect("decode");
    assert_eq!(decoded.hir, artifact.hir);
    let restored = TypeTable::from_snapshot(decoded.types.clone()).expect("restore decoded types");
    assert_eq!(restored.get(mapping_ty), &Type::Point(mapping));

    let canonical = encode_canonical_sexp(&artifact).expect("encode canonical");
    let decoded =
        decode_canonical_sexp_with_external_defs(&canonical, &ext).expect("decode canonical");
    assert_eq!(decoded.artifact.hir, artifact.hir);
    let canonical = encode_canonical_bfab(&artifact).expect("encode BFAB");
    let decoded = decode_canonical_bfab_with_external_defs(&canonical, &ext).expect("decode BFAB");
    assert_eq!(decoded.artifact.hir, artifact.hir);
    let bytes = postcard::to_allocvec(&artifact).expect("encode postcard");
    let decoded: HirArtifact = postcard::from_bytes(&bytes).expect("decode postcard");
    assert_eq!(decoded.hir, artifact.hir);

    if let HirItemKind::Space(grid) = &mut artifact.hir.items[0].kind {
        let int_ty = grid.axes[0].ty;
        grid.axes[0].domain = lit_int(1, int_ty, 8, Span::new(10, 14));
        grid.axes[1].domain = lit_int(4, int_ty, 16, Span::new(20, 25));
    }
    let text = encode_format2_sexp(&artifact).expect("format 2");
    assert!(text.contains("space-mapping"));
    parse_text(&text).expect("format 2 syntax");
}

#[test]
fn multi_module_space_roundtrips_all_formats_preserving_identities_and_order() {
    let provider_space_def = DefId(USER_DEF_ID_BASE + 900);
    let (artifact, ext, local_grid_def, row_axis_def, area_method_def) =
        sample_space_fixture(provider_space_def);

    validate_hir_artifact_with_external_defs(&artifact, &ext).expect("fresh fixture validates");

    // 1. Legacy schema-172 S-expression round-trip (package scoped).
    let sexp_text = encode_sexp(&artifact).expect("encode legacy sexp");
    let decoded_sexp =
        decode_sexp_with_external_defs(&sexp_text, &ext).expect("decode package sexp");
    assert_eq!(decoded_sexp.hir, artifact.hir);
    assert_eq!(decoded_sexp.types, artifact.types);

    // 2. Canonical format 1 text & BFAB v1 round-trip (package scoped).
    let canon_text = encode_canonical_sexp(&artifact).expect("encode canonical sexp");
    let canon_doc =
        decode_canonical_sexp_with_external_defs(&canon_text, &ext).expect("decode canonical sexp");
    assert_eq!(canon_doc.artifact.hir, artifact.hir);
    assert_eq!(canon_doc.artifact.types, artifact.types);

    let canon_bfab = encode_canonical_bfab(&artifact).expect("encode canonical bfab");
    let bfab_doc =
        decode_canonical_bfab_with_external_defs(&canon_bfab, &ext).expect("decode canonical bfab");
    assert_eq!(bfab_doc.artifact.hir, artifact.hir);
    assert_eq!(bfab_doc.artifact.types, artifact.types);

    // 3. Format 2 keyed pretty-text encoder validates all new records (using binary/literal
    //    domain expressions supported by the Format 2 expression spike).
    let mut fmt2_artifact = artifact.clone();
    if let HirItemKind::Space(grid) = &mut fmt2_artifact.hir.items[0].kind {
        let int_ty = grid.axes[0].ty;
        grid.axes[0].domain = lit_int(1, int_ty, 8, Span::new(10, 14));
        grid.axes[1].domain = lit_int(4, int_ty, 16, Span::new(20, 25));
    }
    let fmt2 = encode_format2_sexp(&fmt2_artifact).expect("encode format2");
    parse_text(&fmt2).expect("parse format2 sexp");
    assert!(
        fmt2.contains("space-decl"),
        "format2 must encode space item"
    );
    assert!(
        fmt2.contains("point-construct"),
        "format2 must encode point-construct"
    );
    assert!(
        fmt2.contains("axis-deps"),
        "format2 must encode space method axis-deps"
    );

    // Verify preserved DefIds, axis order, polarity, method bodies, and point<S> types.
    let HirItemKind::Space(restored_grid) = &decoded_sexp.hir.items[0].kind else {
        panic!("expected restored Grid space");
    };
    assert_eq!(decoded_sexp.hir.items[0].def_id, local_grid_def);
    assert_eq!(restored_grid.axes.len(), 2);
    assert_eq!(restored_grid.axes[0].def_id, row_axis_def);
    assert_eq!(restored_grid.axes[0].order, 0);
    assert_eq!(restored_grid.axes[1].order, 1);
    assert_eq!(
        restored_grid.constraints[0].polarity,
        SpaceConstraintPolarity::With
    );
    assert_eq!(
        restored_grid.constraints[1].polarity,
        SpaceConstraintPolarity::Without
    );
    assert_eq!(restored_grid.methods[0].def_id, area_method_def);
    assert_eq!(
        restored_grid.methods[0].axis_deps,
        vec![restored_grid.axes[0].def_id, restored_grid.axes[1].def_id]
    );
    assert!(matches!(
        restored_grid.methods[0].body.kind,
        HirExpressionKind::Binary(HirBinOp::Mul, _, _)
    ));
}

#[test]
fn family_parameters_and_witness_arguments_roundtrip_and_validate() {
    let provider = DefId(USER_DEF_ID_BASE + 900);
    let (mut artifact, ext, _, _, _) = sample_space_fixture(provider);
    let mut types = TypeTable::from_snapshot(artifact.types.clone()).expect("restore types");
    types.intern(Type::Point(SpaceRef::Apply {
        base: Box::new(SpaceRef::Named(provider)),
        span: (20, 40),
    }));
    artifact.types = types.snapshot();
    let HirItemKind::Space(grid) = &mut artifact.hir.items[0].kind else {
        panic!("space")
    };
    let int_ty = grid.axes[0].ty;
    grid.type_params[0].kind = GenericParamKind::Type;
    let mut second_type_param = grid.type_params[0].clone();
    second_type_param.def_id = DefId(USER_DEF_ID_BASE + 950);
    second_type_param.name = sym(8);
    grid.type_params.push(second_type_param);
    grid.witness_kinds = vec![
        Some(radix_syntax::SpaceParamKind::Space),
        Some(radix_syntax::SpaceParamKind::Point),
    ];
    grid.value_params = vec![
        HirParam {
            def_id: DefId(USER_DEF_ID_BASE + 951),
            name: sym(2),
            ty: int_ty,
            mode: HirParamMode::Owned,
            optional: false,
            default: None,
            sponte: false,
            span: Span::new(1, 2),
        },
        HirParam {
            def_id: DefId(USER_DEF_ID_BASE + 952),
            name: sym(3),
            ty: int_ty,
            mode: HirParamMode::Owned,
            optional: false,
            default: None,
            sponte: false,
            span: Span::new(3, 4),
        },
    ];
    let HirItemKind::Space(derived) = &mut artifact.hir.items[1].kind else {
        panic!("derived space")
    };
    let base = derived.derived.take().expect("derived expression");
    derived.derived = Some(HirSpaceExpr {
        id: HirId(200),
        span: Span::new(20, 40),
        kind: HirSpaceExprKind::Apply {
            base: Box::new(base),
            args: vec![
                lit_int(201, int_ty, 7, Span::new(21, 22)),
                lit_int(202, int_ty, 9, Span::new(23, 24)),
            ],
        },
    });
    validate_hir_artifact_with_external_defs(&artifact, &ext).expect("family validates");
    let postcard = postcard::to_allocvec(&artifact).expect("encode postcard family");
    let decoded: HirArtifact = postcard::from_bytes(&postcard).expect("decode postcard family");
    assert_eq!(decoded.hir, artifact.hir);
    assert_eq!(decoded.types, artifact.types);
    let text = encode_sexp(&artifact).expect("encode family");
    assert_eq!(
        decode_sexp_with_external_defs(&text, &ext)
            .expect("decode family")
            .hir,
        artifact.hir
    );
    assert_eq!(
        decode_sexp_with_external_defs(&text, &ext)
            .expect("decode family types")
            .types,
        artifact.types
    );
    let text = encode_canonical_sexp(&artifact).expect("canonical family");
    assert_eq!(
        decode_canonical_sexp_with_external_defs(&text, &ext)
            .expect("decode canonical family")
            .artifact
            .hir,
        artifact.hir
    );
    let bytes = encode_canonical_bfab(&artifact).expect("bfab family");
    assert_eq!(
        decode_canonical_bfab_with_external_defs(&bytes, &ext)
            .expect("decode bfab family")
            .artifact
            .hir,
        artifact.hir
    );
    let mut fmt2_artifact = artifact.clone();
    let HirItemKind::Space(grid) = &mut fmt2_artifact.hir.items[0].kind else {
        panic!("space")
    };
    grid.axes[0].domain = lit_int(1, int_ty, 8, Span::new(10, 14));
    grid.axes[1].domain = lit_int(4, int_ty, 16, Span::new(20, 25));
    let format2 = encode_format2_sexp(&fmt2_artifact).expect("format 2 family");
    assert!(format2.contains("space-apply"));
    assert!(format2.contains("witness-kinds"));
    assert!(format2.contains("value-params"));
    let mut malformed = artifact.clone();
    let HirItemKind::Space(grid) = &mut malformed.hir.items[0].kind else {
        panic!("space")
    };
    grid.witness_kinds.pop();
    assert!(validate_hir_artifact_with_external_defs(&malformed, &ext).is_err());
    let HirItemKind::Space(grid) = &mut malformed.hir.items[0].kind else {
        panic!("space")
    };
    grid.witness_kinds
        .push(Some(radix_syntax::SpaceParamKind::Point));
    let HirItemKind::Space(derived) = &mut malformed.hir.items[1].kind else {
        panic!("space")
    };
    let HirSpaceExprKind::Apply { args, .. } = &mut derived.derived.as_mut().expect("derived").kind
    else {
        panic!("apply")
    };
    args[1].ty = Some(radix_types::TypeId(u32::MAX));
    assert!(validate_hir_artifact_with_external_defs(&malformed, &ext).is_err());
}

#[test]
fn dependent_space_binder_roundtrips_all_fhir_codecs() {
    let provider = DefId(USER_DEF_ID_BASE + 901);
    let (mut artifact, ext, _, _, _) = sample_space_fixture(provider);
    let mut types = TypeTable::from_snapshot(artifact.types.clone()).expect("restore types");
    types.intern(Type::Point(SpaceRef::Binder {
        op: radix_syntax::SpaceBinderOp::Sum,
        domain: Box::new(SpaceRef::Named(provider)),
        body: Box::new(SpaceRef::Named(provider)),
        span: (0, 30),
    }));
    artifact.types = types.snapshot();
    let binder_def = DefId(USER_DEF_ID_BASE + 99);
    let binder_sym = sym(2);
    let grid_sym = sym(1);
    let body_domain = HirSpaceExpr {
        id: HirId(301),
        span: Span::new(10, 14),
        kind: HirSpaceExprKind::Named {
            def_id: Some(provider),
            path: vec![grid_sym],
        },
    };
    let body_fiber = body_domain.clone();
    let int_ty = {
        let HirItemKind::Space(grid) = &artifact.hir.items[0].kind else {
            panic!("space")
        };
        grid.axes[0].ty
    };
    let HirItemKind::Space(derived) = &mut artifact.hir.items[1].kind else {
        panic!("space")
    };
    derived.derived = Some(HirSpaceExpr {
        id: HirId(300),
        span: Span::new(0, 30),
        kind: HirSpaceExprKind::Binder {
            op: radix_syntax::SpaceBinderOp::Sum,
            binder_def_id: binder_def,
            binder: binder_sym,
            binder_span: Span::new(4, 5),
            domain: Box::new(body_domain),
            body: Box::new(body_fiber),
        },
    });
    validate_hir_artifact_with_external_defs(&artifact, &ext).expect("binder validates");
    let text = encode_sexp(&artifact).expect("encode binder");
    assert_eq!(
        decode_sexp_with_external_defs(&text, &ext)
            .expect("decode binder")
            .hir,
        artifact.hir
    );
    assert_eq!(
        decode_sexp_with_external_defs(&text, &ext)
            .expect("decode binder types")
            .types,
        artifact.types
    );
    let canonical = encode_canonical_sexp(&artifact).expect("canonical binder");
    assert_eq!(
        decode_canonical_sexp_with_external_defs(&canonical, &ext)
            .expect("decode canonical binder")
            .artifact
            .hir,
        artifact.hir
    );
    let bytes = encode_canonical_bfab(&artifact).expect("bfab binder");
    assert_eq!(
        decode_canonical_bfab_with_external_defs(&bytes, &ext)
            .expect("decode bfab binder")
            .artifact
            .hir,
        artifact.hir
    );
    let mut fmt2_artifact = artifact.clone();
    let HirItemKind::Space(grid) = &mut fmt2_artifact.hir.items[0].kind else {
        panic!("space")
    };
    grid.axes[0].domain = lit_int(1, int_ty, 8, Span::new(10, 14));
    grid.axes[1].domain = lit_int(4, int_ty, 16, Span::new(20, 25));
    let format2 = encode_format2_sexp(&fmt2_artifact).expect("format 2 binder");
    assert!(format2.contains("space-binder"), "{format2}");
}

#[test]
fn self_contained_space_rejects_old_corrupt_and_incomplete_records() {
    let self_def = DefId(USER_DEF_ID_BASE + 1);
    let (mut artifact, _, _, _, _) = sample_space_fixture(self_def);
    // Point imported reference at our own local Grid so validate_hir_artifact succeeds standalone.
    if let HirItemKind::Space(sub) = &mut artifact.hir.items[1].kind
        && let Some(HirSpaceExpr {
            kind: HirSpaceExprKind::Refine { base, .. },
            ..
        }) = &mut sub.derived
        && let HirSpaceExprKind::Specialize { base: paren, .. } = &mut base.kind
        && let HirSpaceExprKind::Paren(bin) = &mut paren.kind
        && let HirSpaceExprKind::Binary { left, .. } = &mut bin.kind
        && let HirSpaceExprKind::Named { def_id, .. } = &mut left.kind
    {
        *def_id = Some(self_def);
    }
    let mut types = TypeTable::new();
    let int_ty = types.intern(Type::Primitive(Primitive::Int));
    let bool_ty = types.intern(Type::Primitive(Primitive::Bool));
    let size_idx = types.intern_index(IndexExpr::Literal(4));
    let space_ty = types.intern(Type::Space(self_def));
    let point_ty = types.intern(Type::Point(SpaceRef::Refine {
        base: Box::new(SpaceRef::Specialize {
            base: Box::new(SpaceRef::Binary {
                left: Box::new(SpaceRef::Named(self_def)),
                op: SpaceBinOp::Intersection,
                right: Box::new(SpaceRef::Named(self_def)),
            }),
            args: vec![AppliedArg::Size(size_idx)],
        }),
        span: (20, 40),
    }));
    let _ = (int_ty, bool_ty, space_ty, point_ty);
    artifact.types = types.snapshot();
    validate_hir_artifact(&artifact).expect("standalone space fixture validates");

    // Postcard binary round-trip.
    let bin = postcard::to_allocvec(&artifact).expect("encode postcard");
    let decoded_bin: HirArtifact = postcard::from_bytes(&bin).expect("decode postcard");
    validate_hir_artifact(&decoded_bin).expect("validate postcard");
    assert_eq!(decoded_bin.hir, artifact.hir);
    assert_eq!(decoded_bin.types, artifact.types);

    // 1. Old schema version rejected cleanly.
    let mut old = artifact.clone();
    old.schema_version = SCHEMA_VERSION - 1;
    let old_text = encode_sexp(&old).expect("encode old schema");
    assert!(matches!(
        decode_sexp(&old_text),
        Err(HirArtifactError::UnsupportedSchemaVersion { found, expected })
            if found == SCHEMA_VERSION - 1 && expected == SCHEMA_VERSION
    ));

    // 2. Corrupt axis order silently altering domain order is rejected cleanly.
    let text = encode_sexp(&artifact).expect("encode sexp");
    let mut order_root = parse_text(&text).expect("parse sexp");
    fn corrupt_axis_order(sexp: &mut Sexp) -> bool {
        if let Sexp::List(items) = sexp {
            if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "axis")
                && items.len() == 8
                && matches!(items.get(6), Some(Sexp::Uint(0)))
            {
                items[6] = Sexp::Uint(1);
                return true;
            }
            for child in items {
                if corrupt_axis_order(child) {
                    return true;
                }
            }
        }
        false
    }
    assert!(corrupt_axis_order(&mut order_root));
    assert!(matches!(
        decode_sexp(&order_root.to_string_pretty()),
        Err(HirArtifactError::MalformedSnapshot { .. })
    ));

    // 3. Unknown constraint polarity is rejected cleanly.
    let mut polarity_root = parse_text(&text).expect("parse sexp");
    fn corrupt_polarity(sexp: &mut Sexp) -> bool {
        if let Sexp::List(items) = sexp {
            if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "constraint")
                && matches!(items.get(1), Some(Sexp::Symbol(p)) if p == "with")
            {
                items[1] = Sexp::Symbol("must".to_owned());
                return true;
            }
            for child in items {
                if corrupt_polarity(child) {
                    return true;
                }
            }
        }
        false
    }
    assert!(corrupt_polarity(&mut polarity_root));
    assert!(matches!(
        decode_sexp(&polarity_root.to_string_pretty()),
        Err(HirArtifactError::MalformedSnapshot { .. })
    ));

    // 4. Incomplete/empty Named space path is rejected cleanly.
    let mut bad_path = artifact.clone();
    if let HirItemKind::Space(sub) = &mut bad_path.hir.items[1].kind
        && let Some(HirSpaceExpr {
            kind: HirSpaceExprKind::Refine { base, .. },
            ..
        }) = &mut sub.derived
        && let HirSpaceExprKind::Specialize { base: paren, .. } = &mut base.kind
        && let HirSpaceExprKind::Paren(bin) = &mut paren.kind
        && let HirSpaceExprKind::Binary { left, .. } = &mut bin.kind
        && let HirSpaceExprKind::Named { path, .. } = &mut left.kind
    {
        path.clear();
    }
    let bad_path_text = encode_sexp(&bad_path).expect("encode bad path");
    assert!(matches!(
        decode_sexp(&bad_path_text),
        Err(HirArtifactError::MalformedSnapshot { .. })
    ));

    // 5. Missing axis_lookup entry is rejected cleanly.
    let mut bad_lookup = artifact.clone();
    if let HirItemKind::Space(grid) = &mut bad_lookup.hir.items[0].kind {
        grid.axis_lookup.clear();
    }
    let bad_lookup_text = encode_sexp(&bad_lookup).expect("encode bad lookup");
    assert!(matches!(
        decode_sexp(&bad_lookup_text),
        Err(HirArtifactError::MalformedSnapshot { .. })
    ));

    // 6. Truncated (space ...) sexp record fails cleanly.
    let mut root = parse_text(&text).expect("parse sexp");
    fn truncate_space_node(sexp: &mut Sexp) -> bool {
        if let Sexp::List(items) = sexp {
            if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "space")
                && items.len() == 11
            {
                items.pop();
                return true;
            }
            for child in items {
                if truncate_space_node(child) {
                    return true;
                }
            }
        }
        false
    }
    assert!(truncate_space_node(&mut root));
    let truncated_text = root.to_string_pretty();
    assert!(matches!(
        decode_sexp(&truncated_text),
        Err(HirArtifactError::MalformedSnapshot { .. })
    ));

    // 7. Wrong external def kind for an imported space is rejected cleanly.
    let ext_def = DefId(USER_DEF_ID_BASE + 900);
    let (pkg_artifact, _, _, _, _) = sample_space_fixture(ext_def);
    let mut wrong_ext = ExternalDefinitionMap::default();
    wrong_ext
        .insert(
            ext_def,
            ExternalDefExpectation {
                kind: ExternalDefKind::Struct,
                provider: "pkg::provider".to_owned(),
                target: "struct:Grid".to_owned(),
            },
        )
        .expect("insert wrong external def");
    assert!(matches!(
        validate_hir_artifact_with_external_defs(&pkg_artifact, &wrong_ext),
        Err(HirArtifactError::MalformedSnapshot { .. })
    ));
}

#[test]
fn authored_point_type_space_arg_roundtrips_and_rejects_mismatches() {
    let provider_space_def = DefId(USER_DEF_ID_BASE + 900);
    let (mut artifact, ext, _, _, _) = sample_space_fixture(provider_space_def);
    let fn_def = artifact.hir.items[2].def_id;
    let HirItemKind::Space(subgrid) = &artifact.hir.items[1].kind else {
        panic!("expected subgrid space");
    };
    let mut derived = subgrid.derived.clone().expect("subgrid derived space expr");
    // In `sample_space_fixture`, `point_ty` uses `provider_space_def` on both sides
    // of the intersection while `subgrid.derived` mixes `provider_space_def` and `local_grid_def`.
    if let HirSpaceExprKind::Refine { base, .. } = &mut derived.kind
        && let HirSpaceExprKind::Specialize { base: paren, .. } = &mut base.kind
        && let HirSpaceExprKind::Paren(bin) = &mut paren.kind
        && let HirSpaceExprKind::Binary { right, .. } = &mut bin.kind
        && let HirSpaceExprKind::Named { def_id, .. } = &mut right.kind
    {
        *def_id = Some(provider_space_def);
    }
    let HirItemKind::Function(sample_fn) = &artifact.hir.items[2].kind else {
        panic!("expected sample fn");
    };
    let point_ty = sample_fn.ret_ty.expect("point return type");
    let space_param_ty = sample_fn.params[0].ty;
    let space_param_def = sample_fn.params[0].def_id;

    let point_site = radix_hir::HirTypeSite {
        owner: radix_hir::HirOwnerRef::Def(fn_def),
        slot: radix_hir::HirTypeSlot::Return,
    };
    artifact.presentation.authored_types = vec![radix_hir::HirAuthoredTypeUse {
        site: point_site.clone(),
        form: radix_hir::HirTypeForm {
            ty: point_ty,
            head: radix_hir::HirTypeFormHead::Semantic(radix_syntax::TypeFormLevel::LONG),
            args: vec![radix_hir::HirTypeFormArg::Space(Box::new(derived.clone()))],
            label: None,
        },
    }];

    // Valid authored point form validates and round-trips through sexp and format2.
    validate_hir_artifact_with_external_defs(&artifact, &ext)
        .expect("valid authored point form must pass");
    let encoded = encode_sexp(&artifact).expect("encode sexp with space form arg");
    let decoded =
        decode_sexp_with_external_defs(&encoded, &ext).expect("decode sexp with space form arg");
    assert_eq!(
        decoded.presentation.authored_types,
        artifact.presentation.authored_types
    );
    validate_hir_artifact_with_external_defs(&decoded, &ext)
        .expect("decoded authored point form must pass");
    let format2 = encode_format2_sexp(&artifact).expect("encode format2 with space form arg");
    assert!(format2.contains("space"), "format2:\n{format2}");

    // 1. Misplaced Space arg on a non-point type (Type::Space) fails closed.
    let mut misplaced = artifact.clone();
    misplaced.presentation.authored_types[0] = radix_hir::HirAuthoredTypeUse {
        site: radix_hir::HirTypeSite {
            owner: radix_hir::HirOwnerRef::Def(space_param_def),
            slot: radix_hir::HirTypeSlot::Parameter(0),
        },
        form: radix_hir::HirTypeForm {
            ty: space_param_ty,
            head: radix_hir::HirTypeFormHead::Semantic(radix_syntax::TypeFormLevel::LONG),
            args: vec![radix_hir::HirTypeFormArg::Space(Box::new(derived.clone()))],
            label: None,
        },
    };
    assert!(matches!(
        validate_hir_artifact_with_external_defs(&misplaced, &ext),
        Err(HirArtifactError::InvalidPresentation { .. })
    ));

    // 2. Missing Space arg on Type::Point fails closed.
    let mut empty_args = artifact.clone();
    empty_args.presentation.authored_types[0].form.args.clear();
    assert!(matches!(
        validate_hir_artifact_with_external_defs(&empty_args, &ext),
        Err(HirArtifactError::InvalidPresentation {
            issue: "point_argument_kind",
            ..
        })
    ));

    // 3. Space arg with wrong op mismatching SpaceRef fails closed.
    let mut wrong_op = artifact.clone();
    let radix_hir::HirTypeFormArg::Space(space_expr) =
        &mut wrong_op.presentation.authored_types[0].form.args[0]
    else {
        panic!("expected space arg");
    };
    if let HirSpaceExprKind::Refine { base, .. } = &mut space_expr.kind
        && let HirSpaceExprKind::Specialize { base: paren, .. } = &mut base.kind
        && let HirSpaceExprKind::Paren(bin) = &mut paren.kind
        && let HirSpaceExprKind::Binary { op, .. } = &mut bin.kind
    {
        *op = SpaceBinOp::Union;
    } else {
        panic!("unexpected derived space shape");
    }
    assert!(matches!(
        validate_hir_artifact_with_external_defs(&wrong_op, &ext),
        Err(HirArtifactError::InvalidPresentation {
            issue: "space_witness_mismatch",
            ..
        })
    ));

    // 4. Space arg with Refine stripped when witness is Refine fails closed.
    let mut missing_refine = artifact.clone();
    let radix_hir::HirTypeFormArg::Space(space_expr) =
        &mut missing_refine.presentation.authored_types[0].form.args[0]
    else {
        panic!("expected space arg");
    };
    if let HirSpaceExprKind::Refine { base, .. } = space_expr.kind.clone() {
        **space_expr = *base;
    }
    assert!(matches!(
        validate_hir_artifact_with_external_defs(&missing_refine, &ext),
        Err(HirArtifactError::InvalidPresentation {
            issue: "space_witness_mismatch",
            ..
        })
    ));

    // 5. Space arg containing a non-matching Named def_id fails closed.
    let mut wrong_def = artifact.clone();
    let radix_hir::HirTypeFormArg::Space(space_expr) =
        &mut wrong_def.presentation.authored_types[0].form.args[0]
    else {
        panic!("expected space arg");
    };
    if let HirSpaceExprKind::Refine { base, .. } = &mut space_expr.kind
        && let HirSpaceExprKind::Specialize { base: paren, .. } = &mut base.kind
        && let HirSpaceExprKind::Paren(bin) = &mut paren.kind
        && let HirSpaceExprKind::Binary { left, .. } = &mut bin.kind
        && let HirSpaceExprKind::Named { def_id, .. } = &mut left.kind
    {
        *def_id = Some(DefId(USER_DEF_ID_BASE + 999));
    }
    assert!(matches!(
        validate_hir_artifact_with_external_defs(&wrong_def, &ext),
        Err(HirArtifactError::InvalidPresentation {
            issue: "space_witness_mismatch",
            ..
        })
    ));

    // 6. Duplicate Space args on Type::Point fail closed.
    let mut dup_args = artifact.clone();
    dup_args.presentation.authored_types[0]
        .form
        .args
        .push(radix_hir::HirTypeFormArg::Space(Box::new(derived)));
    assert!(matches!(
        validate_hir_artifact_with_external_defs(&dup_args, &ext),
        Err(HirArtifactError::InvalidPresentation {
            issue: "point_argument_kind",
            ..
        })
    ));
}

#[test]
fn field_specialized_domain_wire_roundtrip_and_validation() {
    let provider = DefId(USER_DEF_ID_BASE + 900);
    let (mut artifact, external, _, _, _) = sample_space_fixture(provider);
    let mut types = TypeTable::from_snapshot(artifact.types.clone()).expect("restore types");
    let element = types.intern(Type::Primitive(Primitive::Int));
    let size = types.intern_index(IndexExpr::Literal(4));
    let domain = SpaceRef::Specialize {
        base: Box::new(SpaceRef::Named(provider)),
        args: vec![AppliedArg::Size(size), AppliedArg::Type(element)],
    };
    let field = types.intern(Type::Field {
        domain: domain.clone(),
        element,
        layout: radix_syntax::FieldLayout::Masked,
    });
    artifact.types = types.snapshot();
    validate_hir_artifact_with_external_defs(&artifact, &external).expect("valid field");
    let encoded = encode_sexp(&artifact).expect("encode field");
    let decoded = decode_sexp_with_external_defs(&encoded, &external).expect("decode field");
    let restored = TypeTable::from_snapshot(decoded.types).expect("restore decoded types");
    assert_eq!(
        restored.get(field),
        &Type::Field {
            domain,
            element,
            layout: radix_syntax::FieldLayout::Masked,
        }
    );
    let mut invalid = TypeTable::from_snapshot(artifact.types.clone()).expect("restore types");
    invalid.intern(Type::Field {
        domain: SpaceRef::Named(provider),
        element: radix_types::TypeId(u32::MAX),
        layout: radix_syntax::FieldLayout::Compact,
    });
    artifact.types = invalid.snapshot();
    assert!(validate_hir_artifact_with_external_defs(&artifact, &external).is_err());
}

#[test]
fn authored_field_layout_roundtrips_and_rejects_mismatch() {
    let provider = DefId(USER_DEF_ID_BASE + 900);
    let (mut artifact, external, _, _, _) = sample_space_fixture(provider);
    let HirItemKind::Space(subgrid) = &artifact.hir.items[1].kind else {
        panic!("expected space")
    };
    let mut domain_expr = subgrid.derived.clone().expect("derived domain");
    if let HirSpaceExprKind::Refine { base, .. } = &mut domain_expr.kind
        && let HirSpaceExprKind::Specialize { base: paren, .. } = &mut base.kind
        && let HirSpaceExprKind::Paren(bin) = &mut paren.kind
        && let HirSpaceExprKind::Binary { right, .. } = &mut bin.kind
        && let HirSpaceExprKind::Named { def_id, .. } = &mut right.kind
    {
        *def_id = Some(provider);
    }
    let mut types = TypeTable::from_snapshot(artifact.types.clone()).expect("restore types");
    let HirItemKind::Function(function) = &artifact.hir.items[2].kind else {
        panic!("expected function")
    };
    let Type::Point(domain) = types.get(function.ret_ty.expect("return")) else {
        panic!("expected point")
    };
    let domain = domain.clone();
    let element = types.intern(Type::Primitive(Primitive::Int));
    let field = types.intern(Type::Field {
        domain,
        element,
        layout: radix_syntax::FieldLayout::Masked,
    });
    artifact.types = types.snapshot();
    let owner = artifact.hir.items[2].def_id;
    let HirItemKind::Function(function) = &mut artifact.hir.items[2].kind else {
        unreachable!()
    };
    function.ret_ty = Some(field);
    let masked = Symbol(artifact.interner.len() as u32);
    artifact.interner.push("masked".to_owned());
    artifact.presentation.authored_types = vec![radix_hir::HirAuthoredTypeUse {
        site: radix_hir::HirTypeSite {
            owner: radix_hir::HirOwnerRef::Def(owner),
            slot: radix_hir::HirTypeSlot::Return,
        },
        form: radix_hir::HirTypeForm {
            ty: field,
            head: radix_hir::HirTypeFormHead::Semantic(radix_syntax::TypeFormLevel::LONG),
            args: vec![
                radix_hir::HirTypeFormArg::Space(Box::new(domain_expr)),
                radix_hir::HirTypeFormArg::Type(Box::new(radix_hir::HirTypeForm {
                    ty: element,
                    head: radix_hir::HirTypeFormHead::Semantic(radix_syntax::TypeFormLevel::LONG),
                    args: vec![],
                    label: None,
                })),
                radix_hir::HirTypeFormArg::Policy(radix_types::GenericPolicyArg::Policy(masked)),
            ],
            label: None,
        },
    }];
    validate_hir_artifact_with_external_defs(&artifact, &external).expect("valid authored field");
    let encoded = encode_sexp(&artifact).expect("encode");
    let decoded = decode_sexp_with_external_defs(&encoded, &external).expect("decode");
    assert_eq!(
        decoded.presentation.authored_types,
        artifact.presentation.authored_types
    );
    artifact.interner[masked.0 as usize] = "compact".to_owned();
    assert!(validate_hir_artifact_with_external_defs(&artifact, &external).is_err());
}
#[test]
fn relation_space_roundtrips_order_and_validates_point_forms() {
    let provider = DefId(USER_DEF_ID_BASE + 900);
    let (mut artifact, ext, local, _, _) = sample_space_fixture(provider);
    let mut types = TypeTable::from_snapshot(artifact.types.clone()).unwrap();
    let relation = SpaceRef::Relation {
        left: Box::new(SpaceRef::Named(provider)),
        right: Box::new(SpaceRef::Named(local)),
    };
    let relation_ty = types.point(relation.clone());
    artifact.types = types.snapshot();
    let HirItemKind::Space(sub) = &mut artifact.hir.items[1].kind else {
        panic!("space")
    };
    let HirSpaceExprKind::Refine { base, .. } = &mut sub.derived.as_mut().unwrap().kind else {
        panic!("refine")
    };
    let HirSpaceExprKind::Specialize { base, .. } = &mut base.kind else {
        panic!("specialize")
    };
    let HirSpaceExprKind::Paren(inner) = &mut base.kind else {
        panic!("paren")
    };
    let HirSpaceExprKind::Binary { left, right, .. } = &inner.kind else {
        panic!("binary")
    };
    inner.kind = HirSpaceExprKind::Relation {
        left: left.clone(),
        right: right.clone(),
    };
    let authored = (**inner).clone();
    let fn_def = artifact.hir.items[2].def_id;
    let HirItemKind::Function(function) = &mut artifact.hir.items[2].kind else {
        panic!("function")
    };
    function.ret_ty = Some(relation_ty);
    artifact.presentation.authored_types = vec![radix_hir::HirAuthoredTypeUse {
        site: radix_hir::HirTypeSite {
            owner: radix_hir::HirOwnerRef::Def(fn_def),
            slot: radix_hir::HirTypeSlot::Return,
        },
        form: radix_hir::HirTypeForm {
            ty: relation_ty,
            head: radix_hir::HirTypeFormHead::Semantic(radix_syntax::TypeFormLevel::LONG),
            args: vec![radix_hir::HirTypeFormArg::Space(Box::new(authored))],
            label: None,
        },
    }];
    validate_hir_artifact_with_external_defs(&artifact, &ext).expect("relation validates");
    let text = encode_sexp(&artifact).unwrap();
    assert!(text.contains("relation"));
    let decoded = decode_sexp_with_external_defs(&text, &ext).unwrap();
    assert_eq!(decoded.hir, artifact.hir);
    assert_eq!(
        decoded.presentation.authored_types,
        artifact.presentation.authored_types
    );
    let restored = TypeTable::from_snapshot(decoded.types).unwrap();
    assert_eq!(restored.get(relation_ty), &Type::Point(relation));
    let canonical = encode_canonical_sexp(&artifact).unwrap();
    assert_eq!(
        decode_canonical_sexp_with_external_defs(&canonical, &ext)
            .unwrap()
            .artifact
            .hir,
        artifact.hir
    );
    let bfab = encode_canonical_bfab(&artifact).unwrap();
    assert_eq!(
        decode_canonical_bfab_with_external_defs(&bfab, &ext)
            .unwrap()
            .artifact
            .hir,
        artifact.hir
    );
    let bytes = postcard::to_allocvec(&artifact).unwrap();
    let decoded: HirArtifact = postcard::from_bytes(&bytes).unwrap();
    assert_eq!(decoded.hir, artifact.hir);
    if let HirItemKind::Space(grid) = &mut artifact.hir.items[0].kind {
        let int_ty = grid.axes[0].ty;
        grid.axes[0].domain = lit_int(1, int_ty, 8, Span::new(10, 14));
        grid.axes[1].domain = lit_int(4, int_ty, 16, Span::new(20, 25));
    }
    let text = encode_format2_sexp(&artifact).unwrap();
    assert!(text.contains("space-relation"));
    parse_text(&text).unwrap();

    let mut swapped = artifact.clone();
    let radix_hir::HirTypeFormArg::Space(expr) =
        &mut swapped.presentation.authored_types[0].form.args[0]
    else {
        panic!("space form")
    };
    let HirSpaceExprKind::Relation { left, right } = &mut expr.kind else {
        panic!("relation")
    };
    std::mem::swap(left, right);
    assert!(matches!(
        validate_hir_artifact_with_external_defs(&swapped, &ext),
        Err(HirArtifactError::InvalidPresentation {
            issue: "space_witness_mismatch",
            ..
        })
    ));

    let mut missing = artifact.clone();
    let HirItemKind::Space(sub) = &mut missing.hir.items[1].kind else {
        panic!("space")
    };
    let HirSpaceExprKind::Refine { base, .. } = &mut sub.derived.as_mut().unwrap().kind else {
        panic!("refine")
    };
    let HirSpaceExprKind::Specialize { base, .. } = &mut base.kind else {
        panic!("specialize")
    };
    let HirSpaceExprKind::Paren(inner) = &mut base.kind else {
        panic!("paren")
    };
    let HirSpaceExprKind::Relation { right, .. } = &mut inner.kind else {
        panic!("relation")
    };
    let HirSpaceExprKind::Named { def_id, .. } = &mut right.kind else {
        panic!("named")
    };
    *def_id = Some(DefId(USER_DEF_ID_BASE + 999));
    assert!(validate_hir_artifact_with_external_defs(&missing, &ext).is_err());

    let mut missing_ref = artifact.clone();
    let mut types = TypeTable::from_snapshot(missing_ref.types.clone()).unwrap();
    let bad_ty = types.point(SpaceRef::Relation {
        left: Box::new(SpaceRef::Named(provider)),
        right: Box::new(SpaceRef::Named(DefId(USER_DEF_ID_BASE + 999))),
    });
    missing_ref.types = types.snapshot();
    let HirItemKind::Function(function) = &mut missing_ref.hir.items[2].kind else {
        panic!("function")
    };
    function.ret_ty = Some(bad_ty);
    missing_ref.presentation.authored_types.clear();
    assert!(validate_hir_artifact_with_external_defs(&missing_ref, &ext).is_err());
}

#[test]
fn field_type_rejects_stale_schema_unknown_layout_and_dangling_or_wrong_kind_domain() {
    let provider = DefId(USER_DEF_ID_BASE + 900);
    let (mut artifact, external, _, _, _) = sample_space_fixture(provider);
    let mut types = TypeTable::from_snapshot(artifact.types.clone()).expect("restore types");
    let element = types.intern(Type::Primitive(Primitive::Float));
    let n_sym = artifact
        .interner
        .iter()
        .position(|s| s == "N")
        .map(|i| Symbol(i as u32))
        .unwrap_or_else(|| {
            let sym = Symbol(artifact.interner.len() as u32);
            artifact.interner.push("N".to_owned());
            sym
        });
    let param_n = types.intern_index(IndexExpr::Param(n_sym));
    let generic_domain = SpaceRef::Specialize {
        base: Box::new(SpaceRef::Named(provider)),
        args: vec![AppliedArg::Size(param_n)],
    };
    let field_ty = types.intern(Type::Field {
        domain: generic_domain.clone(),
        element,
        layout: radix_syntax::FieldLayout::Masked,
    });
    artifact.types = types.snapshot();
    validate_hir_artifact_with_external_defs(&artifact, &external).expect("valid generic field");

    let encoded = encode_sexp(&artifact).expect("encode generic field");
    let decoded =
        decode_sexp_with_external_defs(&encoded, &external).expect("decode generic field");
    let restored = TypeTable::from_snapshot(decoded.types).expect("restore decoded types");
    assert_eq!(
        restored.get(field_ty),
        &Type::Field {
            domain: generic_domain,
            element,
            layout: radix_syntax::FieldLayout::Masked,
        }
    );

    // Stale schema version (178, immediately before field types landed in 179) fails closed.
    let mut stale = artifact.clone();
    stale.schema_version = 178;
    let stale_encoded = encode_sexp(&stale).expect("encode stale schema");
    assert!(matches!(
        decode_sexp_with_external_defs(&stale_encoded, &external),
        Err(HirArtifactError::UnsupportedSchemaVersion {
            found: 178,
            expected: radix_hir_fhir::SCHEMA_VERSION,
        })
    ));

    // Unknown field layout symbol fails decoding.
    let bad_layout = encoded.replace("masked", "strided");
    assert_ne!(bad_layout, encoded);
    assert!(decode_sexp_with_external_defs(&bad_layout, &external).is_err());

    // Dangling domain DefId fails validation.
    let mut dangling = artifact.clone();
    let mut dangling_types = TypeTable::from_snapshot(dangling.types.clone()).expect("types");
    dangling_types.intern(Type::Field {
        domain: SpaceRef::Named(DefId(USER_DEF_ID_BASE + 999)),
        element,
        layout: radix_syntax::FieldLayout::Compact,
    });
    dangling.types = dangling_types.snapshot();
    assert!(validate_hir_artifact_with_external_defs(&dangling, &external).is_err());

    // Non-space domain DefId (Struct) fails validation.
    let wrong_def = DefId(USER_DEF_ID_BASE + 901);
    let mut wrong_ext = external;
    wrong_ext
        .insert(
            wrong_def,
            ExternalDefExpectation {
                kind: ExternalDefKind::Struct,
                provider: "pkg::provider".to_owned(),
                target: "struct:Marker".to_owned(),
            },
        )
        .expect("insert external struct def");
    let mut wrong_kind = artifact;
    let mut wrong_types = TypeTable::from_snapshot(wrong_kind.types.clone()).expect("types");
    wrong_types.intern(Type::Field {
        domain: SpaceRef::Named(wrong_def),
        element,
        layout: radix_syntax::FieldLayout::Compact,
    });
    wrong_kind.types = wrong_types.snapshot();
    assert!(validate_hir_artifact_with_external_defs(&wrong_kind, &wrong_ext).is_err());
}
