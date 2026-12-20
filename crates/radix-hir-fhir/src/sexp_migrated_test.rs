use crate::test_support::text_stub_artifact as stub_artifact;
use crate::{
    HirArtifactError, SCHEMA_VERSION, decode_sexp as decode, encode_sexp as encode, wire_shape_hash,
};

#[test]
fn encode_decode_round_trip_preserves_artifact() {
    let original = stub_artifact();
    let bytes = encode(&original).expect("encode artifact");
    let decoded = decode(&bytes).expect("decode artifact");
    assert_eq!(original, decoded);
}

#[test]
fn encode_decode_round_trip_preserves_parenthesized_call_mark() {
    let mut artifact = stub_artifact();
    artifact.presentation.exprs.mark(
        radix_hir::HirId(7),
        radix_hir::HirExprMarkKind::ParenthesizedCall,
    );
    let bytes = encode(&artifact).expect("encode artifact");
    let decoded = decode(&bytes).expect("decode artifact");
    assert_eq!(artifact.presentation, decoded.presentation);
    assert!(SCHEMA_VERSION >= 156);
}

#[test]
fn encode_decode_round_trip_preserves_await_assignment_presentation() {
    use radix_hir::{HirBlock, HirId, HirItemKind, HirLocal, HirStatement, HirStatementKind};
    use radix_lexer::{Span, Symbol};
    use radix_types::DefId;

    let mut artifact = stub_artifact();
    artifact.interner[1] = "__yield_await_1".to_string();
    let local_def = DefId(1);
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        panic!("stub item must be a function");
    };
    function.body = Some(HirBlock::simple(
        vec![HirStatement {
            id: HirId(1),
            kind: HirStatementKind::Local(HirLocal {
                def_id: local_def,
                name: Symbol(1),
                ty: None,
                init: Some(radix_hir::HirExpression {
                    id: HirId(4),
                    kind: radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Nil),
                    ty: None,
                    span: Span::default(),
                }),
                mutable: false,
                is_await: true,
                runtime_provided: false,
                await_store: None,
                size: radix_hir::HirLocalSize::None,
            }),
            span: Span::default(),
        }],
        None,
        Span::default(),
    ));
    artifact
        .presentation
        .decls
        .mark(local_def, radix_hir::HirDefMarkKind::AwaitAssignment);
    let HirItemKind::Function(function) = &mut artifact.hir.items[0].kind else {
        unreachable!()
    };
    function
        .body
        .as_mut()
        .unwrap()
        .statements
        .push(HirStatement {
            id: HirId(2),
            kind: HirStatementKind::Expr(radix_hir::HirExpression {
                id: HirId(3),
                kind: radix_hir::HirExpressionKind::Yield(Box::new(radix_hir::HirExpression {
                    id: HirId(5),
                    kind: radix_hir::HirExpressionKind::Path(local_def),
                    ty: None,
                    span: Span::default(),
                })),
                ty: None,
                span: Span::default(),
            }),
            span: Span::default(),
        });
    artifact
        .presentation
        .bindings
        .discards
        .push(radix_hir::HirDiscardBinding {
            expr_id: HirId(3),
            ty: None,
            mutable: false,
            await_form: radix_hir::HirDiscardAwait::Arrow,
        });

    artifact
        .presentation
        .decls
        .mark(local_def, radix_hir::HirDefMarkKind::YieldAwait);
    let bytes = encode(&artifact).expect("encode artifact");
    let decoded = decode(&bytes).expect("decode artifact");
    assert_eq!(
        decoded
            .presentation
            .decls
            .ids_with_mark(radix_hir::HirDefMarkKind::YieldAwait)
            .collect::<Vec<_>>(),
        vec![local_def]
    );
    let mut duplicated = artifact.clone();
    duplicated
        .presentation
        .decls
        .mark(local_def, radix_hir::HirDefMarkKind::YieldAwait);
    assert!(matches!(
        decode(&encode(&duplicated).unwrap()),
        Err(HirArtifactError::InvalidPresentation {
            issue: "duplicate_yield_await_binding",
            ..
        })
    ));
    let mut authored = artifact.clone();
    authored.interner[1] = "authored".to_string();
    assert!(matches!(
        decode(&encode(&authored).unwrap()),
        Err(HirArtifactError::InvalidPresentation {
            issue: "invalid_yield_await_expansion",
            ..
        })
    ));
    let mut colliding_name = artifact.clone();
    colliding_name.interner[1] = "__yield_await_1__".to_string();
    decode(&encode(&colliding_name).unwrap()).expect("collision suffix is synthetic");
    let mut reused = artifact.clone();
    let HirItemKind::Function(function) = &mut reused.hir.items[0].kind else {
        unreachable!()
    };
    function
        .body
        .as_mut()
        .unwrap()
        .statements
        .push(HirStatement {
            id: HirId(6),
            kind: HirStatementKind::Expr(radix_hir::HirExpression {
                id: HirId(7),
                kind: radix_hir::HirExpressionKind::Block(HirBlock::simple(
                    vec![],
                    Some(Box::new(radix_hir::HirExpression {
                        id: HirId(8),
                        kind: radix_hir::HirExpressionKind::Path(local_def),
                        ty: None,
                        span: Span::default(),
                    })),
                    Span::default(),
                )),
                ty: None,
                span: Span::default(),
            }),
            span: Span::default(),
        });
    assert!(matches!(
        decode(&encode(&reused).unwrap()),
        Err(HirArtifactError::InvalidPresentation {
            issue: "invalid_yield_await_expansion",
            ..
        })
    ));
    let mut type_use = reused.clone();
    let HirItemKind::Function(function) = &mut type_use.hir.items[0].kind else {
        unreachable!()
    };
    let HirStatementKind::Expr(expr) = &mut function.body.as_mut().unwrap().statements[2].kind
    else {
        unreachable!()
    };
    expr.kind = radix_hir::HirExpressionKind::Struct(local_def, vec![]);
    assert!(matches!(
        decode(&encode(&type_use).unwrap()),
        Err(HirArtifactError::InvalidPresentation {
            issue: "invalid_yield_await_expansion",
            ..
        })
    ));
    let mut separated = artifact.clone();
    let HirItemKind::Function(function) = &mut separated.hir.items[0].kind else {
        unreachable!()
    };
    function.body.as_mut().unwrap().statements.swap(0, 1);
    assert!(matches!(
        decode(&encode(&separated).unwrap()),
        Err(HirArtifactError::InvalidPresentation {
            issue: "invalid_yield_await_expansion",
            ..
        })
    ));
    let mut not_awaited = artifact.clone();
    let HirItemKind::Function(function) = &mut not_awaited.hir.items[0].kind else {
        unreachable!()
    };
    let HirStatementKind::Local(local) = &mut function.body.as_mut().unwrap().statements[0].kind
    else {
        unreachable!()
    };
    local.is_await = false;
    // Leave only the new witness so its own validation is exercised.
    not_awaited
        .presentation
        .decls
        .marks
        .retain(|mark| matches!(mark, radix_hir::HirDefMark::YieldAwait(_)));
    assert!(matches!(
        decode(&encode(&not_awaited).unwrap()),
        Err(HirArtifactError::InvalidPresentation {
            issue: "yield_await_binding_not_awaited",
            ..
        })
    ));
    assert_eq!(
        decoded.presentation.bindings.discards[0].await_form,
        radix_hir::HirDiscardAwait::Arrow
    );
    assert_eq!(
        decoded
            .presentation
            .decls
            .ids_with_mark(radix_hir::HirDefMarkKind::AwaitAssignment)
            .collect::<Vec<_>>(),
        vec![local_def]
    );
}

#[test]
fn decode_rejects_unsupported_schema_version() {
    let future_version = SCHEMA_VERSION + 1;
    let mut artifact = stub_artifact();
    artifact.schema_version = future_version;
    let bytes = encode(&artifact).expect("encode artifact");
    match decode(&bytes) {
        Err(HirArtifactError::UnsupportedSchemaVersion { found, expected }) => {
            assert_eq!(found, future_version);
            assert_eq!(expected, SCHEMA_VERSION);
        }
        other => panic!("expected UnsupportedSchemaVersion({future_version}), got {other:?}"),
    }
}

#[test]
fn decode_rejects_schema_v163_after_test_node_arity_change() {
    assert!(
        SCHEMA_VERSION >= 164,
        "the seven-field test node requires schema 164"
    );
    let mut artifact = stub_artifact();
    artifact.schema_version = 163;
    let text = encode(&artifact).expect("encode schema-v163 artifact");
    assert!(matches!(
        decode(&text),
        Err(HirArtifactError::UnsupportedSchemaVersion { found: 163, expected })
            if expected == SCHEMA_VERSION
    ));
}

#[test]
fn decode_rejects_schema_v47_after_template_holes_wire_break() {
    let mut artifact = stub_artifact();
    artifact.schema_version = 47;
    let bytes = encode(&artifact).expect("encode schema-v47 artifact");
    assert!(matches!(
        decode(&bytes),
        Err(HirArtifactError::UnsupportedSchemaVersion {
            found: 47,
            expected: SCHEMA_VERSION,
        })
    ));
}

#[test]
fn decode_rejects_schema_v107_after_readonly_qualifier_wire_break() {
    const { assert!(SCHEMA_VERSION >= 108) };
    // Schema 108 added the authored readonly callable qualifiers (`is_readonly` on
    // `HirFunction`, `HirInterfaceMethod`, `FuncSig`, and `InterfaceCallable`), so a
    // v107 payload has a different positional layout. A stale v107 artifact must be
    // refused at the version gate, not accepted as current or misdecoded.
    let mut artifact = stub_artifact();
    artifact.schema_version = 107;
    let bytes = encode(&artifact).expect("encode schema-v107 artifact");
    assert!(matches!(
        decode(&bytes),
        Err(HirArtifactError::UnsupportedSchemaVersion {
            found: 107,
            expected: SCHEMA_VERSION,
        })
    ));
}

#[test]
fn decode_rejects_schema_v161_and_v164_after_output_removal() {
    const { assert!(SCHEMA_VERSION >= 165) };
    for version in [161, 164] {
        let mut artifact = stub_artifact();
        artifact.schema_version = version;
        let bytes = encode(&artifact).expect("encode stale artifact");
        assert!(
            matches!(decode(&bytes), Err(HirArtifactError::UnsupportedSchemaVersion {
            found, expected: SCHEMA_VERSION,
        }) if found == version)
        );
    }
}

#[test]
fn decode_rejects_schema_v124_after_static_qualifier_wire_break() {
    const { assert!(SCHEMA_VERSION >= 125) };
    let mut artifact = stub_artifact();
    artifact.schema_version = 124;
    let bytes = encode(&artifact).expect("encode schema-v124 artifact");
    assert!(matches!(
        decode(&bytes),
        Err(HirArtifactError::UnsupportedSchemaVersion {
            found: 124,
            expected: SCHEMA_VERSION,
        })
    ));
}

#[test]
fn decode_rejects_schema_v167_after_slice_proofs_and_char_retirement() {
    const { assert!(SCHEMA_VERSION >= 168) };
    let mut artifact = stub_artifact();
    artifact.schema_version = 167;
    let bytes = encode(&artifact).expect("encode schema-v167 artifact");
    assert!(matches!(
        decode(&bytes),
        Err(HirArtifactError::UnsupportedSchemaVersion {
            found: 167,
            expected: SCHEMA_VERSION,
        })
    ));
}

#[test]
fn decode_rejects_schema_v168_after_function_is_arena_flag() {
    const { assert!(SCHEMA_VERSION >= 169) };
    let mut artifact = stub_artifact();
    artifact.schema_version = 168;
    let bytes = encode(&artifact).expect("encode schema-v168 artifact");
    assert!(matches!(
        decode(&bytes),
        Err(HirArtifactError::UnsupportedSchemaVersion {
            found: 168,
            expected: SCHEMA_VERSION,
        })
    ));
}

#[test]
fn decode_rejects_a_foreign_wire_shape_with_the_current_version() {
    // A writer whose serialized types differ (a forgotten SCHEMA_VERSION bump)
    // stamps a different derived shape hash; the version matches, so only the
    // header hash can stop the misaligned positional decode.
    let mut artifact = stub_artifact();
    artifact.shape_hash = wire_shape_hash() ^ 1;
    let bytes = encode(&artifact).expect("encode foreign-shape artifact");
    match decode(&bytes) {
        Err(error @ HirArtifactError::UnsupportedWireShape { found, expected }) => {
            assert_eq!(found, wire_shape_hash() ^ 1);
            assert_eq!(expected, wire_shape_hash());
            assert!(
                error.to_string().contains("without a schema version bump"),
                "error must say what happened: {error}"
            );
        }
        other => panic!("expected UnsupportedWireShape, got {other:?}"),
    }
}

#[test]
fn decode_rejects_schema_v8_after_authored_types_wire_break() {
    let mut artifact = stub_artifact();
    artifact.schema_version = 8;
    let bytes = encode(&artifact).expect("encode schema-v8 artifact");
    assert!(matches!(
        decode(&bytes),
        Err(HirArtifactError::UnsupportedSchemaVersion {
            found: 8,
            expected: SCHEMA_VERSION,
        })
    ));
}

#[test]
fn decode_rejects_schema_v11_after_await_assignment_presentation_break() {
    let mut artifact = stub_artifact();
    artifact.schema_version = 11;
    let bytes = encode(&artifact).expect("encode schema-v11 artifact");
    assert!(matches!(
        decode(&bytes),
        Err(HirArtifactError::UnsupportedSchemaVersion {
            found: 11,
            expected: SCHEMA_VERSION,
        })
    ));
}

#[test]
fn decode_accepts_imported_nominal_def_living_in_type_table() {
    // Regression (faber run --compile on triga exempla, 2026-08-03):
    // the resolver allocates imported nominal types as fresh unit-local
    // DefIds and interns `Type::Struct(def_id)` into the type arena; the
    // definition site lives only in the type table on the wire (the
    // resolver's runtime `symbols` map is excluded, CTM E.2). A resolver
    // file-interface `Struct` export referencing such a def must load,
    // not fail with a false `DanglingIndex`.
    use crate::artifact::{
        FileExportSnapshot, FileInterfaceSnapshot, InterfaceLibraryIdentityWire, NominalKind,
        ResolverSnapshot,
    };
    use radix_lexer::Symbol;
    use radix_types::{DefId, Type, TypeTable, USER_DEF_ID_BASE};

    let mut artifact = stub_artifact();
    let imported_def = DefId(USER_DEF_ID_BASE + 12);
    let mut types = TypeTable::new();
    let struct_ty = types.intern(Type::Struct(imported_def));
    artifact.types = types.snapshot();
    artifact.interner = vec!["data".to_owned(), "BufferGeometry".to_owned()];
    artifact.resolver = ResolverSnapshot {
        namespace_exports: vec![(Symbol(0), vec![Symbol(1)])],
        file_interfaces: vec![(
            Symbol(0),
            FileInterfaceSnapshot {
                shader_contract_roles: Vec::new(),
                module_deprecation: None,
                deprecated: Vec::new(),
                deprecated_members: Vec::new(),
                eligibility_contracts: Vec::new(),
                device_contracts: Vec::new(),
                exports: vec![(
                    Symbol(1),
                    FileExportSnapshot::Struct {
                        is_json: true,
                        implements: Vec::new(),
                        def_id: imported_def,
                        ty: struct_ty,
                        type_params: Vec::new(),
                        fields: Vec::new(),
                        methods: Vec::new(),
                    },
                )],
                unavailable: Vec::new(),
                const_values: Vec::new(),
                const_members: Vec::new(),
                canonical_exports: Vec::new(),
                tensor_edge_policy_requirements: Vec::new(),
                field_walk_templates: Vec::new(),
                air_callables: Vec::new(),
                identity: Some(InterfaceLibraryIdentityWire {
                    provider: "norma".to_owned(),
                    package: Some("faber-standard-library".to_owned()),
                    module_path: vec!["collections".to_owned(), "map".to_owned()],
                }),
            },
        )],
        used_namespaces: vec![Symbol(0)],
        imported_nominal_types: vec![((NominalKind::Struct, Symbol(1)), struct_ty)],
        ambiguous_imported_nominal_types: Vec::new(),
        conversion_rows: Vec::new(),
        module_bindings: Vec::new(),
        selective_shader_contract_roles: Vec::new(),
    };
    let bytes = encode(&artifact).expect("encode artifact");
    let decoded = decode(&bytes).expect("imported nominal def in type table must load");
    assert_eq!(
        decoded.resolver.file_interfaces,
        artifact.resolver.file_interfaces
    );
}

#[test]
fn decode_rejects_imported_method_with_dangling_signature_type() {
    use crate::artifact::{
        FileExportSnapshot, FileInterfaceSnapshot, NominalKind, ResolverSnapshot,
        StructMethodSnapshot,
    };
    use radix_lexer::Symbol;
    use radix_types::{DefId, FuncSig, Type, TypeId, TypeTable, USER_DEF_ID_BASE};

    let mut artifact = stub_artifact();
    let owner_def = DefId(USER_DEF_ID_BASE + 12);
    let callback_def = DefId(USER_DEF_ID_BASE + 13);
    let mut types = TypeTable::new();
    let owner_ty = types.intern(Type::Struct(owner_def));
    artifact.types = types.snapshot();
    artifact.interner = vec![
        "demo".to_owned(),
        "Widget".to_owned(),
        "transform".to_owned(),
    ];
    artifact.resolver = ResolverSnapshot {
        namespace_exports: vec![(Symbol(0), vec![Symbol(1)])],
        file_interfaces: vec![(
            Symbol(0),
            FileInterfaceSnapshot {
                shader_contract_roles: Vec::new(),
                module_deprecation: None,
                deprecated: Vec::new(),
                deprecated_members: Vec::new(),
                eligibility_contracts: Vec::new(),
                device_contracts: Vec::new(),
                exports: vec![(
                    Symbol(1),
                    FileExportSnapshot::Struct {
                        def_id: owner_def,
                        ty: owner_ty,
                        type_params: Vec::new(),
                        fields: Vec::new(),
                        methods: vec![StructMethodSnapshot {
                            def_id: callback_def,
                            name: Symbol(2),
                            surface_name: Symbol(2),
                            sig: FuncSig {
                                type_params: Vec::new(),
                                params: Vec::new(),
                                ret: TypeId(999),
                                err: None,
                                is_async: false,
                                is_generator: false,
                                is_capturing: false,
                                is_pure: false,
                                is_readonly: false,
                                is_static: false,
                            },
                            visibility: radix_syntax::MemberVisibility::Public,
                            unavailable: Vec::new(),
                        }],
                        is_json: false,
                        implements: Vec::new(),
                    },
                )],
                unavailable: Vec::new(),
                const_values: Vec::new(),
                const_members: Vec::new(),
                canonical_exports: Vec::new(),
                tensor_edge_policy_requirements: Vec::new(),
                field_walk_templates: Vec::new(),
                air_callables: Vec::new(),
                identity: None,
            },
        )],
        used_namespaces: vec![Symbol(0)],
        imported_nominal_types: vec![((NominalKind::Struct, Symbol(1)), owner_ty)],
        ambiguous_imported_nominal_types: Vec::new(),
        conversion_rows: Vec::new(),
        module_bindings: Vec::new(),
        selective_shader_contract_roles: Vec::new(),
    };

    let bytes = encode(&artifact).expect("encode malformed imported method artifact");
    assert!(matches!(
        decode(&bytes),
        Err(HirArtifactError::DanglingIndex {
            kind: "TypeId",
            index: 999,
            ..
        })
    ));
}

#[test]
fn decode_round_trips_registry_conversion_rows() {
    // CTR-05: the artifact carries the coherence registry's ordered pairs
    // and stable ordinary-function DefIds. Builtin and user rows share the
    // one wire shape; destination-union arm rows are gone.
    use crate::artifact::{ConversionRowSnapshot, ResolverSnapshot};
    use radix_lexer::Span;
    use radix_types::{DefId, Primitive, TypeTable};

    let mut artifact = stub_artifact();
    let types = TypeTable::new();
    let source = types.primitive(Primitive::Int);
    let destination = types.primitive(Primitive::Float);
    artifact.types = types.snapshot();
    artifact.resolver = ResolverSnapshot {
        namespace_exports: Vec::new(),
        file_interfaces: Vec::new(),
        used_namespaces: Vec::new(),
        imported_nominal_types: Vec::new(),
        ambiguous_imported_nominal_types: Vec::new(),
        conversion_rows: vec![
            ConversionRowSnapshot {
                source,
                destination,
                fn_def_id: Some(DefId(radix_types::USER_DEF_ID_BASE + 1)),
                span: Span::new(3, 9),
                builtin: false,
            },
            ConversionRowSnapshot {
                source: destination,
                destination: source,
                fn_def_id: None,
                span: Span::default(),
                builtin: true,
            },
        ],
        module_bindings: Vec::new(),
        selective_shader_contract_roles: Vec::new(),
    };

    let bytes = encode(&artifact).expect("encode artifact");
    let decoded = decode(&bytes).expect("registry rows must round-trip");
    let rows = &decoded.resolver.conversion_rows;
    assert_eq!(rows.len(), 2, "both registry rows survive the boundary");
    let user = &rows[0];
    assert_eq!(user.source, source);
    assert_eq!(user.destination, destination);
    assert_eq!(
        user.fn_def_id,
        Some(DefId(radix_types::USER_DEF_ID_BASE + 1))
    );
    assert!(!user.builtin);
    let builtin = &rows[1];
    assert_eq!(
        (builtin.source, builtin.destination, builtin.builtin),
        (destination, source, true),
        "ordered pair identity is preserved, not collapsed"
    );
}

#[test]
fn decode_rejects_registry_row_with_dangling_fn_def() {
    // Negative control: a registry row naming a DefId with no definition
    // site anywhere in the artifact must fail closed as DanglingIndex.
    use crate::artifact::{ConversionRowSnapshot, ResolverSnapshot};
    use radix_lexer::Span;
    use radix_types::{DefId, Primitive, TypeTable, USER_DEF_ID_BASE};

    let mut artifact = stub_artifact();
    let types = TypeTable::new();
    let source = types.primitive(Primitive::Int);
    let destination = types.primitive(Primitive::Float);
    artifact.types = types.snapshot();
    let phantom = DefId(USER_DEF_ID_BASE + 12);
    artifact.resolver = ResolverSnapshot {
        namespace_exports: Vec::new(),
        file_interfaces: Vec::new(),
        used_namespaces: Vec::new(),
        imported_nominal_types: Vec::new(),
        ambiguous_imported_nominal_types: Vec::new(),
        conversion_rows: vec![ConversionRowSnapshot {
            source,
            destination,
            fn_def_id: Some(phantom),
            span: Span::default(),
            builtin: false,
        }],
        module_bindings: Vec::new(),
        selective_shader_contract_roles: Vec::new(),
    };

    let bytes = encode(&artifact).expect("encode artifact");
    match decode(&bytes) {
        Err(HirArtifactError::DanglingIndex {
            kind: "DefId",
            index,
            ..
        }) => assert_eq!(index, phantom.0),
        other => panic!("expected DanglingIndex DefId, got {other:?}"),
    }
}

#[test]
fn decode_rejects_nominal_def_with_no_def_site() {
    // Negative control: a nominal DefId that appears only in the type
    // table (Type::Struct) with no export identity anywhere — not in the
    // HIR tree, not in the library registry, not in a resolver
    // file-interface export — must still fail closed with
    // `DanglingIndex`: the def-site collection must not over-accept
    // type-table-only DefIds (U2.3, S2).
    use crate::artifact::ResolverSnapshot;
    use radix_types::{DefId, Type, TypeTable, USER_DEF_ID_BASE};

    let mut artifact = stub_artifact();
    let phantom_def = DefId(USER_DEF_ID_BASE + 12);
    let mut types = TypeTable::new();
    types.intern(Type::Struct(phantom_def));
    artifact.types = types.snapshot();
    artifact.resolver = ResolverSnapshot {
        namespace_exports: Vec::new(),
        file_interfaces: Vec::new(),
        used_namespaces: Vec::new(),
        imported_nominal_types: Vec::new(),
        ambiguous_imported_nominal_types: Vec::new(),
        conversion_rows: Vec::new(),
        module_bindings: Vec::new(),
        selective_shader_contract_roles: Vec::new(),
    };
    let bytes = encode(&artifact).expect("encode artifact");
    match decode(&bytes) {
        Err(HirArtifactError::DanglingIndex {
            kind: "DefId",
            index,
            ..
        }) => assert_eq!(index, phantom_def.0),
        other => panic!("expected DanglingIndex DefId, got {other:?}"),
    }
}

/// N7E-1: policy-float cells round-trip and pass integrity validation.
#[test]
fn policy_float_cells_round_trip_through_the_artifact_codec() {
    use radix_types::{FloatPolicy, NumericWidth, Type, TypeTable};

    let mut table = TypeTable::new();
    let trapping = table.intern(Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32));
    let saturating = table.intern(Type::PolicyFloat(
        FloatPolicy::Saturating,
        NumericWidth::F64,
    ));
    let mut artifact = stub_artifact();
    artifact.types = table.snapshot();

    let bytes = encode(&artifact).expect("encode artifact");
    let decoded = decode(&bytes).expect("decode artifact with policy-float cells");
    assert_eq!(decoded.schema_version, SCHEMA_VERSION);
    assert_eq!(artifact, decoded);

    let restored = TypeTable::from_snapshot(decoded.types).expect("restore type table");
    assert_eq!(
        restored.get(trapping),
        &Type::PolicyFloat(FloatPolicy::Trapping, NumericWidth::F32)
    );
    assert_eq!(
        restored.get(saturating),
        &Type::PolicyFloat(FloatPolicy::Saturating, NumericWidth::F64)
    );
}

#[test]
fn decode_rejects_schema_v65_without_ordinary_eligibility_contracts() {
    let mut artifact = stub_artifact();
    artifact.schema_version = 65;
    let bytes = encode(&artifact).expect("encode old schema header");
    assert!(matches!(
        decode(&bytes),
        Err(HirArtifactError::UnsupportedSchemaVersion {
            found: 65,
            expected: SCHEMA_VERSION,
        })
    ));
}
