//! Parity tests comparing direct [`crate::validate_hir_artifact`] against
//! the full S-expression round trip [`crate::encode_sexp`] + [`crate::decode_sexp`].

use crate::artifact::{ProviderCarriageEntryWire, ProviderUnitWire};
use crate::error::HirArtifactError;
use crate::test_support::text_stub_artifact;
use crate::{SCHEMA_VERSION, decode_sexp, encode_sexp, validate_hir_artifact, wire_shape_hash};
use radix_hir::{HirBlock, HirExpression, HirExpressionKind, HirId, HirItemKind};
use radix_lexer::{KeywordId, Span};
use radix_types::{DefId, IndexExpr, IndexVar, TypeTable, TypeTableSnapshot, USER_DEF_ID_BASE};
use std::collections::BTreeMap;

fn provider_unit(types: TypeTableSnapshot) -> ProviderCarriageEntryWire {
    let base = text_stub_artifact();
    ProviderCarriageEntryWire::Unit(Box::new(ProviderUnitWire {
        hir: base.hir,
        types,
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
    }))
}

fn assert_matching_err(artifact: &crate::HirArtifact) -> HirArtifactError {
    let direct = validate_hir_artifact(artifact).expect_err("direct validation must reject");
    let encoded = encode_sexp(artifact).expect("artifact encodes to sexp");
    let round_trip = decode_sexp(&encoded).expect_err("decode_sexp must reject");
    assert_eq!(format!("{direct:?}"), format!("{round_trip:?}"));
    direct
}

#[test]
fn valid_artifact_passes_with_and_without_nested_providers() {
    let mut artifact = text_stub_artifact();
    let inner = provider_unit(TypeTable::new().snapshot());
    let mut outer = provider_unit(TypeTable::new().snapshot());
    if let ProviderCarriageEntryWire::Unit(unit) = &mut outer {
        unit.nested.insert("inner".to_owned(), inner);
    }
    artifact.provider_units.insert("outer".to_owned(), outer);
    validate_hir_artifact(&artifact).expect("direct validation accepts valid artifact");
    let encoded = encode_sexp(&artifact).expect("encodes");
    decode_sexp(&encoded).expect("decode_sexp accepts valid artifact");
}

#[test]
fn point_typed_closure_is_refused_in_root_and_provider() {
    use radix_types::{AppliedArg, Primitive, SpaceRef, Type};

    let mut root = text_stub_artifact();
    let def = root.hir.items[0].def_id;
    let mut types = TypeTable::new();
    let named = types.point(SpaceRef::Named(def));
    let point = types.point(SpaceRef::Mapping {
        domain: Box::new(SpaceRef::Named(def)),
        codomain: Box::new(SpaceRef::Named(def)),
    });
    let alias = types.intern(Type::Alias(def, point));
    let int = types.primitive(Primitive::Int);
    let applied = types.intern(Type::Applied(alias, vec![AppliedArg::Type(int)]));
    let parameter = types.intern(Type::Param(radix_lexer::Symbol(0)));
    let generic_alias = types.intern(Type::Alias(def, parameter));
    let unresolved = types.intern(Type::Applied(generic_alias, vec![AppliedArg::Type(point)]));
    root.types = types.snapshot();
    for closure_ty in [named, point, alias, applied, unresolved] {
        let closure = HirExpression {
            id: HirId(1),
            kind: HirExpressionKind::Closure(
                Vec::new(),
                None,
                None,
                Box::new(HirExpression {
                    id: HirId(2),
                    kind: HirExpressionKind::Empty,
                    ty: None,
                    span: Span::default(),
                }),
            ),
            ty: Some(closure_ty),
            span: Span::default(),
        };
        if let HirItemKind::Function(func) = &mut root.hir.items[0].kind {
            func.body = Some(HirBlock::simple(
                Vec::new(),
                Some(Box::new(closure.clone())),
                Span::default(),
            ));
        }
        assert!(matches!(
            assert_matching_err(&root),
            HirArtifactError::MalformedSnapshot {
                kind: "closure admission",
                ..
            }
        ));

        let mut outer = text_stub_artifact();
        let mut provider = provider_unit(types.snapshot());
        if let ProviderCarriageEntryWire::Unit(unit) = &mut provider {
            unit.hir.entry = Some(HirBlock::simple(
                Vec::new(),
                Some(Box::new(closure)),
                Span::default(),
            ));
        }
        outer.provider_units.insert("provider".to_owned(), provider);
        assert!(matches!(
            assert_matching_err(&outer),
            HirArtifactError::MalformedSnapshot {
                kind: "closure admission",
                ..
            }
        ));
    }
}

#[test]
fn forged_closure_types_are_refused_in_point_slots() {
    use radix_types::{Primitive, SpaceRef};
    for forged in [false, true] {
        for returns in [false, true] {
            let mut root = text_stub_artifact();
            let def = root.hir.items[0].def_id;
            let mut types = TypeTable::new();
            let point = types.point(SpaceRef::Named(def));
            let ordinary = types.primitive(Primitive::Int);
            root.types = types.snapshot();
            let closure = HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Closure(
                    Vec::new(),
                    None,
                    None,
                    Box::new(HirExpression {
                        id: HirId(2),
                        kind: HirExpressionKind::Empty,
                        ty: None,
                        span: Span::default(),
                    }),
                ),
                ty: forged.then_some(ordinary),
                span: Span::default(),
            };
            if let HirItemKind::Function(func) = &mut root.hir.items[0].kind {
                if returns {
                    func.ret_ty = Some(point);
                    func.body = Some(HirBlock::simple(
                        Vec::new(),
                        Some(Box::new(closure)),
                        Span::default(),
                    ));
                } else {
                    func.body = Some(HirBlock::simple(
                        vec![radix_hir::HirStatement {
                            id: HirId(3),
                            kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
                                def_id: DefId(USER_DEF_ID_BASE + 1),
                                name: radix_lexer::Symbol(0),
                                ty: Some(point),
                                init: Some(closure),
                                mutable: false,
                                is_await: false,
                                runtime_provided: false,
                                await_store: None,
                                size: radix_hir::HirLocalSize::None,
                            }),
                            span: Span::default(),
                        }],
                        None,
                        Span::default(),
                    ));
                }
            }
            assert!(matches!(
                assert_matching_err(&root),
                HirArtifactError::MalformedSnapshot {
                    kind: "closure admission",
                    ..
                }
            ));
            let mut provider = provider_unit(types.snapshot());
            if let ProviderCarriageEntryWire::Unit(unit) = &mut provider {
                unit.hir = root.hir.clone();
            }
            let mut outer = text_stub_artifact();
            outer.provider_units.insert("provider".to_owned(), provider);
            assert!(matches!(
                assert_matching_err(&outer),
                HirArtifactError::MalformedSnapshot {
                    kind: "closure admission",
                    ..
                }
            ));
        }
    }
}

#[test]
fn point_call_arguments_and_tuple_fields_reject_forged_closures_but_unrelated_closures_pass() {
    use radix_types::{FuncSig, ParamType, Primitive, SemanticParamMode, SpaceRef, Type};
    for point_argument in [false, true] {
        for tuple in [false, true] {
            let mut root = text_stub_artifact();
            let def = root.hir.items[0].def_id;
            let mut types = TypeTable::new();
            let point = types.point(SpaceRef::Named(def));
            let alias = types.intern(Type::Alias(def, point));
            let int = types.primitive(Primitive::Int);
            let expected = if point_argument { alias } else { int };
            let signature = types.function(FuncSig {
                type_params: vec![],
                params: vec![ParamType {
                    ty: expected,
                    mode: SemanticParamMode::Owned,
                    optional: false,
                    sponte: false,
                }],
                ret: point,
                err: None,
                is_async: false,
                is_generator: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
            });
            let tuple_ty = types.intern(Type::Tuple(vec![expected]));
            root.types = types.snapshot();
            let closure = HirExpression {
                id: HirId(2),
                kind: HirExpressionKind::Closure(
                    vec![],
                    None,
                    None,
                    Box::new(HirExpression {
                        id: HirId(3),
                        kind: HirExpressionKind::Empty,
                        ty: None,
                        span: Span::default(),
                    }),
                ),
                ty: None,
                span: Span::default(),
            };
            let expr = if tuple {
                HirExpression {
                    id: HirId(1),
                    kind: HirExpressionKind::Tuple(vec![closure], None),
                    ty: Some(tuple_ty),
                    span: Span::default(),
                }
            } else {
                HirExpression {
                    id: HirId(1),
                    kind: HirExpressionKind::Call(
                        Box::new(HirExpression {
                            id: HirId(4),
                            kind: HirExpressionKind::Path(def),
                            ty: Some(signature),
                            span: Span::default(),
                        }),
                        vec![],
                        vec![radix_hir::HirCallArg {
                            name: None,
                            spread: false,
                            marker: None,
                            expr: closure,
                            span: Span::default(),
                        }],
                        None,
                    ),
                    ty: Some(point),
                    span: Span::default(),
                }
            };
            if let HirItemKind::Function(func) = &mut root.hir.items[0].kind {
                func.ret_ty = if tuple { None } else { Some(point) };
                func.body = Some(HirBlock::simple(
                    vec![],
                    Some(Box::new(expr)),
                    Span::default(),
                ));
            }
            if point_argument {
                assert!(matches!(
                    assert_matching_err(&root),
                    HirArtifactError::MalformedSnapshot {
                        kind: "closure admission",
                        ..
                    }
                ));
            } else {
                validate_hir_artifact(&root).expect("unrelated closure is not a point value");
            }
        }
    }
}

#[test]
fn struct_point_field_rejects_forged_closure() {
    use radix_types::{SpaceRef, Type};
    let mut root = text_stub_artifact();
    let space = root.hir.items[0].def_id;
    let structure = DefId(USER_DEF_ID_BASE + 1);
    let mut types = TypeTable::new();
    let point = types.point(SpaceRef::Named(space));
    let alias = types.intern(Type::Alias(space, point));
    root.types = types.snapshot();
    root.hir.items.push(radix_hir::HirItem {
        id: HirId(10),
        def_id: structure,
        annotations: vec![],
        span: Span::default(),
        kind: HirItemKind::Struct(radix_hir::HirStruct {
            name: radix_lexer::Symbol(0),
            type_params: vec![],
            methods: vec![],
            implements: vec![],
            fields: vec![radix_hir::HirField {
                def_id: DefId(USER_DEF_ID_BASE + 2),
                name: radix_lexer::Symbol(0),
                ty: alias,
                modifier: None,
                sponte: false,
                annotations: vec![],
                init: None,
                span: Span::default(),
            }],
        }),
    });
    let closure = HirExpression {
        id: HirId(2),
        kind: HirExpressionKind::Closure(
            vec![],
            None,
            None,
            Box::new(HirExpression {
                id: HirId(3),
                kind: HirExpressionKind::Empty,
                ty: None,
                span: Span::default(),
            }),
        ),
        ty: None,
        span: Span::default(),
    };
    if let HirItemKind::Function(func) = &mut root.hir.items[0].kind {
        func.body = Some(HirBlock::simple(
            vec![],
            Some(Box::new(HirExpression {
                id: HirId(1),
                kind: HirExpressionKind::Struct(structure, vec![(radix_lexer::Symbol(0), closure)]),
                ty: None,
                span: Span::default(),
            })),
            Span::default(),
        ));
    }
    assert!(matches!(
        assert_matching_err(&root),
        HirArtifactError::MalformedSnapshot {
            kind: "closure admission",
            ..
        }
    ));
}

#[test]
fn rejects_schema_and_wire_shape_mismatch_identically() {
    let mut bad_schema = text_stub_artifact();
    bad_schema.schema_version = SCHEMA_VERSION + 1;
    assert!(matches!(
        assert_matching_err(&bad_schema),
        HirArtifactError::UnsupportedSchemaVersion { found, expected }
            if found == SCHEMA_VERSION + 1 && expected == SCHEMA_VERSION
    ));

    let mut bad_shape = text_stub_artifact();
    bad_shape.shape_hash = wire_shape_hash().wrapping_add(1);
    assert!(matches!(
        assert_matching_err(&bad_shape),
        HirArtifactError::UnsupportedWireShape { .. }
    ));
}

#[test]
fn rejects_dangling_def_id_in_root_and_nested_provider() {
    let mut root_bad = text_stub_artifact();
    let dangling = DefId(USER_DEF_ID_BASE + 999);
    let expr = HirExpression {
        id: HirId(1),
        kind: HirExpressionKind::Path(dangling),
        ty: None,
        span: Span::default(),
    };
    if let HirItemKind::Function(func) = &mut root_bad.hir.items[0].kind {
        func.body = Some(HirBlock::simple(
            Vec::new(),
            Some(Box::new(expr.clone())),
            Span::default(),
        ));
    }
    assert!(matches!(
        assert_matching_err(&root_bad),
        HirArtifactError::DanglingIndex { kind: "DefId", index, .. } if index == dangling.0
    ));

    let mut nested_bad = text_stub_artifact();
    let mut inner = provider_unit(TypeTable::new().snapshot());
    if let ProviderCarriageEntryWire::Unit(unit) = &mut inner {
        unit.hir.entry = Some(HirBlock::simple(
            Vec::new(),
            Some(Box::new(expr)),
            Span::default(),
        ));
    }
    nested_bad.provider_units.insert("prov".to_owned(), inner);
    assert!(matches!(
        assert_matching_err(&nested_bad),
        HirArtifactError::DanglingIndex { kind: "DefId", index, .. } if index == dangling.0
    ));
}

#[test]
fn rejects_stale_next_index_var_in_root_and_nested_provider() {
    let base = TypeTable::new().snapshot();
    let mut indices = base.indices().to_vec();
    indices.push(IndexExpr::Infer(IndexVar(base.next_index_var())));
    let bad_snapshot = TypeTableSnapshot::from_parts(
        base.types().to_vec(),
        indices,
        base.unspecified_shape(),
        base.next_index_var(),
        base.authored_bits(),
        base.authored_page_width(),
    );

    let mut root_bad = text_stub_artifact();
    root_bad.types = bad_snapshot.clone();
    assert!(matches!(
        assert_matching_err(&root_bad),
        HirArtifactError::MalformedSnapshot { kind: "sexp", ref detail }
            if detail == "next index variable is not fresh"
    ));

    let mut nested_bad = text_stub_artifact();
    nested_bad
        .provider_units
        .insert("prov".to_owned(), provider_unit(bad_snapshot));
    assert!(matches!(
        assert_matching_err(&nested_bad),
        HirArtifactError::MalformedSnapshot { kind: "sexp", ref detail }
            if detail == "next index variable is not fresh"
    ));
}

#[test]
fn rejects_duplicate_policy_sites_and_words() {
    let base = TypeTable::new().snapshot();
    let dup_site = base
        .clone()
        .with_forwarded_builtin_policy_words(vec![(1, Vec::new()), (1, Vec::new())]);
    let mut artifact = text_stub_artifact();
    artifact.types = dup_site;
    assert!(matches!(
        assert_matching_err(&artifact),
        HirArtifactError::MalformedSnapshot { kind: "sexp", ref detail }
            if detail == "duplicate policy site"
    ));

    let dup_word = base.clone().with_forwarded_builtin_policy_words(vec![(
        1,
        vec![
            ("alpha".to_owned(), KeywordId::Ad),
            ("alpha".to_owned(), KeywordId::Ad),
        ],
    )]);
    let mut nested_bad = text_stub_artifact();
    nested_bad
        .provider_units
        .insert("prov".to_owned(), provider_unit(dup_word));
    assert!(matches!(
        assert_matching_err(&nested_bad),
        HirArtifactError::MalformedSnapshot { kind: "sexp", ref detail }
            if detail == "duplicate policy word"
    ));
}

#[test]
fn rejects_missing_primitive_in_type_table_snapshot() {
    let base = TypeTable::new().snapshot();
    let empty_types = TypeTableSnapshot::from_parts(
        Vec::new(),
        base.indices().to_vec(),
        None,
        base.next_index_var(),
        base.authored_bits(),
        base.authored_page_width(),
    );
    let mut artifact = text_stub_artifact();
    artifact.types = empty_types;
    assert!(matches!(
        assert_matching_err(&artifact),
        HirArtifactError::MalformedSnapshot { kind: "sexp", ref detail }
            if detail.contains("missing primitive type")
    ));
}
