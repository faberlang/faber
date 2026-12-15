use super::*;
use crate::test_support::text_stub_artifact as stub_artifact;

#[test]
fn loaded_provider_arenas_and_failures_survive_unit_codecs() {
    let mut artifact = stub_artifact();
    let id = radix_types::DefId(radix_types::USER_DEF_ID_BASE + 1);
    artifact.hir.items[0].def_id = id;
    artifact.kernel_eligibility.functions[0].0 = id;
    let mut nested = BTreeMap::new();
    nested.insert(
        "missing".to_owned(),
        ProviderCarriageEntryWire::Failed {
            message: "unavailable".to_owned(),
        },
    );
    let mut provider_types = radix_types::TypeTable::new();
    let width = radix_types::NumericWidth::SignedBits(128);
    provider_types.inferred_int(width);
    let mut hir = artifact.hir.clone();
    let radix_hir::HirItemKind::Function(function) = &mut hir.items[0].kind else {
        panic!("provider function")
    };
    let expr = |id, kind| radix_hir::HirExpression {
        id: radix_hir::HirId(id),
        kind,
        ty: Some(radix_types::TypeId(0)),
        span: Default::default(),
    };
    function.type_params.push(radix_hir::HirTypeParam {
        def_id: radix_types::DefId(radix_types::USER_DEF_ID_BASE + 5),
        name: radix_lexer::Symbol(0),
        kind: radix_syntax::GenericParamKind::Type,
        span: Default::default(),
        constraint: radix_hir::HirTypeParamConstraint::Signed,
        default: None,
        domain: None,
    });
    // Two initialized locals the carried admission facts may name.
    let local = radix_types::DefId(radix_types::USER_DEF_ID_BASE + 2);
    let other = radix_types::DefId(radix_types::USER_DEF_ID_BASE + 3);
    let local_stmt = |id, def_id| radix_hir::HirStatement {
        id: radix_hir::HirId(id),
        kind: radix_hir::HirStatementKind::Local(radix_hir::HirLocal {
            def_id,
            name: radix_lexer::Symbol(0),
            ty: Some(radix_types::TypeId(0)),
            init: Some(expr(
                id + 4,
                if def_id == local {
                    radix_hir::HirExpressionKind::Path(other)
                } else {
                    radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(1))
                },
            )),
            mutable: false,
            is_await: false,
            runtime_provided: false,
            await_store: None,
            size: radix_hir::HirLocalSize::None,
        }),
        span: Default::default(),
    };
    function.body = Some(radix_hir::HirBlock {
        statements: vec![local_stmt(3, local), local_stmt(4, other)],
        expr: Some(Box::new(expr(
            1,
            radix_hir::HirExpressionKind::Conversion {
                source: Box::new(expr(
                    2,
                    radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(1)),
                )),
                target: radix_hir::HirConversionTarget::Type(radix_types::TypeId(0)),
                params: vec![],
                recovery: None,
                route: None,
                implicit: None,
            },
        ))),
        ..Default::default()
    });
    artifact.hir = hir.clone();
    let le = radix_syntax::ConversionPolicy::Le.bit();
    let be = radix_syntax::ConversionPolicy::Be.bit();
    artifact.conversion_policy_verdicts = vec![(radix_hir::HirId(1), le)];
    let provider = ProviderUnitWire {
        hir,
        types: provider_types.snapshot(),
        authored_wide_int: Some(crate::AuthoredWideIntWire { first: None }),
        resolved_generic_calls: artifact.resolved_generic_calls.clone(),
        conversion_policy_verdicts: vec![(radix_hir::HirId(1), be)],
        interner: artifact.interner.clone(),
        resolver: artifact.resolver.clone(),
        conversation_constructor: artifact.conversation_constructor,
        tensor_edge_policies: artifact.tensor_edge_policies.clone(),
        shape_obligations: artifact.shape_obligations.clone(),
        radix_lanes: vec![crate::RadixLaneEntryWire {
            def_id: id,
            lane: crate::RadixLaneWire::Air,
            backward: None,
        }],
        kernel_eligibility: artifact.kernel_eligibility.clone(),
        nested,
        local_constant_facts: vec![
            crate::LocalConstantFactWire {
                owner: id,
                local,
                dependencies: vec![other],
                deferred: true,
            },
            crate::LocalConstantFactWire {
                owner: id,
                local: other,
                dependencies: vec![],
                deferred: false,
            },
        ],
    };
    // Reject the old schema before inspecting its truncated provider layout.
    let mut old = artifact.clone();
    old.schema_version = 146;
    old.provider_units.insert(
        "provider".to_owned(),
        ProviderCarriageEntryWire::Unit(Box::new(provider)),
    );
    let text = crate::encode_sexp(&old).unwrap();
    let mut sexp = crate::sexp::parse_text(&text).unwrap();
    fn remove_provider_facts(value: &mut handroll::sexp::Sexp) -> usize {
        use handroll::sexp::Sexp;
        let Sexp::List(items) = value else { return 0 };
        if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "unit") {
            assert_eq!(items.len(), 14);
            items.truncate(9);
            return 1;
        }
        items.iter_mut().map(remove_provider_facts).sum()
    }
    assert_eq!(remove_provider_facts(&mut sexp), 1);
    assert!(matches!(
        crate::decode_sexp(&sexp.to_string_compact()),
        Err(crate::HirArtifactError::UnsupportedSchemaVersion {
            found: 146,
            expected: crate::SCHEMA_VERSION
        })
    ));

    artifact.provider_units.insert(
        "provider".to_owned(),
        old.provider_units.remove("provider").unwrap(),
    );
    let ProviderCarriageEntryWire::Unit(carried) = &artifact.provider_units["provider"] else {
        panic!("provider")
    };
    let facts = carried.local_constant_facts.clone();
    let text = crate::encode_sexp(&artifact).expect("encode sexp");
    let mut stale = crate::sexp::parse_text(&text).unwrap();
    fn remove_carrier(value: &mut handroll::sexp::Sexp) -> usize {
        use handroll::sexp::Sexp;
        let Sexp::List(items) = value else { return 0 };
        if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "unit") {
            assert_eq!(items.len(), 14);
            items.pop();
            return 1;
        }
        items.iter_mut().map(remove_carrier).sum()
    }
    assert_eq!(remove_carrier(&mut stale), 1);
    assert!(matches!(
        load_sexp(&stale.to_string_compact()),
        Err(crate::HirArtifactError::MalformedSnapshot { detail, .. })
            if detail == "node arity mismatch"
    ));
    for loaded in [
        load_sexp(&text).expect("load text"),
        load_sexp(&format!("+++ sexp hir\r\n{text}")).expect("load section"),
    ] {
        let LoadedProviderEntry::Unit(provider) = &loaded.provider_units["provider"] else {
            panic!("provider")
        };
        assert_eq!(provider.interner.resolve(radix_lexer::Symbol(0)), "main");
        assert_eq!(provider.radix_lanes[0].def_id, id);
        assert!(matches!(
            provider.radix_lanes[0].lane,
            crate::RadixLaneWire::Air
        ));
        assert_eq!(provider.kernel_eligibility, artifact.kernel_eligibility);
        assert_eq!(provider.local_constant_facts, facts);
        assert_eq!(provider.types.snapshot(), provider_types.snapshot());
        assert_eq!(provider.types.first_wide_int(), Some(width));
        assert_eq!(provider.types.first_authored_wide_int(), None);
        assert_eq!(loaded.types.conversion_policy_verdicts.get(&1), Some(&le));
        assert_eq!(provider.types.conversion_policy_verdicts.get(&1), Some(&be));
        assert!(
            matches!(&provider.nested["missing"], LoadedProviderEntry::Failed { message } if message == "unavailable")
        );
    }

    use radix_hir::HirId;
    for rows in [
        vec![(HirId(2), be)], // An existing expression, but not a conversion.
        vec![(HirId(1), be), (HirId(1), be)],
        vec![(HirId(1), u16::MAX)],
    ] {
        let mut invalid = artifact.clone();
        let ProviderCarriageEntryWire::Unit(provider) =
            invalid.provider_units.get_mut("provider").unwrap()
        else {
            panic!("provider")
        };
        provider.conversion_policy_verdicts = rows;
        assert!(matches!(
            crate::decode_sexp(&crate::encode_sexp(&invalid).unwrap()),
            Err(HirArtifactError::MalformedSnapshot {
                kind: "conversion policy verdicts",
                ..
            })
        ));
    }

    // A carried admission fact must name an initialized local of its owner, and
    // each dependency a marked local of the same owner; other identities refuse.
    let fact = |local, dependencies| crate::LocalConstantFactWire {
        owner: id,
        local,
        dependencies,
        deferred: true,
    };
    for (rows, detail) in [
        (
            vec![fact(
                radix_types::DefId(radix_types::USER_DEF_ID_BASE + 4),
                vec![],
            )],
            "not an initialized local",
        ),
        (
            vec![fact(local, vec![]), fact(local, vec![])],
            "duplicate local",
        ),
        (vec![fact(local, vec![other])], "not a marked local"),
        (
            vec![fact(local, vec![]), fact(other, vec![])],
            "missing dependency",
        ),
    ] {
        let mut invalid = artifact.clone();
        let ProviderCarriageEntryWire::Unit(provider) =
            invalid.provider_units.get_mut("provider").unwrap()
        else {
            panic!("provider")
        };
        provider.local_constant_facts = rows;
        let Err(error) = crate::decode_sexp(&crate::encode_sexp(&invalid).unwrap()) else {
            panic!("invalid local constant facts must be refused")
        };
        assert!(
            matches!(
                &error,
                HirArtifactError::MalformedSnapshot { kind: "local constant facts", detail: found }
                    if found.contains(detail)
            ),
            "{error:?}"
        );
    }
}

#[test]
fn loaded_rejects_duplicate_provider_symbols() {
    let mut artifact = stub_artifact();
    let provider = ProviderUnitWire {
        hir: artifact.hir.clone(),
        types: artifact.types.clone(),
        authored_wide_int: artifact.authored_wide_int,
        resolved_generic_calls: vec![],
        conversion_policy_verdicts: Vec::new(),
        interner: vec!["same".into(), "same".into()],
        resolver: artifact.resolver.clone(),
        conversation_constructor: artifact.conversation_constructor,
        tensor_edge_policies: artifact.tensor_edge_policies.clone(),
        shape_obligations: artifact.shape_obligations.clone(),
        radix_lanes: artifact.radix_lanes.clone(),
        kernel_eligibility: artifact.kernel_eligibility.clone(),
        nested: BTreeMap::new(),
        local_constant_facts: Vec::new(),
    };
    artifact.provider_units.insert(
        "provider".into(),
        ProviderCarriageEntryWire::Unit(Box::new(provider)),
    );
    let text = crate::encode_sexp(&artifact).unwrap();
    assert!(load_sexp(&text).is_err());
}

#[test]
fn loaded_section_rejects_trailing_documents_and_wrong_headers() {
    let mut artifact = stub_artifact();
    let id = radix_types::DefId(radix_types::USER_DEF_ID_BASE + 1);
    artifact.hir.items[0].def_id = id;
    artifact.kernel_eligibility.functions[0].0 = id;
    let text = crate::encode_sexp(&artifact).expect("encode");
    assert!(load_sexp(&format!("+++ sexp hir\n{text}\n+++ sexp mir\n(mir)")).is_err());
    assert!(load_sexp(&format!("+++ sexp mir\n{text}")).is_err());
}

#[test]
fn loaded_provider_rejects_invalid_lane_and_helper_proofs() {
    let mut artifact = stub_artifact();
    let provider = ProviderUnitWire {
        hir: artifact.hir.clone(),
        types: artifact.types.clone(),
        authored_wide_int: artifact.authored_wide_int.clone(),
        resolved_generic_calls: artifact.resolved_generic_calls.clone(),
        conversion_policy_verdicts: artifact.conversion_policy_verdicts.clone(),
        interner: artifact.interner.clone(),
        resolver: artifact.resolver.clone(),
        conversation_constructor: artifact.conversation_constructor,
        tensor_edge_policies: artifact.tensor_edge_policies.clone(),
        shape_obligations: artifact.shape_obligations.clone(),
        radix_lanes: vec![],
        kernel_eligibility: artifact.kernel_eligibility.clone(),
        nested: BTreeMap::new(),
        local_constant_facts: Vec::new(),
    };
    artifact.provider_units.insert(
        "provider".into(),
        ProviderCarriageEntryWire::Unit(Box::new(provider)),
    );
    let mut invalid = artifact.clone();
    let ProviderCarriageEntryWire::Unit(provider) =
        invalid.provider_units.get_mut("provider").unwrap()
    else {
        unreachable!()
    };
    provider.kernel_eligibility.functions.clear();
    assert!(load_sexp(&crate::encode_sexp(&invalid).unwrap()).is_err());
    let ProviderCarriageEntryWire::Unit(provider) =
        artifact.provider_units.get_mut("provider").unwrap()
    else {
        unreachable!()
    };
    provider.radix_lanes.push(crate::RadixLaneEntryWire {
        def_id: radix_types::DefId(u32::MAX - 1),
        lane: crate::RadixLaneWire::Air,
        backward: None,
    });
    assert!(load_sexp(&crate::encode_sexp(&artifact).unwrap()).is_err());
}

#[test]
fn lean_consumer_fixture_tables_load() {
    let fixture = include_str!("../tests/lean-consumer/unit.fhir");
    let old_header = format!(
        "(header {} {})",
        crate::SCHEMA_VERSION,
        crate::wire_shape_hash()
    );
    let old_fixture = fixture.replace(&old_header, "(header 161 2274128918431553436)");
    assert_ne!(old_fixture, fixture);
    assert!(
        load_sexp(&old_fixture).is_err(),
        "schema-161 header must stay rejected"
    );
    let unit = load_sexp(fixture).expect("load lean consumer fixture");
    assert_eq!(unit.artifact.hir.items.len(), 1);
    let radix_hir::HirItemKind::Import(import) = &unit.artifact.hir.items[0].kind else {
        panic!("expected console import");
    };
    assert_eq!(unit.interner.resolve(import.path), "norma:console");
    assert_eq!(import.items.len(), 1);
    assert_eq!(unit.interner.resolve(import.items[0].name), "console");
    let entry = unit.artifact.hir.entry.as_ref().expect("entry");
    assert_eq!(entry.statements.len(), 1);
    assert_eq!(entry.statements[0].id.0, 5);
    let radix_hir::HirStatementKind::Expr(expr) = &entry.statements[0].kind else {
        panic!("expected expression statement");
    };
    assert_eq!(expr.id.0, 4);
    assert_eq!(expr.ty.unwrap().0, 5);
    let radix_hir::HirExpressionKind::SinkInto { sink, item } = &expr.kind else {
        panic!("expected sink expression");
    };
    assert_eq!(sink.id.0, 2);
    assert_eq!(sink.ty, None);
    let radix_hir::HirExpressionKind::Field(base, field) = &sink.kind else {
        panic!("expected sink field");
    };
    assert_eq!(base.id.0, 1);
    assert_eq!(base.ty, None);
    assert_eq!(unit.interner.resolve(*field), "out");
    assert!(
        matches!(base.kind, radix_hir::HirExpressionKind::Path(id) if id == import.items[0].def_id)
    );
    assert_eq!(item.id.0, 3);
    assert_eq!(item.ty.unwrap().0, 0);
    let radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::String(text)) = &item.kind
    else {
        panic!("expected string item");
    };
    assert_eq!(unit.interner.resolve(*text), "Salve, Munde!");
    assert!(unit.artifact.hir.entry_annotations.is_empty());
    assert!(unit.artifact.hir.entry_args_name.is_none());
    assert!(!unit.artifact.hir.entry_is_async);
    assert!(unit.provider_units.is_empty());
    assert_eq!(
        unit.interner.resolve(radix_lexer::Symbol(0)),
        "Salve, Munde!"
    );
    use radix_types::{Primitive, Type, TypeId};
    let expected = [
        Primitive::String,
        Primitive::Int,
        Primitive::Float,
        Primitive::Bool,
        Primitive::None,
        Primitive::Void,
        Primitive::Never,
        Primitive::Unknown,
        Primitive::Bytes,
        Primitive::Regex,
        Primitive::Match,
        Primitive::Json,
        Primitive::Value,
        Primitive::Ascii,
        Primitive::Char,
        Primitive::Instant,
        Primitive::Signed,
        Primitive::Unsigned,
        Primitive::Decimal,
    ];
    assert_eq!(unit.types.types().len(), expected.len());
    for (index, primitive) in expected.into_iter().enumerate() {
        assert_eq!(
            unit.types.get(TypeId(index as u32)),
            &Type::Primitive(primitive)
        );
    }
    // The loader requires the alias definition to have a registered site.
    let aliased = fixture
        .replace(
            "(primitive decimal)",
            "(primitive decimal) (alias (def user 0) 1)",
        )
        .replace(
            "(libraries (bindings) (items) (exports) (reexports))",
            "(libraries (bindings) (items) (exports (export (def user 0) (names \"alias\" \"aliud\"))) (reexports))",
        );
    let aliased_unit = load_sexp(&aliased).expect("load aliased fixture");
    assert_eq!(aliased_unit.types.types().len(), 20);
    assert!(
        matches!(aliased_unit.types.get(TypeId(19)), Type::Alias(_, target) if *target == TypeId(1))
    );
}

#[test]
fn generated_provider_fixture_has_isolated_arenas() {
    let text = include_str!("../../../corpus/norma/hir/envelope/provider.fhir");
    let unit = load_sexp(text).expect("load compiler-generated provider fixture");
    assert!(unit.artifact.hir.entry.is_some());
    assert!(unit.artifact.hir.entry_args_name.is_none());
    assert!(!unit.artifact.hir.entry_is_async);
    let radix_hir::HirItemKind::Import(import) = &unit.artifact.hir.items[0].kind else {
        panic!("root import")
    };
    assert_eq!(unit.interner.resolve(import.path), "./provider");
    let radix_hir::HirItemKind::Function(function) = &unit.artifact.hir.items[1].kind else {
        panic!("root function")
    };
    assert_eq!(unit.interner.resolve(function.name), "main_value");
    assert_eq!(function.params[0].ty.0, 1);
    assert_eq!(function.ret_ty.unwrap().0, 1);
    let LoadedProviderEntry::Unit(provider) = &unit.provider_units["./provider"] else {
        panic!("provider")
    };
    assert!(provider.artifact.hir.entry.is_none());
    let item = &provider.artifact.hir.items[0];
    let radix_hir::HirItemKind::Function(function) = &item.kind else {
        panic!("provider function")
    };
    assert_eq!(provider.interner.resolve(function.name), "twice");
    assert_eq!(function.params[0].ty.0, 1);
    assert_eq!(function.ret_ty.unwrap().0, 1);
    assert_eq!(import.items[0].def_id, item.def_id);
}

#[test]
fn generated_provider_scalar_body_order() {
    use radix_hir::{HirBinOp, HirExpressionKind as E, HirLiteral, HirStatementKind as S};
    let unit = load_sexp(include_str!(
        "../../../corpus/norma/hir/envelope/provider.fhir"
    ))
    .expect("load generated provider");
    let LoadedProviderEntry::Unit(provider) = &unit.provider_units["./provider"] else {
        panic!("provider")
    };
    let radix_hir::HirItemKind::Function(function) = &provider.artifact.hir.items[0].kind else {
        panic!("function")
    };
    let body = function.body.as_ref().expect("body");
    let S::Return(Some(conversion)) = &body.statements[0].kind else {
        panic!("return")
    };
    assert_eq!(conversion.ty.unwrap().0, 1);
    let E::Conversion { source, .. } = &conversion.kind else {
        panic!("conversion")
    };
    assert_eq!(source.ty.unwrap().0, 34);
    let E::Binary(HirBinOp::Mul, left, right) = &source.kind else {
        panic!("multiply")
    };
    let E::Path(definition) = left.kind else {
        panic!("parameter")
    };
    assert_eq!(definition, function.params[0].def_id);
    assert!(matches!(right.kind, E::Literal(HirLiteral::Int(2))));
}

#[test]
fn generated_provider_scalar_call_order() {
    use radix_hir::{HirExpressionKind as E, HirLiteral, HirStatementKind as S};
    let unit = load_sexp(include_str!(
        "../../../corpus/norma/hir/envelope/provider.fhir"
    ))
    .expect("load generated provider");
    let entry = unit.artifact.hir.entry.as_ref().expect("entry");
    let S::Expr(outer) = &entry.statements[0].kind else {
        panic!("expression statement")
    };
    let E::MethodCall(_, _, _, outer_args, _) = &outer.kind else {
        panic!("method call")
    };
    let call = &outer_args[0].expr;
    assert_eq!(call.ty.unwrap().0, 1);
    let E::Call(callee, _, args, _) = &call.kind else {
        panic!("call")
    };
    let E::Path(definition) = callee.kind else {
        panic!("callee")
    };
    assert_eq!(definition, unit.artifact.hir.items[1].def_id);
    assert_eq!(args.len(), 1);
    assert!(matches!(args[0].expr.kind, E::Literal(HirLiteral::Int(2))));
}

#[test]
fn generated_provider_spelled_integer_call_argument() {
    use radix_hir::{HirExpressionKind as E, HirLiteral, HirStatementKind as S};
    let fixture = include_str!("../../../corpus/norma/hir/envelope/provider.fhir");
    let text = fixture
        .replacen("\"import\"", "\"import\" \"0x2\"", 1)
        .replacen("(literal (int 2))", "(literal (int-text 2 \"0x2\"))", 1);
    assert_ne!(text, fixture);
    let unit = load_sexp(&text).expect("load spelled integer");
    let S::Expr(outer) = &unit.artifact.hir.entry.as_ref().unwrap().statements[0].kind else {
        panic!("expression statement")
    };
    let E::MethodCall(_, _, _, outer_args, _) = &outer.kind else {
        panic!("method call")
    };
    let E::Call(_, _, args, _) = &outer_args[0].expr.kind else {
        panic!("call")
    };
    let E::Literal(HirLiteral::IntText { value, text }) = args[0].expr.kind else {
        panic!("spelled integer")
    };
    assert_eq!(value, 2);
    assert_eq!(unit.interner.resolve(text), "0x2");
    assert_eq!(args[0].expr.ty.unwrap().0, 1);
}
