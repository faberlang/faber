use super::*;
use crate::test_support::stub_artifact;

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
    function.body = Some(radix_hir::HirBlock {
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
        tensor_edge_policies: artifact.tensor_edge_policies.clone(),
        shape_obligations: artifact.shape_obligations.clone(),
        radix_lanes: vec![crate::RadixLaneEntryWire {
            def_id: id,
            lane: crate::RadixLaneWire::Air,
            backward: None,
        }],
        kernel_eligibility: artifact.kernel_eligibility.clone(),
        nested,
    };
    // Reconstruct the schema-146 provider's positional layout, without lane,
    // eligibility, or conversion policy facts, and check the version gate.
    let mut old = artifact.clone();
    old.schema_version = 146;
    let current_provider = postcard::to_allocvec(&provider).unwrap();
    let legacy_provider = postcard::to_allocvec(&(
        &provider.hir,
        &provider.types,
        &provider.authored_wide_int,
        &provider.resolved_generic_calls,
        &provider.interner,
        &provider.resolver,
        &provider.tensor_edge_policies,
        &provider.shape_obligations,
        &provider.nested,
    ))
    .unwrap();
    old.provider_units.insert(
        "provider".to_owned(),
        ProviderCarriageEntryWire::Unit(Box::new(provider)),
    );
    let mut legacy_bytes = crate::encode(&old).unwrap();
    let positions: Vec<_> = legacy_bytes
        .windows(current_provider.len())
        .enumerate()
        .filter_map(|(i, bytes)| (bytes == current_provider).then_some(i))
        .collect();
    assert_eq!(positions.len(), 1);
    let start = positions[0];
    legacy_bytes.splice(start..start + current_provider.len(), legacy_provider);
    assert!(matches!(
        crate::decode(&legacy_bytes),
        Err(crate::HirArtifactError::UnsupportedSchemaVersion {
            found: 146,
            expected: crate::SCHEMA_VERSION
        })
    ));

    let text = crate::encode_sexp(&old).unwrap();
    let mut sexp = crate::sexp::parse_text(&text).unwrap();
    fn remove_provider_facts(value: &mut handroll::sexp::Sexp) -> usize {
        use handroll::sexp::Sexp;
        let Sexp::List(items) = value else { return 0 };
        if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "unit") {
            assert_eq!(items.len(), 12);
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
    let bytes = crate::encode(&artifact).expect("encode");
    let text = crate::encode_sexp(&artifact).expect("encode sexp");
    for loaded in [
        load(&bytes).expect("load bytes"),
        load_sexp(&text).expect("load text"),
        load_sexp(&format!("+++ sexp hir\r\n{text}")).expect("load section"),
        reconstruct(
            crate::msgpack::decode_msgpack(&crate::msgpack::encode_msgpack(&artifact).unwrap())
                .expect("decode MessagePack"),
        )
        .expect("load MessagePack"),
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
        tensor_edge_policies: artifact.tensor_edge_policies.clone(),
        shape_obligations: artifact.shape_obligations.clone(),
        radix_lanes: artifact.radix_lanes.clone(),
        kernel_eligibility: artifact.kernel_eligibility.clone(),
        nested: BTreeMap::new(),
    };
    artifact.provider_units.insert(
        "provider".into(),
        ProviderCarriageEntryWire::Unit(Box::new(provider)),
    );
    let bytes = crate::encode(&artifact).unwrap();
    assert!(load(&bytes).is_err());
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
        tensor_edge_policies: artifact.tensor_edge_policies.clone(),
        shape_obligations: artifact.shape_obligations.clone(),
        radix_lanes: vec![],
        kernel_eligibility: artifact.kernel_eligibility.clone(),
        nested: BTreeMap::new(),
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
    assert!(load(&crate::encode(&invalid).unwrap()).is_err());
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
    assert!(load(&crate::encode(&artifact).unwrap()).is_err());
}
