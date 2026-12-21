use super::*;

#[cfg(unix)]
#[test]
fn plugin_mir_rational_requires_explicit_opt_in_before_spawn() {
    use radix_mir::{
        MirBlock, MirBlockId, MirConstant, MirFunction, MirFunctionId, MirOperand, MirProgram,
        MirTerminator, MirTerminatorKind, MirType, MirValidationContext,
    };
    let mut types = radix_types::TypeTable::new();
    let rational = types.rational();
    let context = MirValidationContext::new(&types);
    let program = MirProgram {
        functions: vec![MirFunction {
            id: MirFunctionId(0),
            source: None,
            name: None,
            params: vec![],
            locals: vec![],
            temps: vec![],
            blocks: vec![MirBlock {
                id: MirBlockId(0),
                statements: vec![],
                terminator: MirTerminator {
                    kind: MirTerminatorKind::Return(Some(MirOperand::Constant(
                        MirConstant::Rational {
                            numerator: "1".into(),
                            denominator: "2".into(),
                        },
                    ))),
                    span: Default::default(),
                },
                span: Default::default(),
            }],
            return_ty: MirType::semantic(rational),
            error_ty: None,
            is_async: false,
            is_generator: false,
            is_arena: false,
            shader_stage: None,
            span: Default::default(),
        }],
    };
    let empty_types = radix_types::TypeTable::new();
    let mut layout_context = MirValidationContext::new(&empty_types);
    layout_context
        .layouts
        .insert_layout(radix_mir::MirLayoutKind::Scalar(
            radix_mir::MirScalarLayout::Rational,
        ));
    let layout_only = radix_mir::sexp::serde_codec::encode_arena_document(
        &MirProgram::default(),
        &layout_context,
    )
    .unwrap();
    let legacy = radix_mir::sexp::serde_codec::encode_document(&program).unwrap();
    let arena = radix_mir::sexp::serde_codec::encode_arena_document(&program, &context).unwrap();
    let mut types_only_context = MirValidationContext::new(&types);
    types_only_context.layouts = radix_mir::MirLayoutTable::from_types(&empty_types);
    let arena_only = radix_mir::sexp::serde_codec::encode_arena_document(
        &MirProgram::default(),
        &types_only_context,
    )
    .unwrap();
    for (schema, text) in [
        (MIR_SCHEMA, legacy),
        (PACKAGE_MIR_SCHEMA, arena),
        (PACKAGE_MIR_SCHEMA, arena_only),
        (PACKAGE_MIR_SCHEMA, layout_only),
    ] {
        if schema == PACKAGE_MIR_SCHEMA {
            radix_mir::sexp::serde_codec::decode_self_contained(&text).unwrap();
        } else {
            assert!(radix_mir::sexp::serde_codec::decode_self_contained(&text).is_err());
            radix_mir::sexp::serde_codec::decode_document(&text).unwrap();
        }
        let document = format!("+++ sexp mir\n{text}\n");
        let prepare = |tier: Tier, _: &TierInput<'_>| {
            assert_eq!(tier, Tier::Mir);
            Ok(document.clone())
        };
        let dir = tempfile::tempdir().unwrap();
        let tiers = format!(r#"{{"tier":"mir","schema_version":{schema}}}"#);
        let error = run_mock_emit(
            dir.path(),
            "rationaltest",
            &caps_json("rationaltest", &tiers, ""),
            &prepare,
            None,
        )
        .unwrap_err();
        assert!(error.contains("rational"), "{error}");
        assert!(!dir.path().join("received.fab").exists());
        assert!(!dir.path().join("out.txt").exists());
        let received = run_mock_emit(
            dir.path(),
            "rationaltest",
            &caps_json("rationaltest", &tiers, r#", "supports_rational":true"#),
            &prepare,
            None,
        )
        .unwrap();
        assert!(received.contains(&text));
    }
}

#[cfg(unix)]
#[test]
fn legacy_mir_preflight_checks_companion_type_arena() {
    let legacy =
        radix_mir::sexp::serde_codec::encode_document(&radix_mir::MirProgram::default()).unwrap();
    let mut types = radix_types::TypeTable::new();
    types.rational();
    let context = radix_mir::MirValidationContext::new(&types);
    let arena = radix_mir::sexp::serde_codec::encode_arena_document(
        &radix_mir::MirProgram::default(),
        &context,
    )
    .unwrap();
    let prepare = |_: Tier, input: &TierInput<'_>| {
        let text = if input.mir_arena { &arena } else { &legacy };
        Ok(format!("+++ sexp mir\n{text}\n"))
    };
    let dir = tempfile::tempdir().unwrap();
    let tiers = format!(r#"{{"tier":"mir","schema_version":{MIR_SCHEMA}}}"#);
    let error = run_mock_emit(
        dir.path(),
        "legacyguard",
        &caps_json("legacyguard", &tiers, ""),
        &prepare,
        None,
    )
    .unwrap_err();
    assert!(error.contains("rational"), "{error}");
    assert!(!dir.path().join("received.fab").exists());
    assert!(!dir.path().join("out.txt").exists());
    let accepted = run_mock_emit(
        dir.path(),
        "legacyguard",
        &caps_json("legacyguard", &tiers, r#", "supports_rational":true"#),
        &prepare,
        None,
    )
    .unwrap();
    assert!(accepted.contains(&legacy));

    let empty = radix_types::TypeTable::new();
    let clean_arena = radix_mir::sexp::serde_codec::encode_arena_document(
        &radix_mir::MirProgram::default(),
        &radix_mir::MirValidationContext::new(&empty),
    )
    .unwrap();
    let clean_prepare = |_: Tier, input: &TierInput<'_>| {
        let text = if input.mir_arena {
            &clean_arena
        } else {
            &legacy
        };
        Ok(format!("+++ sexp mir\n{text}\n"))
    };
    let dir = tempfile::tempdir().unwrap();
    let accepted = run_mock_emit(
        dir.path(),
        "legacyguard",
        &caps_json("legacyguard", &tiers, ""),
        &clean_prepare,
        None,
    )
    .unwrap();
    assert!(accepted.contains(&legacy));
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn hir_artifact_rational_check_matches_text_decode_without_decoding_text() {
    use radix_hir::{HirBlock, HirExpression, HirExpressionKind, HirId, HirItemKind};
    use radix_hir_fhir::{
        ProviderCarriageEntryWire, ProviderUnitWire, SCHEMA_VERSION, wire_shape_hash,
    };
    use radix_lexer::Span;
    use radix_types::{DefId, TypeTable, USER_DEF_ID_BASE};

    let source = "+++\nlocale = \"en\"\n+++\n\nfn example() → i32 { return 1 }\n";
    let config = radix::module::driver::Config::default().with_dev_locale_root();
    let session = radix::module::driver::Session::new(config.clone());
    let analysis =
        radix::module::driver::analyze_source(&session, "fixture.fab", source, Default::default())
            .unwrap();

    // 1. Clean prepared artifact passes with zero text decodes and one typed validation.
    let clean = radix::services::prepare_portable_hir_package_document(
        "fixture.fab",
        &analysis,
        &config,
        false,
    )
    .unwrap();
    let (direct_ok, direct_counts) = phase_counts::capture("emit", "mock", || {
        reject_hir_artifact_rational(&clean.artifact, "mock")
    });
    assert!(direct_ok.is_ok());
    assert_eq!(direct_counts.decodes.hir_document_decodes, 0);
    assert_eq!(direct_counts.decodes.hir_artifact_validations, 1);
    assert_eq!(direct_counts.decodes.rational_type_table_decodes, 1);

    // 2. Root module containing rational matches text-decode rejection identically.
    let mut root_rat_analysis = analysis.clone();
    root_rat_analysis.types.rational();
    let root_rat = radix::services::prepare_portable_hir_package_document(
        "fixture.fab",
        &root_rat_analysis,
        &config,
        false,
    )
    .unwrap();
    let (direct_err, direct_counts) = phase_counts::capture("emit", "mock", || {
        reject_hir_artifact_rational(&root_rat.artifact, "mock")
    });
    let (text_err, text_counts) = phase_counts::capture("emit", "mock", || {
        reject_document_rational(Tier::Hir, &root_rat.text, "mock")
    });
    let direct_err = direct_err.unwrap_err();
    let text_err = text_err.unwrap_err();
    assert_eq!(direct_err.status, text_err.status);
    let direct_text = direct_err.to_string();
    assert_eq!(direct_text, text_err.to_string());
    assert!(direct_text.contains("rational"));
    assert_eq!(direct_counts.decodes.hir_document_decodes, 0);
    assert_eq!(direct_counts.decodes.hir_artifact_validations, 1);
    assert_eq!(text_counts.decodes.hir_document_decodes, 1);
    assert_eq!(text_counts.decodes.hir_artifact_validations, 0);

    // 3. Retained nested library provider containing rational is rejected identically.
    let mut rat_types = TypeTable::from_snapshot(clean.artifact.types.clone()).unwrap();
    rat_types.rational();
    let make_provider = |types: radix_types::TypeTableSnapshot| {
        let base = clean.artifact.clone();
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
            nested: Default::default(),
            local_constant_facts: base.local_constant_facts,
        }))
    };
    let nested_provider = make_provider(rat_types.snapshot());
    let mut outer_provider = make_provider(clean.artifact.types.clone());
    if let ProviderCarriageEntryWire::Unit(unit) = &mut outer_provider {
        unit.nested
            .insert("norma:nested_rat".to_owned(), nested_provider);
    }
    let mut with_nested_rat = clean.artifact.clone();
    with_nested_rat
        .provider_units
        .insert("norma:outer".to_owned(), outer_provider);
    let with_nested_rat_text = format!(
        "+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n{}\n",
        radix_hir_fhir::encode_sexp(&with_nested_rat).unwrap()
    );
    let (direct_err, direct_counts) = phase_counts::capture("emit", "mock", || {
        reject_hir_artifact_rational(&with_nested_rat, "mock")
    });
    let text_err = reject_document_rational(Tier::Hir, &with_nested_rat_text, "mock").unwrap_err();
    let direct_err = direct_err.unwrap_err();
    assert_eq!(direct_err.status, text_err.status);
    let direct_text = direct_err.to_string();
    assert_eq!(direct_text, text_err.to_string());
    assert!(direct_text.contains("rational"));
    assert_eq!(direct_counts.decodes.hir_document_decodes, 0);
    assert_eq!(direct_counts.decodes.hir_artifact_validations, 1);
    assert_eq!(direct_counts.decodes.rational_type_table_decodes, 3);

    // 4. Injected malformed references (dangling DefId, bad schema, bad wire shape) match text decode.
    let mut bad_def = clean.artifact.clone();
    if let HirItemKind::Function(func) = &mut bad_def.hir.items[0].kind {
        func.body = Some(HirBlock::simple(
            Vec::new(),
            Some(Box::new(HirExpression {
                id: HirId(999),
                kind: HirExpressionKind::Path(DefId(USER_DEF_ID_BASE + 999)),
                ty: None,
                span: Span::default(),
            })),
            Span::default(),
        ));
    }
    let mut bad_schema = clean.artifact.clone();
    bad_schema.schema_version = SCHEMA_VERSION + 1;
    let mut bad_shape = clean.artifact.clone();
    bad_shape.shape_hash = wire_shape_hash().wrapping_add(1);
    for malformed in [bad_def, bad_schema, bad_shape] {
        let text = format!(
            "+++ toml\nlocale = \"en\"\n\n+++ sexp hir\n{}\n",
            radix_hir_fhir::encode_sexp(&malformed).unwrap()
        );
        let (direct_err, direct_counts) = phase_counts::capture("emit", "mock", || {
            reject_hir_artifact_rational(&malformed, "mock")
        });
        let text_err = reject_document_rational(Tier::Hir, &text, "mock").unwrap_err();
        let direct_err = direct_err.unwrap_err();
        assert_eq!(direct_err.status, text_err.status);
        assert_eq!(direct_err.to_string(), text_err.to_string());
        assert_eq!(direct_counts.decodes.hir_document_decodes, 0);
        assert_eq!(direct_counts.decodes.hir_artifact_validations, 1);

        // Text-decode fallback path must still reject before plugin execution.
        let dir = tempfile::tempdir().unwrap();
        let tiers = schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#);
        let prepare = |_: Tier, _: &TierInput<'_>| Ok(text.clone());
        let (plugin_err, plugin_counts) = phase_counts::capture("emit", "guardtest", || {
            run_mock_emit(
                dir.path(),
                "guardtest",
                &caps_json("guardtest", &tiers, ""),
                &prepare,
                None,
            )
        });
        let plugin_err = plugin_err.unwrap_err();
        assert!(plugin_err.contains("invalid HIR document"), "{plugin_err}");
        assert!(!dir.path().join("received.fab").exists());
        assert!(!dir.path().join("out.txt").exists());
        assert_eq!(plugin_counts.decodes.hir_document_decodes, 1);
        assert_eq!(plugin_counts.decodes.hir_artifact_validations, 0);
        assert_eq!(plugin_counts.plugin.launches, 0);
    }
}

#[cfg(all(unix, feature = "hir-fhir"))]
#[test]
fn single_input_text_fallback_retains_hir_document_decode_count() {
    let source = "+++\nlocale = \"en\"\n+++\n\nfn example() → i32 { return 1 }\n";
    let config = radix::module::driver::Config::default().with_dev_locale_root();
    let session = radix::module::driver::Session::new(config.clone());
    let analysis =
        radix::module::driver::analyze_source(&session, "fixture.fab", source, Default::default())
            .unwrap();
    let document = radix::services::encode_portable_hir_package_document(
        "fixture.fab",
        &analysis,
        &config,
        false,
    )
    .unwrap();
    let prepare = |_: Tier, _: &TierInput<'_>| Ok(document.clone());
    let dir = tempfile::tempdir().unwrap();
    let tiers = schema_fixture(r#"{"tier":"hir","schema_version":HIR_SCHEMA_FIXTURE}"#);
    let (result, counts) = phase_counts::capture("emit", "fallbacktest", || {
        run_mock_emit(
            dir.path(),
            "fallbacktest",
            &caps_json("fallbacktest", &tiers, ""),
            &prepare,
            None,
        )
    });
    assert!(result.is_ok());
    assert_eq!(counts.decodes.hir_document_decodes, 1);
    assert_eq!(counts.decodes.hir_artifact_validations, 0);
    assert_eq!(counts.decodes.rational_type_table_decodes, 1);
}
