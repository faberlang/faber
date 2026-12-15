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
