//! Field maps: staged heads, typed unrolling of supported single-source maps,
//! and per-field refusals. Assertions read the analyzed HIR and structured
//! diagnostics; they never assert rendered prose.
use radix_diagnostics::DiagnosticId;
use radix_hir::visit::{HirVisitor, walk_expr};
use radix_hir::{HirExpression, HirExpressionKind, HirFieldStep, HirModule};
use radix_types::{Type, TypeId};

/// One map's step spellings, in the producer's order, with the purity flag of
/// each checked step body.
fn map_steps(result: &crate::test_support::AnalyzedFixture) -> Vec<Vec<String>> {
    struct Maps<'a> {
        interner: &'a radix_lexer::Interner,
        found: Vec<Vec<String>>,
    }
    impl HirVisitor for Maps<'_> {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::MapFields { steps, .. } = &expr.kind {
                self.found.push(
                    steps
                        .iter()
                        .map(|step| self.interner.resolve(step.name).to_owned())
                        .collect(),
                );
            }
            walk_expr(self, expr);
        }
    }
    let hir: &HirModule = result.result.hir.as_ref().expect("hir");
    let mut maps = Maps {
        interner: &result.interner,
        found: Vec::new(),
    };
    maps.visit_program(hir);
    maps.found
}

/// Find the one `MapFields` expression in the analyzed tree.
fn find_map(result: &crate::test_support::AnalyzedFixture) -> Option<HirExpression> {
    struct Find {
        found: Option<HirExpression>,
    }
    impl HirVisitor for Find {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if let HirExpressionKind::MapFields { .. } = &expr.kind {
                // HIR nodes are plain data; a shallow clone keeps the node's
                // own type id without retaining a borrow of the arena.
                self.found = Some(expr.clone());
            }
            walk_expr(self, expr);
        }
    }
    let hir: &HirModule = result.result.hir.as_ref().expect("hir");
    let mut find = Find { found: None };
    find.visit_program(hir);
    find.found
}

fn find_id(result: &crate::test_support::AnalyzedFixture, expected: DiagnosticId) -> bool {
    result
        .result
        .diagnostics
        .iter()
        .any(|e| e.is_error() && e.diagnostic_id == Some(expected))
}

fn record_field_count(types: &radix_types::TypeTable, ty: Option<TypeId>) -> Option<usize> {
    let ty = ty?;
    match types.get(ty) {
        Type::Record(fields) => Some(fields.len()),
        _ => None,
    }
}

#[test]
fn single_source_identity_map_unrolls_checked_steps() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio copia(ratio<nomen: textus, aetas: signatus> r) → ratio<nomen: textus, aetas: signatus> {
    redde mapa ex r sit x { redde x }
}
"#,
    );
    assert!(
        result.is_ok(),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
    // One checked step per field, in the producer's deterministic order.
    assert_eq!(
        map_steps(&result),
        vec![vec!["aetas".to_owned(), "nomen".to_owned()]],
        "record order is sorted by spelling"
    );
    let map = find_map(&result).expect("MapFields node");
    // The result keeps the source's own record type.
    assert_eq!(
        record_field_count(&result.result.types, map.ty),
        Some(2),
        "map result type is the source record"
    );
    let HirExpressionKind::MapFields {
        source,
        binder_name,
        authored_body,
        steps,
        ..
    } = &map.kind
    else {
        unreachable!("checked above");
    };
    assert_eq!(map.ty, source.ty, "map preserves its source type");
    // The authored head and body survive beside the checked steps.
    assert_eq!(result.interner.resolve(*binder_name), "x");
    assert!(
        authored_body
            .statements
            .iter()
            .any(|stmt| matches!(stmt.kind, radix_hir::HirStatementKind::Return(Some(_)))),
        "authored body keeps its `redde x`"
    );
    assert_eq!(steps.len(), 2);
    for step in steps {
        let HirFieldStep { body, .. } = step;
        // Every checked step clone is marked pure, so impure bodies refuse.
        assert!(body.discipline.pure, "step body is pure");
    }
}

#[test]
fn map_body_returning_the_wrong_type_is_refused_by_name() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio f(ratio<aetas: signatus, nomen: textus> r) → ratio<aetas: signatus, nomen: textus> {
    redde mapa ex r sit x { redde "textus" }
}
"#,
    );
    assert!(
        find_id(&result, DiagnosticId::MapFieldsReturnTypeMismatch),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
    let mismatches: Vec<_> = result
        .result
        .diagnostics
        .iter()
        .filter(|e| e.diagnostic_id == Some(DiagnosticId::MapFieldsReturnTypeMismatch))
        .collect();
    assert_eq!(mismatches.len(), 1, "{:?}", result.result.diagnostics);
    assert!(
        mismatches[0]
            .args
            .iter()
            .any(|arg| arg.name == "field" && arg.value == "aetas")
    );
}

#[test]
fn impure_map_body_is_refused_by_name() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio f(ratio<aetas: signatus> r) → ratio<aetas: signatus> {
    redde mapa ex r sit x {
        nota x
        redde x
    }
}
"#,
    );
    assert!(
        find_id(&result, DiagnosticId::PureHostEffectForbidden),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn non_record_source_is_refused_by_name() {
    let result = crate::test_support::analyze_source_la(
        "functio f(signatus r) → signatus { redde mapa ex r sit x { redde x } }",
    );
    assert!(
        find_id(&result, DiagnosticId::ForLoopCampiRequiresRecordOrClass),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn param_source_is_refused_by_name() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio f<T>(T r) → signatus { redde mapa ex r sit x { redde x } }
"#,
    );
    assert!(
        find_id(&result, DiagnosticId::ForLoopCampiStructureUnresolved),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn map_resolution_checks_sources_and_result_type_before_lowering() {
    for (source, expected) in [
        (
            "functio f(signatus r) → signatus { redde mapa ex missing sit x { redde x } }",
            DiagnosticId::UnknownIdentifier,
        ),
        (
            "functio f(signatus r) → signatus { redde mapa ex r sit x → Missing { redde x } }",
            DiagnosticId::UnknownType,
        ),
    ] {
        let fixture = crate::test_support::analyze_source_la(source);
        assert!(!fixture.result.diagnostics.is_empty(), "{source}");
        assert!(
            fixture
                .result
                .diagnostics
                .iter()
                .any(|e| e.diagnostic_id == Some(expected)),
            "{:?}",
            fixture.result.diagnostics
        );
    }
    let fixture = crate::test_support::analyze_source_la(
        "functio f(signatus a, signatus b) → signatus { redde mapa ex a et b apud [i] sit x et y → signatus { redde x + y + i } }",
    );
    assert!(
        fixture
            .result
            .diagnostics
            .iter()
            .any(|e| e.diagnostic_id == Some(DiagnosticId::ForLoopCampiRequiresRecordOrClass)),
        "{:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn map_unsupported_head_shapes_are_named() {
    for (source, expected) in [
        (
            "functio f(ratio<n: signatus> a, ratio<n: signatus> b) → signatus { redde mapa ex a et b sit x { redde x } }",
            DiagnosticId::MapFieldsRequiresSingleBinder,
        ),
        (
            "functio f(ratio<n: signatus> a) → signatus { redde mapa ex a { redde a } }",
            DiagnosticId::MapFieldsRequiresSingleBinder,
        ),
        (
            "functio f(ratio<n: signatus> a) → signatus { redde mapa ex a sit x et y { redde x } }",
            DiagnosticId::MapFieldsRequiresSingleBinder,
        ),
        (
            "functio f(ratio<n: signatus> a) → signatus { redde mapa ex a apud [i, j] sit x { redde x } }",
            DiagnosticId::MapFieldsCoordinatesUnsupported,
        ),
    ] {
        let fixture = crate::test_support::analyze_source_la(source);
        assert_eq!(
            fixture
                .result
                .diagnostics
                .iter()
                .filter_map(|e| e.diagnostic_id)
                .collect::<Vec<_>>(),
            [expected],
            "{source}: {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn map_term_stop_cannot_escape_to_an_enclosing_reduction() {
    for source in [
        "functio f(ratio<n: signatus> a) → signatus { redde mapa ex a sit x { siste } }",
        "functio f(ratio<n: signatus> a) → signatus { redde reducta ex [1] fer 0 ut total sit item { redde mapa ex a sit x { siste } } }",
    ] {
        let fixture = crate::test_support::analyze_source_la(source);
        assert_eq!(
            fixture
                .result
                .diagnostics
                .iter()
                .filter_map(|e| e.diagnostic_id)
                .collect::<Vec<_>>(),
            [DiagnosticId::ReductionStopInClosure],
            "{source}: {:?}",
            fixture.result.diagnostics
        );
    }
}

#[test]
fn nested_carried_reduction_in_a_map_term_body_owns_its_stop() {
    let source = "functio f(ratio<n: signatus> a) → ratio<n: signatus> { redde mapa ex a sit x { redde reducta ex [1] fer 0 ut total sit item { siste } } }";
    let fixture = crate::test_support::analyze_source_la(source);
    assert!(fixture.is_ok(), "{:?}", fixture.result.diagnostics);
}

#[test]
fn nested_carried_reduction_value_is_not_a_map_return() {
    let result = crate::test_support::analyze_source_la(
        "functio f(ratio<n: signatus> a) → ratio<n: signatus> { redde mapa ex a sit x { redde reducta ex [1] fer 0 ut total sit item { redde total + item } } }",
    );
    assert!(result.is_ok(), "{:?}", result.result.diagnostics);
}

#[test]
fn nested_reduction_return_is_not_a_map_return() {
    let result = crate::test_support::analyze_source_la(
        "functio f(ratio<n: signatus> a) → ratio<n: signatus> { redde mapa ex a sit x { redde reducta via summa usque 1 sit item { redde item } } }",
    );
    assert!(result.is_ok(), "{:?}", result.result.diagnostics);
}

#[test]
fn nested_carried_reduction_with_multiple_heads_checks_inner_source() {
    let prefix = "functio impura() → signatus { nota 1 redde 1 }";
    let pure = crate::test_support::analyze_source_la(&format!(
        "{prefix} functio f(ratio<n: signatus> a) → ratio<n: signatus> {{ redde mapa ex a sit x {{ redde reducta ex [[1]], ex row fer 0 ut total sit row, item {{ redde total + item }} }} }}"
    ));
    assert!(pure.is_ok(), "{:?}", pure.result.diagnostics);
    let impure = crate::test_support::analyze_source_la(&format!(
        "{prefix} functio f(ratio<n: signatus> a) → ratio<n: signatus> {{ redde mapa ex a sit x {{ redde reducta ex [[1]], ex [impura()] fer 0 ut total sit row, item {{ redde total + item }} }} }}"
    ));
    assert!(
        find_id(&impure, DiagnosticId::PureImpureCallForbidden),
        "{:?}",
        impure.result.diagnostics
    );
}

#[test]
fn nested_carried_head_does_not_admit_a_nested_map() {
    let result = crate::test_support::analyze_source_la(
        "functio f(ratio<n: signatus> a) → ratio<n: signatus> { redde mapa ex a sit x { redde reducta ex [[1]], ex [mapa ex a sit y { redde y }] fer 0 ut total sit row, item { redde total } } }",
    );
    assert!(
        find_id(&result, DiagnosticId::ReductionBodyEffect),
        "{:?}",
        result.result.diagnostics
    );
}

#[test]
fn nested_carried_reduction_owns_its_closure_returns() {
    let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let result = crate::test_support::analyze_source_with_config(
        "fn f(record<n: signed> a) → record<n: signed> { return map from a let x { return reduce from [1] carry 0 as total let item { let (signed) pure → signed bump ← fn (signed v) pure → signed { return v + 1 } return bump(total) } } }",
        config,
    );
    assert!(result.is_ok(), "{:?}", result.result.diagnostics);
}

#[test]
fn nested_reduction_in_map_still_checks_purity() {
    let result = crate::test_support::analyze_source_la(
        "functio impura() → signatus { nota 1 redde 1 } functio f(ratio<n: signatus> a) → ratio<n: signatus> { redde mapa ex a sit x { redde reducta ex [impura()] fer 0 ut total sit item { siste } } }",
    );
    assert!(
        find_id(&result, DiagnosticId::PureImpureCallForbidden),
        "{:?}",
        result.result.diagnostics
    );
}

#[test]
fn nested_carried_reduction_body_still_checks_host_effects() {
    let result = crate::test_support::analyze_source_la(
        "functio f(ratio<n: signatus> a) → ratio<n: signatus> { redde mapa ex a sit x { redde reducta ex [1] fer 0 ut total sit item { nota item redde total + item } } }",
    );
    assert!(
        find_id(&result, DiagnosticId::PureHostEffectForbidden),
        "{:?}",
        result.result.diagnostics
    );
}

#[test]
fn map_step_rejects_impure_function_call() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio impura(signatus x) → signatus {
    nota x
    redde x
}
functio f(ratio<aetas: signatus> r) → ratio<aetas: signatus> {
    redde mapa ex r sit x { redde impura(x) }
}
"#,
    );
    assert!(
        find_id(&result, DiagnosticId::PureImpureCallForbidden),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn map_empty_class_rejects_impure_function_call() {
    let result = crate::test_support::analyze_source_la(
        r#"
genus Vacua { }
functio impura() → signatus {
    nota 1
    redde 1
}
functio f(Vacua r) → Vacua {
    redde mapa ex r sit x { redde impura() }
}
"#,
    );
    assert!(
        find_id(&result, DiagnosticId::PureImpureCallForbidden),
        "diagnostics: {:?}",
        result.result.diagnostics
    );
}

#[test]
fn map_empty_class_accepts_pure_host_call() {
    let result = crate::test_support::analyze_source_la(
        "genus Vacua { } functio idem() purus → signatus { redde 1 } functio f(Vacua r) → Vacua { redde mapa ex r sit x { redde idem() } }",
    );
    assert!(result.is_ok(), "{:?}", result.result.diagnostics);
    let map = find_map(&result).expect("map");
    let HirExpressionKind::MapFields {
        authored_body,
        steps,
        ..
    } = map.kind
    else {
        panic!("expected map");
    };
    assert!(steps.is_empty());
    assert!(
        !authored_body.discipline.pure,
        "implicit purity must not change authored syntax"
    );
}

#[test]
fn map_empty_class_accepts_identity_and_rejects_host_effect() {
    let identity = crate::test_support::analyze_source_la(
        "genus Vacua { } functio f(Vacua r) → Vacua { redde mapa ex r sit x { redde x } }",
    );
    assert!(identity.is_ok(), "{:?}", identity.result.diagnostics);
    let effect = crate::test_support::analyze_source_la(
        "genus Vacua { } functio f(Vacua r) → Vacua { redde mapa ex r sit x { nota 1 redde x } }",
    );
    assert!(
        find_id(&effect, DiagnosticId::PureHostEffectForbidden),
        "{:?}",
        effect.result.diagnostics
    );
}

#[test]
fn map_empty_class_rejects_multiple_valued_returns() {
    let result = crate::test_support::analyze_source_la(
        "genus Vacua { } functio f(Vacua r) → Vacua { redde mapa ex r sit x { redde 1 redde 2 } }",
    );
    assert!(
        find_id(&result, DiagnosticId::ReductionBodyRequiresSingleReturn),
        "{:?}",
        result.result.diagnostics
    );
}

#[test]
fn map_empty_class_checks_host_method_purity() {
    let prefix = "genus Vacua { } genus Capsa { functio pura() purus → signatus { redde 1 } functio impura() → signatus { nota 1 redde 1 } }";
    let pure = crate::test_support::analyze_source_la(&format!(
        "{prefix} functio f(Vacua r, Capsa c) → Vacua {{ redde mapa ex r sit x {{ redde c.pura() }} }}"
    ));
    assert!(pure.is_ok(), "{:?}", pure.result.diagnostics);
    let impure = crate::test_support::analyze_source_la(&format!(
        "{prefix} functio f(Vacua r, Capsa c) → Vacua {{ redde mapa ex r sit x {{ redde c.impura() }} }}"
    ));
    assert!(
        find_id(&impure, DiagnosticId::PureImpureCallForbidden),
        "{:?}",
        impure.result.diagnostics
    );
}

#[test]
fn map_empty_class_rejects_capture_mutation_through_pure_call() {
    let result = crate::test_support::analyze_source_la(
        "genus Vacua { } functio cresce(varia signatus n) purus → vacuum { n ↑ } functio f(Vacua r) → Vacua { varia signatus n ← 0 redde mapa ex r sit x { cresce(varia n) redde x } }",
    );
    assert!(
        find_id(&result, DiagnosticId::PureCaptureMutationForbidden),
        "{:?}",
        result.result.diagnostics
    );
}

#[test]
fn map_fields_reject_list_and_capture_mutation() {
    let list = crate::test_support::analyze_source_la(
        "functio f(lista<signatus> a) → lista<signatus> { redde mapa ex a sit x { redde x } }",
    );
    assert!(
        find_id(&list, DiagnosticId::ForLoopCampiRequiresRecordOrClass),
        "{:?}",
        list.result.diagnostics
    );
    let capture = crate::test_support::analyze_source_la(
        r#"
functio f(ratio<a: signatus> a) → ratio<a: signatus> {
    varia signatus n ← 0
    redde mapa ex a sit x { n ← 1 redde x }
}
"#,
    );
    assert!(
        find_id(&capture, DiagnosticId::ReductionBodyEffect),
        "{:?}",
        capture.result.diagnostics
    );
}

#[test]
fn map_fields_cannot_break_or_continue_an_enclosing_loop() {
    for (control, expected) in [
        ("rumpe", DiagnosticId::BreakOutsideBreakable),
        ("perge", DiagnosticId::ContinueOutsideLoop),
    ] {
        let source = format!(
            r#"
functio f(ratio<a: signatus> a) → vacuum {{
    itera ex [1] sit item {{
        sit ratio<a: signatus> b ← mapa ex a sit x {{ {control} redde x }}
    }}
}}
"#
        );
        let result = crate::test_support::analyze_source_la(&source);
        assert!(
            find_id(&result, expected),
            "{:?}",
            result.result.diagnostics
        );
    }
}

#[test]
fn map_fields_english_identity_and_indirect_impurity() {
    let config = || {
        let mut config = crate::PassConfig::for_target(radix_target::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        config
    };
    let identity = crate::test_support::analyze_source_with_config(
        r#"
fn copy_record(record<a: signed, b: string> r) → record<a: signed, b: string> {
    return map from r let x { return x }
}
"#,
        config(),
    );
    assert!(identity.is_ok(), "{:?}", identity.result.diagnostics);
    let impure = crate::test_support::analyze_source_with_config(
        r#"
fn effect(signed x) → signed { print x return x }
fn forward(signed x) → signed { return effect(x) }
fn copy_record(record<a: signed> r) → record<a: signed> {
    return map from r let x { return forward(x) }
}
"#,
        config(),
    );
    assert!(
        find_id(&impure, DiagnosticId::PureImpureCallForbidden),
        "{:?}",
        impure.result.diagnostics
    );
}

#[test]
fn map_fields_loop_control_inside_own_loop_is_not_an_escape() {
    for control in ["perge", "rumpe"] {
        let source = format!(
            r#"
functio f(ratio<a: signatus> a) → ratio<a: signatus> {{
    redde mapa ex a sit x {{
        itera ex [1] sit item {{ {control} }}
        redde x
    }}
}}
"#
        );
        let result = crate::test_support::analyze_source_la(&source);
        assert!(result.is_ok(), "{:?}", result.result.diagnostics);
    }
}

#[test]
fn map_fields_rejects_mutating_capture_through_pure_call() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio cresce(varia signatus n) purus → vacuum { n ↑ }
functio f(ratio<a: signatus> a) → ratio<a: signatus> {
    varia signatus n ← 0
    redde mapa ex a sit x { cresce(varia n) redde x }
}
"#,
    );
    assert!(
        find_id(&result, DiagnosticId::PureCaptureMutationForbidden),
        "{:?}",
        result.result.diagnostics
    );
}

#[test]
fn map_fields_allows_mutating_own_local_through_pure_call() {
    let result = crate::test_support::analyze_source_la(
        r#"
functio cresce(varia signatus n) purus → vacuum { n ↑ }
functio f(ratio<a: signatus> a) → ratio<a: signatus> {
    redde mapa ex a sit x {
        varia signatus n ← 0
        cresce(varia n)
        redde x
    }
}
"#,
    );
    assert!(result.is_ok(), "{:?}", result.result.diagnostics);
}

#[test]
fn space_map_preserves_positions_and_returns_tensor_record() {
    let mut config = crate::PassConfig::for_checking();
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let result = crate::test_support::analyze_source_with_config(
        r#"
space Grid { axis size x ∈ [2, 4, 8] axis size y ∈ [1, 2] }
fn observe() → record<values: tensor<signed, [3, 2]>, valid: tensor<bool, [3, 2]>> {
    return map from Grid at [i, j] let p → signed { return p.x * p.y }
}
"#,
        config,
    );
    assert!(result.is_ok(), "{:?}", result.result.diagnostics);
    let map = find_map(&result).expect("space map");
    let HirExpressionKind::MapFields {
        name_binding,
        coordinates,
        steps,
        ..
    } = &map.kind
    else {
        unreachable!()
    };
    assert!(name_binding.is_some());
    assert_eq!(coordinates.len(), 1);
    assert!(steps.is_empty());
    assert_eq!(record_field_count(&result.result.types, map.ty), Some(2));
}

#[test]
fn space_map_body_checks_uninitialized_reads() {
    let mut config = crate::PassConfig::for_checking();
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let result = crate::test_support::analyze_source_with_config(
        r#"
space Grid { axis size x ∈ [2, 4] }
fn observe() → record<values: tensor<signed, [2]>, valid: tensor<bool, [2]>> {
    return map from Grid at [i] let p → signed { let signed missing return missing }
}
"#,
        config,
    );
    assert!(
        find_id(&result, DiagnosticId::PossiblyUninitialized),
        "{:?}",
        result.result.diagnostics
    );
}

#[test]
fn space_map_rejects_unsupported_element_storage() {
    let mut config = crate::PassConfig::for_checking();
    config.locale_pack = Some(
        crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .unwrap(),
    );
    let result = crate::test_support::analyze_source_with_config(
        r#"
space Grid { axis size x ∈ [2, 4] }
fn observe() → signed {
    return map from Grid at [i] let p → string { return "x" }
}
"#,
        config,
    );
    assert!(
        find_id(&result, DiagnosticId::SpaceMapElementUnsupported),
        "{:?}",
        result.result.diagnostics
    );
}

#[test]
fn space_map_rejects_outer_control_and_allows_inner_loop_continue() {
    let en_config = || {
        let mut config = crate::PassConfig::for_checking();
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        config
    };
    let bare = crate::test_support::analyze_source_with_config(
        r#"
space Grid { axis size x ∈ [2, 4] }
fn observe() → record<values: tensor<signed, [2]>, valid: tensor<bool, [2]>> {
    return map from Grid at [i] let p → signed { continue return p.x }
}
"#,
        en_config(),
    );
    assert!(
        find_id(&bare, DiagnosticId::ContinueOutsideLoop),
        "{:?}",
        bare.result.diagnostics
    );

    for control in ["continue at [outer]", "break at [outer]"] {
        let source = format!(
            r#"
space Grid {{ axis size x ∈ [2, 4] }}
fn observe() → void {{
    for range 0 ‥ 2 at [outer] {{
        let record<values: tensor<signed, [2]>, valid: tensor<bool, [2]>> mapped ← map from Grid at [i] let p → signed {{
            if outer ≡ 1 {{ {control} }}
            return p.x
        }}
        assert mapped.valid[[0]]
    }}
}}
"#
        );
        let targeted = crate::test_support::analyze_source_with_config(&source, en_config());
        assert!(
            find_id(&targeted, DiagnosticId::TargetedControlCrossesBoundary),
            "{control}: {:?}",
            targeted.result.diagnostics
        );
    }

    let inner = crate::test_support::analyze_source_with_config(
        r#"
space Grid { axis size x ∈ [2, 4] }
fn observe() → record<values: tensor<signed, [2]>, valid: tensor<bool, [2]>> {
    return map from Grid at [i] let p → signed {
        mut signed total ← 0
        for exclusive p.x let k {
            if k ≡ 1 { continue }
            total ← total + k
        }
        return total
    }
}
"#,
        en_config(),
    );
    assert!(inner.is_ok(), "{:?}", inner.result.diagnostics);
}
