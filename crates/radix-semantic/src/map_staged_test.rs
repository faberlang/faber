//! Field maps are parsed and resolved but refused until lowering is implemented.
use radix_diagnostics::DiagnosticId;

#[test]
fn map_staged_lowering_refusal() {
    let fixture = crate::test_support::analyze_source_la(
        "functio f(numerus r) → numerus { redde mapa ex r sit x { redde x } }",
    );
    assert_eq!(
        fixture
            .result
            .diagnostics
            .iter()
            .filter_map(|e| e.diagnostic_id)
            .collect::<Vec<_>>(),
        [DiagnosticId::MapFieldsLoweringNotYet],
        "{:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn map_resolution_checks_sources_and_result_type_before_lowering() {
    for (source, expected) in [
        (
            "functio f(numerus r) → numerus { redde mapa ex missing sit x { redde x } }",
            DiagnosticId::UnknownIdentifier,
        ),
        (
            "functio f(numerus r) → numerus { redde mapa ex r sit x → Missing { redde x } }",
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
        "functio f(numerus a, numerus b) → numerus { redde mapa ex a et b apud [i] sit x et y → numerus { redde x + y + i } }",
    );
    assert_eq!(
        fixture
            .result
            .diagnostics
            .iter()
            .filter_map(|e| e.diagnostic_id)
            .collect::<Vec<_>>(),
        [DiagnosticId::MapFieldsMultipleSources],
        "{:?}",
        fixture.result.diagnostics
    );
}

#[test]
fn map_unsupported_head_shapes_are_named() {
    for (source, expected) in [
        (
            "functio f(ratio<n: numerus> a, ratio<n: numerus> b) → numerus { redde mapa ex a et b sit x et y { redde x } }",
            DiagnosticId::MapFieldsMultipleSources,
        ),
        (
            "functio f(ratio<n: numerus> a) → numerus { redde mapa ex a { redde a } }",
            DiagnosticId::MapFieldsRequiresSingleBinder,
        ),
        (
            "functio f(ratio<n: numerus> a) → numerus { redde mapa ex a sit x et y { redde x } }",
            DiagnosticId::MapFieldsRequiresSingleBinder,
        ),
        (
            "functio f(ratio<n: numerus> a) → numerus { redde mapa ex a apud [i] sit x { redde x } }",
            DiagnosticId::MapFieldsCoordinatesUnsupported,
        ),
        (
            "functio f(ratio<n: numerus> a) → numerus { redde mapa ex a sit x → numerus { redde x } }",
            DiagnosticId::MapFieldsConversionUnsupported,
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
        "functio f(ratio<n: numerus> a) → numerus { redde mapa ex a sit x { siste } }",
        "functio f(ratio<n: numerus> a) → numerus { redde reducta ex [1] fer 0 ut total sit item { redde mapa ex a sit x { siste } } }",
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
fn map_term_allows_stop_in_a_nested_carried_reduction() {
    let source = "functio f(ratio<n: numerus> a) → numerus { redde mapa ex a sit x { redde reducta ex [1] fer 0 ut total sit item { siste } } }";
    let fixture = crate::test_support::analyze_source_la(source);
    assert_eq!(
        fixture
            .result
            .diagnostics
            .iter()
            .filter_map(|e| e.diagnostic_id)
            .collect::<Vec<_>>(),
        [DiagnosticId::MapFieldsLoweringNotYet],
        "{:?}",
        fixture.result.diagnostics
    );
}
