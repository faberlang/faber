use crate::test_support::analyze_source_la;

#[test]
fn payload_binding_modes_are_recorded_without_admitting_mutability() {
    let fixture = analyze_source_la(
        r"discretio Eventum {
    Ictus { numerus vis },
    Tactus { numerus vis }
}
functio probe(Eventum e) → vacuum {
    discerne e {
        casu Eventum.Ictus varia vis aut Eventum.Tactus sit vis { tacet }
        casu _ { tacet }
    }
}",
    );
    assert!(
        fixture.diagnostics.iter().any(|d| {
            (d).diagnostic_id == Some(radix_diagnostics::DiagnosticId::MutablePatternBinding)
        }),
        "{:?}",
        fixture.diagnostics
    );
    let modes = &fixture.resolver.side_tables;
    assert!(
        modes
            .mutable_payload_binds
            .iter()
            .any(|id| modes.immutable_payload_binds.contains(id)),
        "mixed alternatives must retain both modes on the canonical binding"
    );
}

#[test]
fn payload_binding_modes_exclude_family_patterns() {
    let fixture = analyze_source_la(
        r"functio probe(ratio<x: numerus> ∪ numerus input) → vacuum {
    discerne input {
        casu ratio varia r { tacet }
        casu _ { tacet }
    }
}",
    );
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|d| (d).diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::MutablePatternBinding))
    );
    assert!(fixture.resolver.mutable_payload_binds().is_empty());
}

#[test]
fn payload_binding_modes_record_type_tests_and_ignore_wildcards() {
    let fixture = analyze_source_la(
        r"functio probe(numerus ∪ textus input) → vacuum {
    discerne input {
        casu numerus varia n { tacet }
        casu textus sit ? { tacet }
        casu _ { tacet }
    }
}",
    );
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|d| (d).diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::MutablePatternBinding)),
        "{:?}",
        fixture.diagnostics
    );
    let modes = &fixture.resolver.side_tables;
    assert_eq!(modes.mutable_payload_binds.len(), 1);
    assert!(modes.immutable_payload_binds.is_empty());
    let id = *modes.mutable_payload_binds.iter().next().unwrap();
    assert_eq!(fixture.resolver.payload_binding_modes(id), (true, false));
    assert_eq!(fixture.resolver.mutable_payload_binds().len(), 1);
    assert!(fixture.resolver.mutable_payload_binds().contains(&id));
}

#[test]
fn payload_binding_modes_mix_type_test_alias_and_mutable_binding() {
    let fixture = analyze_source_la(
        r"functio probe(numerus ∪ textus input) → vacuum {
    discerne input {
        casu numerus ut n aut textus varia n { tacet }
        casu _ { tacet }
    }
}",
    );
    assert!(
        fixture
            .diagnostics
            .iter()
            .any(|d| (d).diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::MutablePatternBinding)),
        "{:?}",
        fixture.diagnostics
    );
    let modes = &fixture.resolver.side_tables;
    let canonical = modes
        .mutable_payload_binds
        .iter()
        .copied()
        .find(|id| modes.immutable_payload_binds.contains(id))
        .expect("mixed alternatives must retain both modes on the canonical binding");
    assert_eq!(
        fixture.resolver.payload_binding_modes(canonical),
        (true, true)
    );
}
