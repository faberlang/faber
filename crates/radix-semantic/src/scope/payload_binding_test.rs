use crate::test_support::analyze_source_la;

#[test]
fn payload_binding_modes_are_recorded_without_admitting_mutability() {
    let fixture = analyze_source_la(
        r"discretio Eventum {
    Ictus { signatus vis },
    Tactus { signatus vis }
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
        r"functio probe(ratio<x: signatus> ∪ signatus input) → vacuum {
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
        r"functio probe(signatus ∪ textus input) → vacuum {
    discerne input {
        casu signatus varia n { tacet }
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
        r"functio probe(signatus ∪ textus input) → vacuum {
    discerne input {
        casu signatus ut n aut textus varia n { tacet }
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
    assert!(fixture.diagnostics.iter().any(|d| {
        d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::OrPatternBindingMismatch)
    }));
}

#[test]
fn mixed_payload_modes_report_or_pattern_mismatch_before_mutability_gate() {
    for pattern in [
        "Eventum.Ictus varia vis aut Eventum.Tactus sit vis",
        "Eventum.Ictus sit vis aut Eventum.Tactus varia vis",
        "Eventum.Ictus varia vis aut Eventum.Tactus sit other",
    ] {
        let source = format!(
            "discretio Eventum {{ Ictus {{ signatus vis }}, Tactus {{ signatus vis }} }}\n\
             functio probe(Eventum e) → vacuum {{ discerne e {{ casu {pattern} {{ tacet }} casu _ {{ tacet }} }} }}"
        );
        let fixture = analyze_source_la(&source);
        for id in [
            radix_diagnostics::DiagnosticId::OrPatternBindingMismatch,
            radix_diagnostics::DiagnosticId::MutablePatternBinding,
        ] {
            assert!(
                fixture
                    .diagnostics
                    .iter()
                    .any(|d| d.diagnostic_id == Some(id)),
                "{pattern}: {:?}",
                fixture.diagnostics
            );
        }
    }
}

#[test]
fn matching_immutable_payload_modes_do_not_report_mismatch() {
    let fixture = analyze_source_la(
        "discretio Eventum { Ictus { signatus vis }, Tactus { signatus vis } }\n\
         functio probe(Eventum e) → vacuum { discerne e { casu Eventum.Ictus sit vis aut Eventum.Tactus sit vis { tacet } casu _ { tacet } } }",
    );
    assert!(fixture.success(), "{:?}", fixture.diagnostics);

    let mutable = analyze_source_la(
        "discretio Eventum { Ictus { signatus vis }, Tactus { signatus vis } }\n\
         functio probe(Eventum e) → vacuum { discerne e { casu Eventum.Ictus varia vis aut Eventum.Tactus varia vis { tacet } casu _ { tacet } } }",
    );
    assert!(mutable.diagnostics.iter().any(|d| {
        d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::MutablePatternBinding)
    }));
    assert!(
        !mutable.diagnostics.iter().any(|d| {
            d.diagnostic_id == Some(radix_diagnostics::DiagnosticId::OrPatternBindingMismatch)
        }),
        "{:?}",
        mutable.diagnostics
    );
}

#[test]
fn typecheck_or_pattern_rejects_conflicting_recorded_modes() {
    use crate::passes::typecheck::TypeChecker;
    use radix_hir::{DefId, HirPattern};
    use radix_lexer::{Span, Symbol};
    use radix_target::Target;
    use radix_types::{Primitive, TypeTable};

    for conflict in [false, true] {
        let binding = DefId(700);
        let mut resolver = crate::Resolver::new();
        resolver.record_payload_binding(binding, false);
        if conflict {
            resolver.record_payload_binding(binding, true);
        }
        let mut types = TypeTable::new();
        let ty = types.primitive(Primitive::Int);
        let mut checker = TypeChecker::new(&resolver, &mut types, None, Target::HirRust);
        let pattern = HirPattern::Or(vec![
            HirPattern::Binding(binding, Symbol(1)),
            HirPattern::Binding(binding, Symbol(1)),
        ]);
        checker.check_pattern(&pattern, ty, Span::default());
        assert_eq!(
            checker.errors.iter().any(|d| d.diagnostic_id
                == Some(radix_diagnostics::DiagnosticId::OrPatternBindingMismatch)),
            conflict
        );
    }
}
