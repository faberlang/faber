use crate::test_support::analyze_source_la;

fn prefix() -> &'static str {
    r#"functio make<magnitudo H, magnitudo W>() → signatus { redde 1 }

incipit {
    sit signatus w ← 4
"#
}

#[test]
fn slot_lift_runtime_value_is_captured() {
    let result = analyze_source_la(&format!(
        "{}    sit signatus a ← make<magnitudo 3, magnitudo w>()\n}}",
        prefix()
    ));
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    assert!(
        result
            .result
            .shape_obligations
            .call_size_bindings
            .values()
            .flatten()
            .any(|binding| binding.parameter == 1),
        "{:?}",
        result.result.shape_obligations.call_size_bindings
    );
}

#[test]
fn slot_lift_bare_value_name_has_did_you_mean() {
    let result = analyze_source_la(&format!(
        "{}    sit signatus a ← make<magnitudo 3, w>()\n}}",
        prefix()
    ));
    assert!(
        result.diagnostics.iter().any(|diag| diag.diagnostic_id
            == Some(radix_diagnostics::DiagnosticId::SizeSlotBareValueName)),
        "{:?}",
        result.diagnostics
    );
}
