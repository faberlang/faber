use super::training_plan_facts;
use super::{CARRIED_SOURCES_PACKAGE, carried_sources_package};
use crate::test_support::with_lowered_package_mir;

fn analyze(tag: &str, source: &str) -> Result<super::TrainingPlanFacts, Vec<super::Diagnostic>> {
    let package = carried_sources_package(tag, source);
    with_lowered_package_mir(
        &radix::module::driver::Config::default()
            .with_target(radix::module::codegen::Target::MirClif),
        &package,
        |lowered| {
            training_plan_facts(&lowered.validated, &lowered.interner, &lowered.companions)
                .map(|facts| facts.expect("training identity"))
        },
    )
    .unwrap_or_else(|diagnostics| panic!("package lowers: {diagnostics:?}"))
}

fn mutable_gradient() -> String {
    CARRIED_SOURCES_PACKAGE
        .replace(
            "        let [dx, dw, db] ← gradients",
            "        mut [dx, dw, db] ← gradients",
        )
        .replace(
            "let _ gradients ← loss_backward",
            "mut _ gradients ← loss_backward",
        )
}

#[test]
fn gradient_provenance_at_step_use() {
    let source = mutable_gradient().replace(
        "        let _ updated ← step(w, dw, sx)",
        "        let _ updated ← step(w, dw, sx)\n        dw ← x",
    );
    let facts = analyze("gradient-after-use", &source).expect("training facts");
    assert_eq!(facts.gradients.len(), 1);
    assert_eq!(facts.gradients[0].gradient_position, 1);
    assert_eq!(facts.gradients[0].gradient_slot, 1);
    assert!(
        !facts
            .sources
            .iter()
            .any(|source| source.source_position == 1)
    );

    let source = mutable_gradient().replace(
        "        let _ updated ← step(w, dw, sx)",
        "        dw ← x\n        let _ updated ← step(w, dw, sx)",
    );
    let facts = analyze("gradient-before-use", &source).expect("training facts");
    assert!(facts.gradients.is_empty());
    assert!(
        facts
            .sources
            .iter()
            .any(|source| source.source_position == 1)
    );
}

#[test]
fn gradient_provenance_alias_and_control_flow() {
    let source = mutable_gradient().replace(
        "        let _ updated ← step(w, dw, sx)",
        "        let tensor<f32, [4, 4]> copy ← dw\n        let _ updated ← step(w, copy, sx)",
    );
    let facts = analyze("gradient-alias", &source).expect("training facts");
    assert_eq!(facts.gradients.len(), 1);
    assert_eq!(facts.gradients[0].gradient_position, 1);
    assert!(
        !facts
            .sources
            .iter()
            .any(|source| source.source_position == 1)
    );

    let source = mutable_gradient().replace(
        "        let _ updated ← step(w, dw, sx)",
        "        let _ unused ← step(w, dw, sx)\n        dw ← x\n        let _ updated ← step(w, dw, sx)",
    );
    let diagnostics = analyze("gradient-mixed-calls", &source).expect_err("inconsistent uses");
    assert_eq!(
        diagnostics[0].diagnostic_id,
        Some(radix::module::diagnostics::DiagnosticId::DeviceDescriptorInvalid)
    );
    assert_eq!(diagnostics[0].issue(), Some("inconsistent_gradient_calls"));

    let source = mutable_gradient().replace(
        "        let _ updated ← step(w, dw, sx)",
        "        if sx ≻ 1.0 {\n            dw ← dw\n        }\n        let _ updated ← step(w, dw, sx)",
    );
    let facts = analyze("gradient-branch-agreement", &source).expect("equal origins");
    assert_eq!(facts.gradients.len(), 1);
    assert_eq!(facts.gradients[0].gradient_position, 1);
    assert!(
        !facts
            .sources
            .iter()
            .any(|source| source.source_position == 1)
    );

    let source = mutable_gradient().replace(
        "        let _ updated ← step(w, dw, sx)",
        "        if sx ≻ 1.0 {\n            dw ← x\n        }\n        let _ updated ← step(w, dw, sx)",
    );
    let diagnostics = analyze("gradient-branch", &source).expect_err("ambiguous gradient");
    assert_eq!(
        diagnostics[0].diagnostic_id,
        Some(radix::module::diagnostics::DiagnosticId::DeviceDescriptorInvalid)
    );
    assert_eq!(
        diagnostics[0].issue(),
        Some("ambiguous_gradient_provenance")
    );

    let source = source.replace(
        "        let _ updated ← step(w, dw, sx)",
        "        dw ← x\n        let _ updated ← step(w, dw, sx)",
    );
    let facts = analyze("gradient-branch-overwrite", &source).expect("definite overwrite");
    assert!(facts.gradients.is_empty());
    assert!(
        facts
            .sources
            .iter()
            .any(|source| source.source_position == 1)
    );
}
