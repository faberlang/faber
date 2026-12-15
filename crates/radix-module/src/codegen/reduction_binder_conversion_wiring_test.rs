//! Production-entry wiring tests for the reduction binder-conversion gate.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};

const CONVERTED_FILTER_SOURCE: &str = r#"
fn total(tensor<i32, [4]> a) → f32 {
    return reduce via sum from a let x ↦ f32 if x ≻ 2.0 ∴ x
}

main {
    let tensor<i32, [4]> a ← [1, 2, 3, 4] ↦ tensor<i32, [4]>
    print total(a)
}
"#;

fn session(target: Target) -> Session {
    Session::new(Config::default().with_target(target).with_dev_locale_root())
}

#[cfg(feature = "hir-fhir")]
#[test]
fn fhir_analysis_bypasses_the_converted_reduction_gate() {
    let analysis = analyze_source(
        &session(Target::HirFhir),
        "converted.fab",
        CONVERTED_FILTER_SOURCE,
        AnalyzeRequest::default(),
    )
    .expect("analyze converted reduction for FHIR");
    assert!(
        radix_codegen_shared::reject_reduction_binder_conversion(&analysis.hir, Target::HirFhir).is_ok(),
        "FHIR owns the serialized representation and must not be refused"
    );
}
