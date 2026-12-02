//! Production-entry wiring tests for the reduction binder-conversion gate.

use crate::codegen::Target;
use crate::driver::{AnalyzeRequest, Config, ModuleCompileRequest, Session, analyze_source, compile};

const CONVERTED_FILTER_SOURCE: &str = r#"
fn total(tensor<i32, [4]> a) → f32 {
    return reduce via sum from a let x ↦ f32 if x ≻ 2.0 ∴ x
}

main {
    let tensor<i32, [4]> a ← [1, 2, 3, 4] ↦ tensor<i32, [4]>
    print total(a)
}
"#;

const CLI_CONVERTED_FILTER_SOURCE: &str = r#"
functio total(tensor<i32, [4]> a) → f32 {
    redde reducta via summa ex a sit x ↦ f32 si x ≻ 2.0 ∴ x
}

@ cli "tool"
incipit argumenta args {
    sit tensor<i32, [4]> a ← [1, 2, 3, 4] ↦ tensor<i32, [4]>
    nota total(a)
}
"#;

fn session(target: Target) -> Session {
    Session::new(Config::default().with_target(target).with_dev_locale_root())
}

fn latin_session(target: Target) -> Session {
    Session::new(
        Config::default()
            .with_target(target)
            .with_dev_locale_root()
            .with_latin_locale(),
    )
}

fn assert_named_refusal(err: &crate::codegen::CodegenError) {
    assert!(
        err.args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == "reduction_binder_conversion_target_unsupported_not_yet"),
        "expected the shared binder-conversion identity: {:?}",
        err.args
    );
}

#[cfg(feature = "hir-ts")]
#[test]
fn analyzed_dispatch_refuses_converted_reduction_on_typescript() {
    use crate::diagnostics::DiagnosticId;

    let result = compile(
        &session(Target::HirTypeScript),
        "converted.fab",
        CONVERTED_FILTER_SOURCE,
        ModuleCompileRequest::default(),
    );
    assert!(result.output.is_none(), "expected refusal");
    assert!(
        result.diagnostics.iter().any(|diag| {
            diag.is_error()
                && diag.diagnostic_id == Some(DiagnosticId::ReductionBinderConversionTargetUnsupportedNotYet)
        }),
        "expected ReductionBinderConversionTargetUnsupportedNotYet: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-ts")]
#[test]
fn typescript_cli_dispatch_refuses_converted_reduction_by_name() {
    use crate::diagnostics::DiagnosticId;

    let result = compile(
        &latin_session(Target::HirTypeScript),
        "cli.fab",
        CLI_CONVERTED_FILTER_SOURCE,
        ModuleCompileRequest::default(),
    );
    assert!(result.output.is_none(), "expected refusal");
    assert!(
        result.diagnostics.iter().any(|diag| {
            diag.is_error()
                && diag.diagnostic_id == Some(DiagnosticId::ReductionBinderConversionTargetUnsupportedNotYet)
        }),
        "expected ReductionBinderConversionTargetUnsupportedNotYet: {:?}",
        result.diagnostics
    );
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

#[cfg(feature = "hir-swift")]
#[test]
fn swift_package_entries_refuse_converted_reductions_by_name() {
    use crate::codegen::{
        SwiftPackageMemberNeeds, generate_swift_package_entry_from_analyzed,
        generate_swift_package_member_from_analyzed,
    };
    use std::collections::HashMap;

    let analysis = analyze_source(
        &session(Target::HirSwift),
        "converted.fab",
        CONVERTED_FILTER_SOURCE,
        AnalyzeRequest::default(),
    )
    .expect("analyze converted reduction for Swift");

    let member = generate_swift_package_member_from_analyzed(
        &analysis,
        &analysis.hir,
        "Converted",
        &HashMap::new(),
        &SwiftPackageMemberNeeds::default(),
    )
    .expect_err("package member must refuse the converted reduction");
    assert_named_refusal(&member);

    let entry = generate_swift_package_entry_from_analyzed(
        &analysis,
        &analysis.hir,
        &HashMap::new(),
        &SwiftPackageMemberNeeds::default(),
    )
    .expect_err("package entry must refuse the converted reduction");
    assert_named_refusal(&entry);
}
