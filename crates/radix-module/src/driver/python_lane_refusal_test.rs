//! Regression tests for issue #12510: `Target::HirPython` must fail closed with
//! `E1667` (`LaneRequiresMirBackedTarget`) on AIR/MIR-lane modules, including
//! both uncalled and called `@ faber backward` companions.

use super::{AnalyzeRequest, ModuleCompileRequest, analyze_source, compile};
use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticArg, DiagnosticId, DiagnosticPhase};
use crate::program::compile_cli_source;
use crate::test_support::test_session;

const UNCALLED_AIR_BACKWARD: &str = r#"
@ faber { lane = "air" }
@ faber backward "f_bwd"
fn f(tf32[2] x) → f32 {
    return x.sum()
}
"#;

const CALLED_AIR_BACKWARD: &str = r#"
@ faber { lane = "air" }
@ faber backward "f_bwd"
fn f(tf32[2] x) → f32 {
    return x.sum()
}

fn nil() → void {
    pass
}

main {
    let tf32[2] x ← tf32[2] {}
    let _ grads ← f_bwd(x, nil(), 1.0)
}
"#;

fn assert_lane_requires_mir(diagnostics: &[Diagnostic], lane: &str, target: &str) {
    let errors: Vec<_> = diagnostics.iter().filter(|diag| diag.is_error()).collect();
    assert!(!errors.is_empty(), "expected E1667 lane refusal error, got: {diagnostics:?}");
    assert!(
        errors.iter().all(|diag| {
            diag.diagnostic_id == Some(DiagnosticId::LaneRequiresMirBackedTarget)
                && diag.code == Some("E1667")
                && diag.phase == DiagnosticPhase::Analysis
                && diag.args.contains(&DiagnosticArg::new("lane", lane))
                && diag.args.contains(&DiagnosticArg::new("target", target))
        }),
        "expected only E1667 ({lane}/{target}) errors without E0002 fallback, got: {errors:?}"
    );
    assert!(
        !diagnostics
            .iter()
            .any(|diag| diag.diagnostic_id == Some(DiagnosticId::CodegenSourceReemissionFailed)),
        "must not fall through to E0002 codegen failure: {diagnostics:?}"
    );
}

#[test]
fn uncalled_air_backward_companion_rejects_python_with_e1667() {
    let session = test_session(Target::HirPython);

    // Emit / compile route.
    let compiled = compile(
        &session,
        "air_backward_uncalled.fab",
        UNCALLED_AIR_BACKWARD,
        ModuleCompileRequest::default(),
    );
    assert!(!compiled.success(), "python compile must reject AIR lane");
    assert!(compiled.output.is_none(), "python compile must emit no source");
    assert_lane_requires_mir(&compiled.diagnostics, "air", "python");

    // Analysis / check route.
    let err_diagnostics = match analyze_source(
        &session,
        "air_backward_uncalled.fab",
        UNCALLED_AIR_BACKWARD,
        AnalyzeRequest::default(),
    ) {
        Ok(_) => panic!("python analyze_source must reject AIR lane"),
        Err(diagnostics) => diagnostics,
    };
    assert_lane_requires_mir(&err_diagnostics, "air", "python");

    // CLI single-source route (`compile_cli_source`).
    let cli = compile_cli_source("air_backward_uncalled.fab", UNCALLED_AIR_BACKWARD, Target::HirPython);
    assert!(!cli.success(), "compile_cli_source must reject AIR lane on python");
    assert!(cli.output.is_none(), "compile_cli_source must emit no source");
    assert_lane_requires_mir(&cli.diagnostics, "air", "python");
}

#[test]
fn called_air_backward_companion_rejects_python_with_e1667_not_e0002() {
    let session = test_session(Target::HirPython);

    // Emit / compile route.
    let compiled = compile(
        &session,
        "air_backward_called.fab",
        CALLED_AIR_BACKWARD,
        ModuleCompileRequest::default(),
    );
    assert!(!compiled.success(), "python compile must reject called backward companion");
    assert!(compiled.output.is_none(), "python compile must emit no source");
    assert_lane_requires_mir(&compiled.diagnostics, "air", "python");

    // Analysis / check route.
    let err_diagnostics = match analyze_source(
        &session,
        "air_backward_called.fab",
        CALLED_AIR_BACKWARD,
        AnalyzeRequest::default(),
    ) {
        Ok(_) => panic!("python analyze_source must reject called backward companion"),
        Err(diagnostics) => diagnostics,
    };
    assert_lane_requires_mir(&err_diagnostics, "air", "python");

    // CLI single-source route (`compile_cli_source`).
    let cli = compile_cli_source("air_backward_called.fab", CALLED_AIR_BACKWARD, Target::HirPython);
    assert!(
        !cli.success(),
        "compile_cli_source must reject called backward companion on python"
    );
    assert!(cli.output.is_none(), "compile_cli_source must emit no source");
    assert_lane_requires_mir(&cli.diagnostics, "air", "python");
}

#[test]
fn air_backward_companion_matches_other_hir_direct_targets() {
    for target in [
        Target::HirRust,
        Target::HirTypeScript,
        Target::HirGo,
        Target::HirSwift,
        Target::HirPython,
    ] {
        let session = test_session(target);
        for (name, source) in [
            ("uncalled.fab", UNCALLED_AIR_BACKWARD),
            ("called.fab", CALLED_AIR_BACKWARD),
        ] {
            let result = compile(&session, name, source, ModuleCompileRequest::default());
            assert!(!result.success(), "{target}/{name} must reject AIR lane");
            assert!(result.output.is_none(), "{target}/{name} must not emit output");
            assert_lane_requires_mir(&result.diagnostics, "air", target.as_str());
        }
    }
}

#[test]
fn library_shaped_air_backward_module_still_rejects_python_with_e1667() {
    let source = r#"
@ faber { lane = "air" }
@ faber backward "f_bwd"
fn f(tf32[2] x) → f32 {
    return x.sum()
}

fn keep() → int {
    return 1
}
"#;
    let result = compile_cli_source("air_library_python.fab", source, Target::HirPython);
    assert!(!result.success(), "python has no library AIR omission and must fail closed");
    assert!(result.output.is_none());
    assert_lane_requires_mir(&result.diagnostics, "air", "python");
}

#[test]
fn mir_lane_rejects_python_with_e1667() {
    let source = r#"
@ faber { lane = "mir" }
fn compute() → int {
    return 1
}
"#;
    let result = compile_cli_source("mir_lane_python.fab", source, Target::HirPython);
    assert!(!result.success(), "python must reject MIR lane");
    assert!(result.output.is_none());
    assert_lane_requires_mir(&result.diagnostics, "mir", "python");
}

#[cfg(feature = "hir-fhir")]
#[test]
fn portable_hir_air_backward_rejects_python_with_e1667() {
    let neutral = test_session(Target::HirFhir);
    let python = test_session(Target::HirPython);
    let unit = super::analyze_source_forced(&neutral, "air.fab", CALLED_AIR_BACKWARD, AnalyzeRequest::default())
        .expect("neutral FHIR analysis accepts AIR + backward");
    let text =
        radix_hir_fhir::encode_sexp(&crate::hir::serialize::from_analyzed(&unit, "", "air.fab")).expect("encode FHIR");
    let document = format!("+++ sexp hir\n{text}");
    let loaded = compile(&python, "air.fab", &document, ModuleCompileRequest::default());
    assert!(!loaded.success(), "portable FHIR AIR load must reject python");
    assert!(loaded.output.is_none());
    assert_lane_requires_mir(&loaded.diagnostics, "air", "python");
}

#[cfg(feature = "hir-python")]
#[test]
fn ordinary_non_air_python_function_still_compiles() {
    let source = r#"
fn add_one(int x) → int {
    return x + 1
}

main {
    print add_one(41)
}
"#;
    let result = compile_cli_source("plain_python.fab", source, Target::HirPython);
    assert!(
        result.success(),
        "ordinary Python source must still compile: {:?}",
        result.diagnostics
    );
    assert!(matches!(result.output, Some(crate::Output::Python(_))));
}
