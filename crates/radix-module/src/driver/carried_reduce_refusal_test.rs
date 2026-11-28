//! End-to-end driver refusal and admission tests for carried-state reductions (Part 2, #2123).

use super::{AnalyzeRequest, Config, ModuleCompileRequest, Session, analyze_source, compile};
use crate::codegen::Target;

const CARRIED_REDUCE_SOURCE: &str = "\
functio summa(lista<numerus> xs) → numerus {
    redde reducta ex xs cum 0 ut acc sit x {
        si x ≺ 0 {
            siste
        }
        redde acc + x
    }
}
";

fn assert_compile_refuses_issue(target: Target, expected_issue: &str) {
    let session = Session::new(Config::default().with_target(target).with_latin_locale());
    let result = compile(&session, "carried.fab", CARRIED_REDUCE_SOURCE, ModuleCompileRequest::default());
    assert!(result.output.is_none(), "expected refusal for {target:?}, got output");
    assert!(
        result.diagnostics.iter().any(|diag| {
            diag.is_error()
                && diag
                    .args
                    .iter()
                    .any(|arg| arg.name == "issue" && arg.value == expected_issue)
        }),
        "expected issue `{expected_issue}` for {target:?}, got: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-faber")]
#[test]
fn hir_faber_refuses_carried_reduce_until_part_3() {
    assert_compile_refuses_issue(Target::HirFaber, "reducta_carry_target_unsupported_not_yet");
}

#[cfg(feature = "hir-rust")]
#[test]
fn hir_rust_refuses_carried_reduce_by_name() {
    assert_compile_refuses_issue(Target::HirRust, "reducta_carry_target_unsupported_not_yet");
}

#[cfg(feature = "mir-clif")]
#[test]
fn mir_lowering_refuses_carried_reduce_until_part_4() {
    assert_compile_refuses_issue(Target::MirClif, "reducta_carry_not_lowered");
}

#[test]
fn neutral_fhir_analysis_accepts_carried_reduce() {
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFhir)
            .with_latin_locale(),
    );
    let analyzed = analyze_source(&session, "carried.fab", CARRIED_REDUCE_SOURCE, AnalyzeRequest::default())
        .unwrap_or_else(|diagnostics| panic!("expected neutral analysis to pass: {diagnostics:?}"));
    assert!(
        radix_codegen_shared::reject_carried_reduce(&analyzed.hir, Target::HirFhir).is_ok(),
        "FHIR target must admit CarriedReduce HIR"
    );
}
