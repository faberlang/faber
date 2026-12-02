use super::*;
use radix::module::diagnostics::DiagnosticId;

fn arg<'a>(diag: &'a Diagnostic, name: &str) -> Option<&'a str> {
    diag.args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

#[test]
fn refusal_help_lists_compiled_targets_not_the_refused_target() {
    let available = crate::target_catalog::compiled_target_names()
        .expect("faber targets rows have valid feature mappings");
    let refused = Target::ALL
        .iter()
        .copied()
        .find(|target| !super::target_compiled_in(*target))
        .expect("test build has a gated target");
    let help = super::target_refusal_help(refused);
    let listed = help
        .split_once("Targets compiled into this build: ")
        .expect("help includes the compiled target list")
        .1;
    let listed: Vec<_> = listed.split(", ").collect();
    assert!(available.iter().any(|name| listed.contains(&name.as_str())));
    assert!(!listed.contains(&refused.as_str()));
}

#[test]
fn every_gated_target_has_a_nonempty_message() {
    for target in Target::ALL
        .iter()
        .copied()
        .filter(|target| !target_compiled_in(*target))
    {
        assert!(!super::target_refusal_message(target).trim().is_empty());
    }
}

#[test]
fn diagnostic_carries_issue_code_and_target_identity() {
    for target in [
        Target::HirRust,
        Target::HirTypeScript,
        Target::HirGo,
        Target::MirWasm,
        Target::MirMetal,
    ] {
        let diag = target_not_in_this_build(target);
        assert_eq!(diag.diagnostic_id, Some(DiagnosticId::TargetNotInThisBuild));
        assert_eq!(arg(&diag, "target"), Some(target.as_str()));
    }
}

#[test]
#[cfg(feature = "interpreter")]
fn stepper_is_compiled_in_with_the_interpreter_feature() {
    assert!(require_target_compiled_in(Target::MirStepper).is_ok());
}

#[test]
#[cfg(not(feature = "interpreter"))]
fn stepper_is_gated_without_the_interpreter_feature() {
    let err = require_target_compiled_in(Target::MirStepper).expect_err("interpreter is off");
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::TargetNotInThisBuild));
}

#[test]
#[cfg(not(feature = "hir-go"))]
fn go_target_is_gated_without_feature() {
    let err = require_target_compiled_in(Target::HirGo).expect_err("hir-go is off");
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::TargetNotInThisBuild));
}

#[test]
#[cfg(feature = "hir-go")]
fn go_target_is_compiled_in_with_feature() {
    assert!(require_target_compiled_in(Target::HirGo).is_ok());
}

#[test]
#[cfg(not(feature = "hir-rust"))]
fn rust_target_is_gated_without_feature() {
    let err = require_target_compiled_in(Target::HirRust).expect_err("hir-rust is off");
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::TargetNotInThisBuild));
}

#[test]
#[cfg(feature = "hir-rust")]
fn rust_target_is_compiled_in_with_feature() {
    assert!(require_target_compiled_in(Target::HirRust).is_ok());
}

#[test]
fn experimental_target_help_differs_from_release_target_help() {
    let experimental_help = super::target_refusal_help(Target::HirPascal);
    let release_help = super::target_refusal_help(Target::HirGo);
    assert_ne!(experimental_help, release_help);
}

#[test]
fn evm_feature_gate_reports_the_experimental_feature() {
    assert_eq!(
        target_compiled_in(Target::MirEvm),
        cfg!(feature = "mir-evm")
    );
    if !cfg!(feature = "mir-evm") {
        let error = require_target_compiled_in(Target::MirEvm).expect_err("EVM is opt-in");
        assert_eq!(
            error.diagnostic_id,
            Some(DiagnosticId::TargetNotInThisBuild)
        );
        assert_eq!(arg(&error, "feature"), Some("mir-evm"));
        assert_eq!(arg(&error, "target"), Some("evm"));
    }
}
