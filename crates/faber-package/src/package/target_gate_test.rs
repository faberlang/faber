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
fn stepper_is_gated_without_the_interpreter_feature() {
    let err = require_target_compiled_in(Target::MirStepper).expect_err("interpreter is off");
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::TargetNotInThisBuild));
}

#[test]
fn rust_target_is_not_compiled_in() {
    let err = require_target_compiled_in(Target::HirRust)
        .expect_err("hir-rust is served by the external faber-emit-rust plugin");
    assert_eq!(err.diagnostic_id, Some(DiagnosticId::TargetNotInThisBuild));
}

#[test]
fn external_plugin_targets_report_plugin_name_not_cargo_feature() {
    for (target, plugin) in [
        (Target::MirWasm, "faber-emit-wasm"),
        (Target::HirRust, "faber-emit-rust"),
        (Target::HirTypeScript, "faber-emit-ts"),
        (Target::HirGo, "faber-emit-go"),
        (Target::HirSwift, "faber-emit-swift"),
        (Target::HirC, "faber-emit-c"),
    ] {
        let diag = require_target_compiled_in(target)
            .expect_err("external emitter plugin target is not compiled in");
        assert_eq!(diag.diagnostic_id, Some(DiagnosticId::TargetNotInThisBuild));
        assert_eq!(arg(&diag, "target"), Some(target.as_str()));
        assert_eq!(arg(&diag, "plugin"), Some(plugin));
        assert_eq!(
            arg(&diag, "feature"),
            None,
            "{target} must not carry a bogus Cargo feature arg: {:?}",
            diag.args
        );
        let msg = super::target_refusal_message(target);
        assert!(
            msg.contains(plugin),
            "{target} refusal must name {plugin}: {msg}"
        );
        let help = super::target_refusal_help(target);
        assert!(
            help.contains(&format!("faber library install @faberlang/{plugin}")),
            "{target} help must point to external plugin install: {help}"
        );
        assert!(
            !help.contains("ships in the official faber release"),
            "{target} help must not falsely claim it ships compiled in: {help}"
        );
    }
}
