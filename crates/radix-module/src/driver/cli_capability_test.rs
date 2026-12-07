//! CLI-entry capability gate: `Target::lowers_cli_entry` drives the
//! `cli_codegen_rust_only` (CODEGEN002) refusal in the driver.

use super::compile;
use crate::codegen::Target;
use crate::diagnostics::{Diagnostic, DiagnosticId};
use crate::driver::ModuleCompileRequest;
use crate::test_support::test_session_la;

const CLI_SOURCE: &str = r#"
@ cli "tool"
incipit argumenta args { }
"#;

fn compile_cli(target: Target) -> Vec<Diagnostic> {
    let session = test_session_la(target);
    compile(&session, "cli.fab", CLI_SOURCE, ModuleCompileRequest::default()).diagnostics
}

fn refused_by_capability_gate(diagnostics: &[Diagnostic]) -> bool {
    diagnostics
        .iter()
        .any(|d| d.diagnostic_id == Some(DiagnosticId::CliCodegenRustOnly))
}

#[test]
fn cli_capability_gate_refuses_incapable_targets_by_name() {
    for target in [Target::MirMetal, Target::AirStableHlo] {
        if !target.is_available() {
            continue;
        }
        assert!(!target.lowers_cli_entry(), "{target} must not declare CLI entry lowering");
        let diagnostics = compile_cli(target);
        assert!(
            refused_by_capability_gate(&diagnostics),
            "{target} must be refused with CliCodegenRustOnly: {diagnostics:?}"
        );
        let refusal = diagnostics
            .iter()
            .find(|d| d.diagnostic_id == Some(DiagnosticId::CliCodegenRustOnly))
            .expect("refusal diagnostic present");
        assert!(
            refusal
                .args
                .iter()
                .any(|arg| arg.name == "target" && arg.value == target.as_str()),
            "refusal must name {target}: {refusal:?}"
        );
    }
}

#[test]
fn cli_capability_gate_admits_capable_targets() {
    for target in [
        Target::HirRust,
        Target::HirGo,
        Target::HirTypeScript,
        Target::HirPython,
        Target::HirSwift,
        Target::HirC,
        Target::MirSexp,
    ] {
        if !target.is_available() {
            continue;
        }
        assert!(target.lowers_cli_entry(), "{target} must declare CLI entry lowering");
        let diagnostics = compile_cli(target);
        assert!(
            !refused_by_capability_gate(&diagnostics),
            "{target} must not be refused by the capability gate: {diagnostics:?}"
        );
    }
}
