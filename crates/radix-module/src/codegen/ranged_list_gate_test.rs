//! Need: a list length range `lista<T, magnitudo lo‥hi>` is applied by the
//! Rust target, the Faber source emitter and the MIR runner. Every other
//! emitter would read the cell as a plain list and drop the range, so each
//! rejects a module that names one with the named
//! `ranged_list_target_unsupported` diagnostic before emission.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, ModuleCompileRequest, Session};
use crate::test_support::diagnostic_arg_eq;

const SOURCE: &str =
    "functio f(lista<numerus, magnitudo 1…∞> a) → lista<numerus, magnitudo 1…∞> { redde a }\nincipit {\n}\n";

fn compile_source(target: Target) -> crate::CompileResult {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    crate::driver::compile(&session, "<test>", SOURCE, ModuleCompileRequest::default())
}

fn assert_refuses_ranged_list(target: Target) {
    let result = compile_source(target);
    assert!(!result.success(), "{target:?} unexpectedly admitted ranged list");
    assert_eq!(
        result
            .diagnostics
            .iter()
            .map(|d| d.diagnostic_id)
            .collect::<Vec<_>>(),
        vec![
            Some(DiagnosticId::WarnUnusedFunction003),
            Some(DiagnosticId::CodegenUnsupportedNotYet),
        ],
        "{target:?} diagnostics: {:?}",
        result.diagnostics
    );
    assert!(
        diagnostic_arg_eq(&result.diagnostics[1], "issue", "ranged_list_target_unsupported_not_yet",),
        "{target:?} error args: {:?}",
        result.diagnostics[1].args
    );
}

fn assert_admits_ranged_list(target: Target) {
    let result = compile_source(target);
    assert!(
        result.success(),
        "{target:?} failed to admit ranged list: {:?}",
        result.diagnostics
    );
    assert_eq!(
        result
            .diagnostics
            .iter()
            .map(|d| d.diagnostic_id)
            .collect::<Vec<_>>(),
        vec![Some(DiagnosticId::WarnUnusedFunction003)],
        "{target:?} diagnostics: {:?}",
        result.diagnostics
    );
}

#[cfg(feature = "hir-go")]
#[test]
fn go_emitter_refuses_a_list_length_range() {
    assert_refuses_ranged_list(Target::HirGo);
}

#[cfg(feature = "hir-ts")]
#[test]
fn typescript_emitter_refuses_a_list_length_range() {
    assert_refuses_ranged_list(Target::HirTypeScript);
}

#[cfg(feature = "hir-swift")]
#[test]
fn swift_emitter_refuses_a_list_length_range() {
    assert_refuses_ranged_list(Target::HirSwift);
}

#[cfg(feature = "hir-rust")]
#[test]
fn rust_emitter_keeps_a_list_length_range() {
    assert_admits_ranged_list(Target::HirRust);
}

#[cfg(feature = "hir-faber")]
#[test]
fn faber_emitter_keeps_a_list_length_range() {
    assert_admits_ranged_list(Target::HirFaber);
}
