//! The HIR source emitters reject the type with the named
//! `ledger_type_unsupported_on_target` diagnostic before emission; the Faber
//! source emitter and Cranelift native route support their respective paths.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, ModuleCompileRequest, Session};
use crate::test_support::diagnostic_arg_eq;

const SOURCE: &str = "functio f(tabulae<textus, numerus> a) → tabulae<textus, numerus> { redde a }\nincipit {\n}\n";

fn compile_source(target: Target) -> crate::CompileResult {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    crate::driver::compile(&session, "<test>", SOURCE, ModuleCompileRequest::default())
}

fn assert_refuses_ledger(target: Target) {
    let result = compile_source(target);
    assert!(!result.success(), "{target:?} unexpectedly admitted ledger type");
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
        diagnostic_arg_eq(&result.diagnostics[1], "issue", "ledger_type_unsupported_on_target_not_yet",),
        "{target:?} error args: {:?}",
        result.diagnostics[1].args
    );
}

fn assert_admits_ledger(target: Target) {
    let result = compile_source(target);
    assert!(
        result.success(),
        "{target:?} failed to admit ledger type: {:?}",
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

#[cfg(feature = "hir-rust")]
#[test]
fn rust_emitter_refuses_a_ledger_type() {
    assert_refuses_ledger(Target::HirRust);
}

#[cfg(feature = "hir-go")]
#[test]
fn go_emitter_refuses_a_ledger_type() {
    assert_refuses_ledger(Target::HirGo);
}

#[cfg(feature = "hir-ts")]
#[test]
fn typescript_emitter_refuses_a_ledger_type() {
    assert_refuses_ledger(Target::HirTypeScript);
}

#[cfg(feature = "hir-swift")]
#[test]
fn swift_emitter_refuses_a_ledger_type() {
    assert_refuses_ledger(Target::HirSwift);
}

#[cfg(feature = "mir-clif")]
#[test]
fn clif_backend_admits_a_ledger_type() {
    assert_admits_ledger(Target::MirClif);
}

#[cfg(feature = "hir-faber")]
#[test]
fn faber_emitter_keeps_a_ledger_type() {
    assert_admits_ledger(Target::HirFaber);
}

/// The en spelling `ledger<K, V>` parses and type-checks; an operation on a
/// ledger value that is not admitted by need is refused by name.
#[cfg(feature = "hir-faber")]
fn en_compile(body: &str) -> (bool, Vec<DiagnosticId>) {
    let source = format!("+++\nlocale = \"en\"\n+++\n{body}");
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(Target::HirFaber)
            .with_dev_locale_root(),
    );
    let result = crate::driver::compile(&session, "<test>", &source, ModuleCompileRequest::default());
    let ids = result
        .diagnostics
        .iter()
        .filter_map(|diagnostic| diagnostic.diagnostic_id)
        .collect();
    (result.success(), ids)
}

#[cfg(feature = "hir-faber")]
#[test]
fn en_ledger_spelling_resolves_as_a_parameter_and_a_return_type() {
    let (success, ids) = en_compile("fn f(ledger<string, int> l) → ledger<string, int> {\n    return l\n}\n");
    assert!(success, "diagnostics: {ids:?}");
}

#[cfg(feature = "hir-faber")]
#[test]
fn en_ledger_conversion_is_refused_by_name() {
    let (_, ids) =
        en_compile("fn f(ledger<string, int> l) → ledger<string, int> {\n    return l ↦ ledger<string, int>\n}\n");
    assert!(
        ids.contains(&DiagnosticId::LedgerOperationNotImplemented),
        "diagnostics: {ids:?}"
    );
}
