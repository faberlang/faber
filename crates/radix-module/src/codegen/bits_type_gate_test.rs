//! Faber and Metal emitters, Rust, Go, TypeScript, Swift, sexp, and the MIR
//! runner preserve raw-bits types. Other targets reject a module that names one
//! with the named `bits_type_unsupported_on_target` diagnostic before emission,
//! instead of printing a placeholder identifier or a plain integer carrier.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, ModuleCompileRequest, Session};
use crate::test_support::diagnostic_arg_eq;

const SOURCE: &str = "functio f(b8 a) → b8 { redde a }\nincipit {\n}\n";

fn diagnostics(target: Target) -> Vec<(String, String)> {
    let session = Session::new(
        Config::default()
            .with_latin_locale()
            .with_target(target)
            .with_dev_locale_root(),
    );
    let result = crate::driver::compile(&session, "<test>", SOURCE, ModuleCompileRequest::default());
    result
        .diagnostics
        .iter()
        .filter(|diagnostic| {
            diagnostic.diagnostic_id == Some(DiagnosticId::CodegenUnsupportedNotYet)
                && diagnostic_arg_eq(diagnostic, "issue", "bits_type_unsupported_on_target_not_yet")
        })
        .map(|diagnostic| {
            let value = |name: &str| {
                diagnostic
                    .args
                    .iter()
                    .find(|arg| arg.name == name)
                    .map(|arg| arg.value.clone())
                    .unwrap_or_default()
            };
            (value("type"), value("target"))
        })
        .collect()
}

fn assert_rejected(target: Target, spelled: &str) {
    let found = diagnostics(target);
    assert_eq!(
        found,
        vec![("b8".to_owned(), spelled.to_owned())],
        "{target:?} did not reject b8 with the named diagnostic"
    );
}

#[cfg(feature = "hir-faber")]
#[test]
fn faber_source_emitter_keeps_bits() {
    assert_eq!(diagnostics(Target::HirFaber), Vec::<(String, String)>::new());
}
