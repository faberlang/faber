//! List windows are admitted only by targets with an explicit lowering or
//! emission path; unsupported targets receive the named
//! `list_window_unsupported_on_target` diagnostic instead of mis-emitting a
//! scalar read or failing with an unnamed error.

use crate::codegen::Target;
use crate::diagnostics::DiagnosticId;
use crate::driver::{Config, ModuleCompileRequest, Session};

// `nota` is a ruled deprecation (W0064); the legs below assert window
// admission, so they ignore that warning rather than another output form.
const SOURCE: &str = "incipit {\n    sit lista<numerus> xs ← [1, 2, 3]\n    nota xs[0‥2]\n}\n";

fn diagnostic_ids(target: Target) -> Vec<DiagnosticId> {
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
        .filter_map(|diagnostic| diagnostic.diagnostic_id)
        .filter(|id| *id != DiagnosticId::IoFormDeprecated)
        .collect()
}

/// The Rust emitter copies the window of any list, so the gate admits it.
#[cfg(feature = "hir-rust")]
#[test]
fn rust_admits_the_list_window() {
    assert!(diagnostic_ids(Target::HirRust).is_empty());
}

#[cfg(feature = "hir-ts")]
#[test]
fn typescript_admits_the_list_window() {
    assert!(diagnostic_ids(Target::HirTypeScript).is_empty());
}

#[cfg(feature = "hir-go")]
#[test]
fn go_admits_the_list_window() {
    assert!(diagnostic_ids(Target::HirGo).is_empty());
}

#[cfg(feature = "hir-swift")]
#[test]
fn swift_admits_the_list_window() {
    assert!(diagnostic_ids(Target::HirSwift).is_empty());
}

#[cfg(feature = "hir-python")]
#[test]
fn python_admits_the_list_window() {
    assert!(diagnostic_ids(Target::HirPython).is_empty());
}

#[cfg(feature = "mir-sexp")]
#[test]
fn sexp_admits_the_list_window() {
    assert!(diagnostic_ids(Target::MirSexp).is_empty());
}

#[cfg(feature = "mir-wasm")]
#[test]
fn wasm_admits_the_list_window_before_emission() {
    assert!(diagnostic_ids(Target::MirWasm).is_empty());
}

#[cfg(feature = "hir-faber")]
#[test]
fn faber_reemit_keeps_the_list_window() {
    assert!(diagnostic_ids(Target::HirFaber).is_empty());
}
