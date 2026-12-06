//! Concrete empty error channels must agree at declarations and call sites.

use super::test_support::analyze_source_la;
use radix_diagnostics::DiagnosticId;
use radix_hir::HirItemKind;

#[test]
fn empty_channel_is_infallible_in_hir_and_at_call_site() {
    let result = analyze_source_la(
        "functio value() → numerus ⇥ numquam { redde 42 }\n\
         functio caller() → numerus { redde value() }\n",
    );
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let hir = result.hir.as_ref().expect("checked module");
    let function = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) => Some(f),
            _ => None,
        })
        .expect("function");
    assert_eq!(function.err_ty, None);
}

#[test]
fn empty_channel_still_rejects_throw_and_nonempty_needs_handler() {
    for source in [
        "functio f() → numerus ⇥ numquam { iace \"x\" }\n",
        "functio f() → numerus ⇥ textus { iace \"x\" }\nfunctio g() → numerus { redde f() }\n",
    ] {
        let result = analyze_source_la(source);
        assert!(result.diagnostics.iter().any(|d| d.is_error()), "{source}");
    }
    let result = analyze_source_la(
        "functio f() → numerus ⇥ textus { iace \"x\" }\nfunctio g() → numerus { redde f() }\n",
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::FailableCallRequiresHandler)),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn alias_to_empty_channel_is_infallible() {
    let result = analyze_source_la(
        "typus Empty = numquam\nfunctio value() → numerus ⇥ Empty { redde 42 }\nfunctio caller() → numerus { redde value() }\n",
    );
    assert!(result.is_ok(), "{:?}", result.diagnostics);
    let hir = result.hir.as_ref().unwrap();
    let function = hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            HirItemKind::Function(f) => Some(f),
            _ => None,
        })
        .unwrap();
    assert_eq!(function.err_ty, None);
}

#[test]
fn open_error_parameter_is_not_empty() {
    let result = analyze_source_la(
        "functio f<E>() → numerus ⇥ E { redde 1 }\nfunctio g() → numerus { redde f<textus>() }\n",
    );
    assert!(
        result
            .diagnostics
            .iter()
            .any(|d| d.diagnostic_id == Some(DiagnosticId::FailableCallRequiresHandler)),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn omitted_and_empty_channel_reject_throw_with_same_diagnostic() {
    for channel in ["", " ⇥ numquam"] {
        let source = format!("functio f() → numerus{channel} {{ iace \"x\" }}\n");
        let result = analyze_source_la(&source);
        assert!(
            result
                .diagnostics
                .iter()
                .any(|d| d.diagnostic_id == Some(DiagnosticId::ThrowRequiresAlternateExit)),
            "{:?}",
            result.diagnostics
        );
    }
}
