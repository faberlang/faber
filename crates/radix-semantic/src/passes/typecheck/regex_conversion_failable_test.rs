//! `↦ regex` is a failable conversion (RX-2a, operator ruling RD-1).
//!
//! An invalid pattern fails to compile at run time, so the conversion follows
//! the ordinary text failure channel: outside `main` it needs a handler
//! (`fac`/`cape`, `capta`, or a function declaring `⇥ textus`); `main` is
//! exempt; `⊥` stays rejected because `regex` has no value to recover with.
//! Literal and dynamic sources take the same path (no literal fold, no
//! pattern length cap). Assertions are structured (code, issue, args).

use crate::test_support::{self, analyze_source_la};

const ISSUE: &str = "failable_conversio_requires_handler";

fn arg<'a>(err: &'a crate::SemanticError, name: &str) -> Option<&'a str> {
    err.args
        .iter()
        .find(|arg| arg.name == name)
        .map(|arg| arg.value.as_str())
}

fn assert_unhandled(source: &str, expected_source: &str) {
    let result = analyze_source_la(source);
    let err = result
        .diagnostics
        .iter()
        .find(|err| {
            err.is_error()
                && (err).diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler)
        })
        .unwrap_or_else(|| panic!("expected {ISSUE}, got {:?}", result.diagnostics));
    assert_eq!(err.kind, crate::SemanticErrorKind::OperandTypesInvalid); // SEM011
    assert_eq!(arg(err, "source"), Some(expected_source));
    assert_eq!(arg(err, "target"), Some("regex"));
    assert!(test_support::args_have_no_legacy_message(&err.args));
}

#[test]
fn dynamic_pattern_in_plain_function_requires_handler() {
    assert_unhandled(
        "functio f(textus pat) → regex { redde pat ↦ regex }",
        "textus",
    );
}

#[test]
fn literal_pattern_in_plain_function_requires_handler() {
    assert_unhandled(r#"functio f() → regex { redde "\\d+" ↦ regex }"#, "textus");
}
