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
fn regex_catch_payload_is_text() {
    let result = analyze_source_la(
        r#"functio f(textus pat) → textus {
            fac { sit _ r ← pat ↦ regex redde "ok" }
            cape err { redde err }
        }
        incipit {}"#,
    );
    assert!(result.success(), "{:?}", result.diagnostics);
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

#[test]
fn regex_catch_collects_text_and_keeps_other_failures_distinct() {
    use crate::passes::typecheck::caught_union_test::cape_bindings;
    use crate::types::{Primitive, Type};

    let (unit, bindings) = cape_bindings(concat!(
        "functio f(textus pat, ascii wire) {\n",
        "    fac { sit regex r ← pat ↦ regex } cape e { sit textus message ← e }\n",
        "    fac { sit regex r ← wire ↦ regex } cape e { sit textus message ← e }\n",
        "}\n",
    ));
    assert_eq!(bindings.len(), 2);
    for binding in bindings {
        assert!(matches!(
            unit.types.get(binding),
            Type::Primitive(Primitive::String)
        ));
    }
    test_support::assert_rejects_with_id_la(
        concat!(
            "functio fail() ⇥ signatus { iace 1 }\n",
            "functio f(textus pat) {\n",
            "    fac { sit regex r ← pat ↦ regex\n fail() } cape e { nota e.longitudo() }\n",
            "}\n",
        ),
        radix_diagnostics::DiagnosticId::UnionMemberNotCommon,
    );
}

#[test]
fn regex_failure_channel_requires_text_and_rejects_invalid_operands() {
    test_support::assert_accepts_la("functio f(textus p) → regex ⇥ textus { redde p ↦ regex }");
    test_support::assert_rejects_with_id_la(
        "functio f(textus p) → regex ⇥ signatus { redde p ↦ regex }",
        radix_diagnostics::DiagnosticId::ConversionFailureChannelStringRequired,
    );
    test_support::assert_rejects_with_id_la(
        "incipit { sit regex r ← 42 ↦ regex }",
        radix_diagnostics::DiagnosticId::RegexOperandUnsupported,
    );
}

#[test]
fn caught_regex_failure_is_text() {
    let _ = test_support::analyze_ok_la(
        r#"
functio verdict(textus pat) → textus {
    fac {
        pat ↦ regex
        redde "accepted"
    } cape err {
        sit lista<textus> parts ← err.divide(":")
        redde parts[0]
    }
}
incipit {}
"#,
    );
}
