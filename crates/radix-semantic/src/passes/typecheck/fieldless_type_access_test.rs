//! Field access on a built-in type reports a named checker diagnostic.
//!
//! `field_type_from_type` used to fall through to the silent error type, so
//! `1.nonsense`, `"a".length` and `xs.length` passed `faber check` and only
//! failed in MIR and in emitted Rust. Built-in types have methods, not fields;
//! `length` is a method (`length()`). Two exceptions are hard-coded in the same
//! function and pinned here by name: `.nuntius` on `textus`/`ignotum` (the
//! caught-error message) and arbitrary dot-key lookup on map types.
//!
//! Fixtures use latin spellings because the radix unit-test harness compiles
//! bare source without the en-locale lex pack.

use radix_diagnostics::DiagnosticArg;

use crate::test_support;

#[test]
fn unknown_field_on_integer_is_named() {
    test_support::assert_rejects_with_id_and_args_la(
        "functio f(signatus n) → signatus { redde n.nonsense }",
        radix_diagnostics::DiagnosticId::TypeHasNoField,
        &[
            DiagnosticArg::new("member", "nonsense"),
            DiagnosticArg::new("type", "signatus"),
        ],
    );
}

#[test]
fn message_field_on_builtin_fault_families_and_mixed_unions_is_text() {
    test_support::assert_accepts_la(
        "functio f(ConversioFault culpa) → textus {\n    redde culpa.nuntius\n}\n\n\
         functio g(IndexFault ∪ MapFault culpa) → textus {\n    redde culpa.nuntius\n}\n\n\
         functio h(IndexFault ∪ textus culpa) → textus {\n    redde culpa.nuntius\n}\n",
    );
}
