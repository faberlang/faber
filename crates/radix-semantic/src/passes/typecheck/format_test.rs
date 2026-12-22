//! Pass-2 validation of the `¶` format operator (DECISIONS design note–design note).
//!
//! The spec is checked against the left side's type: numbers take the full
//! pattern, `textus` takes fill/align/width/truncate, `instans` takes only the
//! named presets. `¶` is closed to built-in types; `d64` takes the float
//! parts, the radix kinds stay refused and `e` is admitted (operator ruling
//! 2026-10-17).

use crate::test_support;
use radix_diagnostics::DiagnosticArg;

#[test]
fn radix_kind_on_float_is_rejected_by_part() {
    test_support::assert_rejects_with_id_and_args_la(
        "functio f(fractus x) → textus { redde x ¶ \"x\" }",
        radix_diagnostics::DiagnosticId::FormatSpecPartInvalid,
        &[DiagnosticArg::new("part", "kind")],
    );
}

#[test]
fn sign_on_text_is_rejected_by_part() {
    test_support::assert_rejects_with_id_and_args_la(
        "functio f(textus s) → textus { redde s ¶ \"+5\" }",
        radix_diagnostics::DiagnosticId::FormatSpecPartInvalid,
        &[DiagnosticArg::new("part", "sign")],
    );
}

#[test]
fn precision_with_radix_kind_is_rejected() {
    test_support::assert_rejects_with_id_and_args_la(
        "functio f(signatus n) → textus { redde n ¶ \".2x\" }",
        radix_diagnostics::DiagnosticId::FormatSpecPartInvalid,
        &[DiagnosticArg::new("part", "precision")],
    );
}

#[test]
fn decimal_rejects_every_kind_by_part() {
    for kind in ["x", "b", "o"] {
        let source = format!("functio f(d64 d) → textus {{ redde d ¶ \"{kind}\" }}");
        test_support::assert_rejects_with_id_and_args_la(
            &source,
            radix_diagnostics::DiagnosticId::FormatSpecPartInvalid,
            &[DiagnosticArg::new("part", "kind")],
        );
    }
}

#[test]
fn decimal_zero_and_align_do_not_combine() {
    test_support::assert_rejects_with_id_and_args_la(
        "functio f(d64 d) → textus { redde d ¶ \"<05\" }",
        radix_diagnostics::DiagnosticId::FormatSpecPartInvalid,
        &[DiagnosticArg::new("part", "zero")],
    );
}
