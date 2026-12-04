//! `÷` true division (d11-6 ruling 15) and cross-family comparison
//! (ruling 22) typecheck probes.

use crate::test_support;
use crate::test_support::assert_accepts_la;

#[test]
fn cross_family_comparison_is_accepted() {
    for (lhs, rhs) in [
        ("numerus", "f64"),
        ("u8", "f32"),
        ("d64", "f64"),
        ("d64", "numerus"),
        ("f32", "i64"),
        ("f64", "d64"),
    ] {
        for glyph in ["≺", "≻", "≼", "≽", "≅", "≇", "≈", "≉"] {
            assert_accepts_la(&format!(
                "functio p({lhs} a, {rhs} b) → bivalens {{ redde a {glyph} b }}"
            ));
        }
    }
}

#[test]
fn a_wide_quotient_rounds_into_an_f32_return_slot() {
    // The quotient keeps the operand width (f64); the return store rounds it to f32.
    assert_accepts_la("functio p(f64 a, f64 b) → f32 { redde a ÷ b }");
    assert_accepts_la("functio p(numerus a, numerus b) → f32 { redde a ÷ b }");
}

#[test]
fn a_wide_quotient_does_not_store_into_an_integer_return_slot() {
    test_support::assert_rejects_with_id_la(
        "functio p(numerus a, numerus b) → numerus { redde a ÷ b }",
        radix_diagnostics::DiagnosticId::ReturnTypeMismatch,
    );
}
