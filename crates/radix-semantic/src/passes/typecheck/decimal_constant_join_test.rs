//! F9 ruling 30 (dec2): an untyped constant beside a `d64` operand, in a
//! comparison, or in a `d64` slot joins the decimal family by exact value.
//! It needs at most 8 fractional digits and must lie in the `d64` range; a
//! typed integer or float operand beside `d64` still needs `↦`.

use crate::test_support::{assert_accepts_la, assert_rejects_with_id_la};

const D: &str = "d64";

fn body(text: &str) -> String {
    format!("functio f({D} d) → {D} {{ {text} }}")
}

fn compare(text: &str) -> String {
    format!("functio f({D} d) → bivalens {{ {text} }}")
}

#[test]
fn decimal_literal_beside_d64_joins() {
    assert_accepts_la(&body("redde d + 0.1"));
    assert_accepts_la(&body("redde d - 0.1"));
    assert_accepts_la(&body("redde 0.1 + d"));
    assert_accepts_la(&body("redde d * 2.0"));
    assert_accepts_la(&body("redde d / 0.5"));
}

#[test]
fn integer_constant_beside_d64_joins() {
    assert_accepts_la(&body("redde d + 1"));
    assert_accepts_la(&body("redde d * 2"));
    assert_accepts_la(&body("redde d / 2"));
    assert_accepts_la(&body("redde 2 * d"));
    assert_accepts_la(&body("redde d + -1"));
}

#[test]
fn integer_constant_fills_a_d64_slot() {
    assert_accepts_la(&format!("incipit {{ sit {D} e ← 5 }}"));
    assert_accepts_la(&format!("incipit {{ sit {D} e ← -5 }}"));
    assert_accepts_la(&format!("incipit {{ sit {D} e ← 1 + 2 }}"));
}

#[test]
fn decimal_constant_arithmetic_fills_a_d64_slot() {
    assert_accepts_la(&format!("incipit {{ sit {D} e ← 0.1 + 0.2 }}"));
}

#[test]
fn constant_joins_in_comparisons() {
    for op in ["≺", "≻", "≼", "≽", "≅", "≇", "≈", "≉"] {
        assert_accepts_la(&compare(&format!("redde d {op} 0.1")));
    }
    assert_accepts_la(&compare("redde d ≅ 4"));
    assert_accepts_la(&compare("redde 4.2 ≅ d"));
}

#[test]
fn constant_beside_d64_is_checked_for_fraction_digits() {
    assert_rejects_with_id_la(
        &body("redde d + 0.123456789"),
        radix_diagnostics::DiagnosticId::DecimalLiteralOutOfRange,
    );
    assert_rejects_with_id_la(
        &body("redde d * 0.123456789"),
        radix_diagnostics::DiagnosticId::DecimalLiteralOutOfRange,
    );
    assert_rejects_with_id_la(
        &compare("redde d ≅ 0.123456789"),
        radix_diagnostics::DiagnosticId::DecimalLiteralOutOfRange,
    );
}

#[test]
fn constant_beside_d64_is_checked_for_range() {
    assert_rejects_with_id_la(
        &body("redde d + 92233720369"),
        radix_diagnostics::DiagnosticId::DecimalLiteralOutOfRange,
    );
    assert_rejects_with_id_la(
        &format!("incipit {{ sit {D} e ← 92233720369 }}"),
        radix_diagnostics::DiagnosticId::DecimalLiteralOutOfRange,
    );
    assert_accepts_la(&format!("incipit {{ sit {D} e ← 92233720368 }}"));
}

#[test]
fn typed_operands_beside_d64_still_need_conversion() {
    assert_rejects_with_id_la(
        &format!("functio f({D} d, signatus n) → {D} {{ redde d + n }}"),
        radix_diagnostics::DiagnosticId::NumericFamilyCrossingRequiresConversion,
    );
    assert_rejects_with_id_la(
        &format!("functio f({D} d, fractus x) → {D} {{ redde d + x }}"),
        radix_diagnostics::DiagnosticId::NumericFamilyCrossingRequiresConversion,
    );
}

#[test]
fn explicit_conversion_still_accepts() {
    assert_accepts_la(&format!("incipit {{ sit {D} e ← 5 ↦ {D} }}"));
}

#[test]
fn out_of_range_integer_constant_beside_narrow_decimal_compares_cross_family() {
    assert_accepts_la("functio f(decimalis[8, 2] x) → bivalens { redde x ≺ 2 }");
    assert_accepts_la("functio f(decimalis[8, 2] x) → bivalens { redde 2 ≻ x }");
    assert_accepts_la("functio f(decimalis[8, 2] x) → bivalens { redde x ≅ 5 }");
    assert_accepts_la("functio f(decimalis[8, 2] x) → bivalens { redde x ≻ -2 }");
    assert_accepts_la("functio f(decimalis[8, 2] x) → bivalens { redde x ≅ 1 }");
}
