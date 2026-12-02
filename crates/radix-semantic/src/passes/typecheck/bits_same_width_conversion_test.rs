//! Typecheck pins for same-width `bN ↔ uN` conversions (need, unit
//! 1.4a, C2 and C3): accepted without a `via` clause, scalars and lists, at
//! the same width as `uN`, `iN` and the IEEE floats; every other pairing is a
//! named refusal.

use crate::test_support;

#[test]
fn bare_float_list_views_obey_width_and_hint_rules() {
    for source in [
        "functio f(lista<b64> a) → lista<fractus> { redde a ↦ lista<fractus> }",
        "functio f(lista<fractus> a) → lista<b64> { redde a ↦ lista<b64> }",
    ] {
        test_support::assert_accepts_la(source);
    }
    test_support::assert_rejects_with_id_la(
        "functio f(lista<b32> a) → lista<fractus> { redde a ↦ lista<fractus> }",
        radix_diagnostics::DiagnosticId::BitsViaClauseRequired,
    );
    test_support::assert_rejects_with_id_la(
        "functio f(lista<fractus> a) → lista<b64> { redde a ↦ lista<b64> via le }",
        radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed,
    );
}

#[test]
fn width_change_is_a_named_refusal() {
    for source in [
        "functio f(b8 a) → u16 { redde a ↦ u16 }",
        "functio f(b16 a) → u8 { redde a ↦ u8 }",
        "functio f(u32 a) → b64 { redde a ↦ b64 }",
        "functio f(b8 a) → numerus { redde a ↦ numerus }",
        "functio f(b8 a) → b16 { redde a ↦ b16 }",
        "functio f(lista<b8> a) → lista<numerus> { redde a ↦ lista<numerus> }",
    ] {
        test_support::assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
        );
    }
}

#[test]
fn signed_and_float_width_mismatch_is_a_named_refusal() {
    for source in [
        "functio f(b8 a) → i16 { redde a ↦ i16 }",
        "functio f(i32 a) → b64 { redde a ↦ b64 }",
        "functio f(b16 a) → f32 { redde a ↦ f32 }",
        "functio f(b32 a) → f64 { redde a ↦ f64 }",
        "functio f(b8 a) → f16 { redde a ↦ f16 }",
        "functio f(f64 a) → b32 { redde a ↦ b32 }",
        "functio f(f16 a) → b8 { redde a ↦ b8 }",
    ] {
        test_support::assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
        );
    }
}

#[test]
fn list_width_change_without_a_clause_is_a_named_refusal() {
    for source in [
        "functio f(lista<b8> a) → lista<b16> { redde a ↦ lista<b16> }",
        "functio f(lista<b8> a) → lista<u16> { redde a ↦ lista<u16> }",
        "functio f(lista<b16> a) → lista<b8> { redde a ↦ lista<b8> }",
        "functio f(lista<u32> a) → lista<b8> { redde a ↦ lista<b8> }",
    ] {
        test_support::assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::BitsViaClauseRequired,
        );
    }
}

#[test]
fn list_width_change_with_a_byte_order_clause_is_accepted() {
    for source in [
        "functio f(lista<b8> a) → lista<u16> { redde a ↦ lista<u16> via le }",
        "functio f(lista<b8> a) → lista<i32> { redde a ↦ lista<i32> via be }",
        "functio f(lista<b8> a) → lista<f32> { redde a ↦ lista<f32> via le }",
        "functio f(lista<b8> a) → lista<b16> { redde a ↦ lista<b16> via be }",
        "functio f(lista<b16> a) → lista<b8> { redde a ↦ lista<b8> via le }",
        "functio f(lista<u16> a) → lista<b8> { redde a ↦ lista<b8> via le }",
    ] {
        test_support::assert_accepts_la(source);
    }
}

#[test]
fn byte_order_clause_on_an_eight_bit_list_element_is_an_optional_no_op() {
    for source in [
        "functio f(lista<b8> a) → lista<u8> { redde a ↦ lista<u8> via le }",
        "functio f(lista<b8> a) → lista<i8> { redde a ↦ lista<i8> via be }",
        "functio f(lista<u8> a) → lista<b8> { redde a ↦ lista<b8> via be }",
        "functio f(lista<i8> a) → lista<b8> { redde a ↦ lista<b8> via le }",
        "functio f(lista<b8> a) → lista<b8> { redde a ↦ lista<b8> via le }",
    ] {
        test_support::assert_accepts_la(source);
    }
}

#[test]
fn byte_order_clause_on_a_wider_same_width_list_element_is_refused() {
    for source in [
        "functio f(lista<b16> a) → lista<u16> { redde a ↦ lista<u16> via le }",
        "functio f(lista<u32> a) → lista<b32> { redde a ↦ lista<b32> via be }",
        "functio f(lista<b64> a) → lista<b64> { redde a ↦ lista<b64> via le }",
    ] {
        test_support::assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed,
        );
    }
}

#[test]
fn non_byte_order_clause_on_an_eight_bit_row_is_refused() {
    for source in [
        "functio f(lista<b8> a) → lista<u8> { redde a ↦ lista<u8> via hex }",
        "functio f(lista<b8> a) → tensor<u8, [2]> ⇥ textus { redde a ↦ tensor<u8, [2]> via hex }",
        "functio f(tensor<u8, [2]> t) → lista<b8> { redde t ↦ lista<b8> via hex }",
    ] {
        test_support::assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::BitsViaClauseNotAllowed,
        );
    }
}
