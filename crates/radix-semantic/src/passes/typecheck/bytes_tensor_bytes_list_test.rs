//! Typecheck pins for the bulk byte decode `list<b8> ↦ tensor<E, [shape]>
//! via le|be` (prior work, bytes retirement slice 2d, ruling B6): every
//! element wider than 8 bits requires the clause, an 8-bit element takes none
//! and refuses one.

use crate::test_support;

#[test]
fn wide_element_with_a_clause_is_accepted() {
    for source in [
        "functio f(lista<b8> a) → tensor<u16, [2]> ⇥ textus { redde a ↦ tensor<u16, [2]> via le }",
        "functio f(lista<b8> a) → tensor<f32, [2]> ⇥ textus { redde a ↦ tensor<f32, [2]> via be }",
    ] {
        test_support::assert_accepts_la(source);
    }
}

#[test]
fn wide_element_without_a_clause_is_refused() {
    for source in [
        "functio f(lista<b8> a) → tensor<u16, [2]> ⇥ textus { redde a ↦ tensor<u16, [2]> }",
        "functio f(lista<b8> a) → tensor<i32, [2]> ⇥ textus { redde a ↦ tensor<i32, [2]> }",
    ] {
        test_support::assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::ListB8ToTensorUnspecified,
        );
    }
}

#[test]
fn eight_bit_element_takes_no_clause() {
    for source in [
        "functio f(lista<b8> a) → tensor<u8, [4]> ⇥ textus { redde a ↦ tensor<u8, [4]> }",
        "functio f(lista<b8> a) → tensor<i8, [4]> ⇥ textus { redde a ↦ tensor<i8, [4]> }",
    ] {
        test_support::assert_accepts_la(source);
    }
}

#[test]
fn eight_bit_element_takes_an_optional_byte_order_clause() {
    for source in [
        "functio f(lista<b8> a) → tensor<u8, [4]> ⇥ textus { redde a ↦ tensor<u8, [4]> via le }",
        "functio f(lista<b8> a) → tensor<i8, [4]> ⇥ textus { redde a ↦ tensor<i8, [4]> via be }",
    ] {
        test_support::assert_accepts_la(source);
    }
}
