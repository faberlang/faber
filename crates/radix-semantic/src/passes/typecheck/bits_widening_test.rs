//! Typecheck pins (la pack: `insignatus[W]` / `signatus[W]`) for the ruled
//! zero-extending `bN ↦ uM` (`M ≥ N`) and
//! `bN ↦ int` conversions: admitted directly as value conversions, while
//! signed width changes, unsigned narrowing, mismatched float bitcasts and
//! scalar `via` clauses stay named refusals.

use crate::test_support;
use radix_diagnostics::DiagnosticId;

#[test]
fn bits_widening_to_equal_or_wider_unsigned_is_admitted() {
    for source in [
        "functio f(b8 a) → u8 { redde a ↦ u8 }",
        "functio f(b8 a) → u16 { redde a ↦ u16 }",
        "functio f(b16 a) → u32 { redde a ↦ u32 }",
        "functio f(b32 a) → u64 { redde a ↦ u64 }",
        "functio f(bits[7] a) → insignatus[7] { redde a ↦ insignatus[7] }",
        "functio f(bits[7] a) → insignatus[24] { redde a ↦ insignatus[24] }",
        "functio f(bits[63] a) → insignatus[64] { redde a ↦ insignatus[64] }",
        "functio f(bits[64] a) → insignatus[65] { redde a ↦ insignatus[65] }",
        "functio f(bits[128] a) → insignatus[129] { redde a ↦ insignatus[129] }",
        "functio f(b8 a) → insignatus[129] { redde a ↦ insignatus[129] }",
    ] {
        test_support::assert_accepts_la(source);
    }
}

#[test]
fn bits_widening_unsigned_narrowing_signed_and_float_rows_stay_refused() {
    for source in [
        "functio f(b16 a) → insignatus[8] { redde a ↦ insignatus[8] }",
        "functio f(bits[24] a) → insignatus[7] { redde a ↦ insignatus[7] }",
        "functio f(bits[65] a) → insignatus[64] { redde a ↦ insignatus[64] }",
        "functio f(bits[129] a) → insignatus[128] { redde a ↦ insignatus[128] }",
        "functio f(b8 a) → i16 { redde a ↦ i16 }",
        "functio f(bits[8] a) → signatus[24] { redde a ↦ signatus[24] }",
        "functio f(i64 a) → bits[65] { redde a ↦ bits[65] }",
        "functio f(b16 a) → f32 { redde a ↦ f32 }",
        "functio f(u16 a) → bits[32] { redde a ↦ bits[32] }",
        "functio f(b8 a) → fractus { redde a ↦ fractus }",
    ] {
        test_support::assert_rejects_with_id_la(source, DiagnosticId::BitsConversionWidthMismatch);
    }
    test_support::assert_rejects_with_id_la(
        "functio f(lista<b8> a) → lista<u16> { redde a ↦ lista<u16> }",
        DiagnosticId::BitsViaClauseRequired,
    );
}

#[test]
fn bits_widening_with_a_scalar_via_clause_is_refused() {
    for source in [
        "functio f(b8 a) → u16 { redde a ↦ u16 via le }",
        "functio f(b8 a) → numerus { redde a ↦ numerus via le }",
    ] {
        test_support::assert_rejects_with_id_la(source, DiagnosticId::BitsViaClauseNotAllowed);
    }
}

#[test]
fn bits_widening_to_int_fits_by_construction_below_64_bits() {
    for source in [
        "functio f(b8 a) → numerus { redde a ↦ numerus }",
        "functio f(bits[63] a) → numerus { redde a ↦ numerus }",
    ] {
        test_support::assert_accepts_la(source);
    }
}

#[test]
fn bits_widening_to_int_at_64_bits_and_above_requires_a_failure_route() {
    test_support::assert_rejects_with_id_la(
        "functio f(b64 a) → numerus { redde a ↦ numerus }",
        DiagnosticId::FailableConversionRequiresHandler,
    );
    test_support::assert_rejects_with_id_la(
        "functio f(bits[129] a) → numerus { redde a ↦ numerus }",
        DiagnosticId::FailableConversionRequiresHandler,
    );
    for source in [
        "functio f(b64 a) → numerus { redde (a ↦ numerus ⊥ 0) }",
        "functio f(bits[129] a) → numerus { redde (a ↦ numerus ⊥ 0) }",
        "functio f(bits[64] a) → numerus ⇥ textus { redde a ↦ numerus }",
    ] {
        test_support::assert_accepts_la(source);
    }
}
