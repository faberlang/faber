#![cfg(feature = "private-tests")]
//! Typecheck pins for same-width `bN ↔ uN` conversions (prior work, unit
//! 1.4a, C2 and C3): accepted without a `via` clause, scalars and lists, at
//! the same width as `uN`, `iN` and the IEEE floats; the zero-extending
//! `bN ↦ uM` / `bN ↦ int` rows live in `bits_widening_test`, and every other
//! pairing is a named refusal.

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
        "functio f(b16 a) → u8 { redde a ↦ u8 }",
        "functio f(u32 a) → b64 { redde a ↦ b64 }",
        "functio f(b8 a) → b16 { redde a ↦ b16 }",
        "functio f(lista<b8> a) → lista<signatus> { redde a ↦ lista<signatus> }",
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

#[test]
fn decimal_d64_exact_width_bits_bitcasts_accept_and_mismatched_widths_refuse() {
    for source in [
        "functio f(d64 x) → b64 { redde x ↦ b64 }",
        "functio f(b64 x) → d64 { redde x ↦ d64 }",
        "functio f(d64 x) → bits[64] { redde x ↦ bits[64] }",
        "functio f(bits[64] x) → d64 { redde x ↦ d64 }",
        "functio g<bits B>(d64 x) → d64 {\n    sit B r ← x ↦ B\n    redde r ↦ d64\n}\nfunctio caller(d64 x) → d64 { redde g<b64>(x) }",
        "functio g<bits B>(d64 x) → d64 {\n    sit B r ← x ↦ B\n    redde r ↦ d64\n}\nfunctio caller(d64 x) → d64 { redde g<bits[64]>(x) }",
        "functio sym_d64<magnitudo W>(d64 x) → bits[(W - W) + 64] { redde x ↦ bits[(W - W) + 64] }",
    ] {
        test_support::assert_accepts_la(source);
    }

    for source in [
        "functio f(d64 x) → b32 { redde x ↦ b32 }",
        "functio f(b32 x) → d64 { redde x ↦ d64 }",
        "functio f(d64 x) → bits[32] { redde x ↦ bits[32] }",
        "functio f(bits[16] x) → d64 { redde x ↦ d64 }",
        "functio sym_bad<magnitudo W>(d64 x) → bits[W] { redde x ↦ bits[W] }",
    ] {
        test_support::assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch,
        );
    }

    let mut ok_fixture = test_support::analyze_source_la(
        "functio g<bits B>(d64 x) → d64 {\n    sit B r ← x ↦ B\n    redde r ↦ d64\n}\nfunctio caller(d64 x) → d64 { redde g<b64>(x) }",
    );
    assert!(
        ok_fixture.result.is_ok(),
        "expected d64 <-> b64 generic analysis to succeed, got: {:?}",
        ok_fixture.result.diagnostics
    );
    let mut ok_hir = ok_fixture.result.hir.take().expect("hir");
    crate::passes::numeric_specialize::specialize(
        &mut ok_hir,
        &ok_fixture.result.resolver,
        &mut ok_fixture.result.radix_lanes,
        &mut ok_fixture.result.types,
        &mut ok_fixture.interner,
        &ok_fixture.result.local_constant_facts,
    )
    .expect("d64 <-> b64 generic instantiation must specialize cleanly");

    let mut bad_fixture = test_support::analyze_source_la(
        "functio g<bits B>(d64 x) → B { redde x ↦ B }\nfunctio caller(d64 x) → b32 { redde g<b32>(x) }",
    );
    assert!(
        bad_fixture.result.is_ok(),
        "generic definition itself is width-parametric, got: {:?}",
        bad_fixture.result.diagnostics
    );
    let mut bad_hir = bad_fixture.result.hir.take().expect("hir");
    let errors = crate::passes::numeric_specialize::specialize(
        &mut bad_hir,
        &bad_fixture.result.resolver,
        &mut bad_fixture.result.radix_lanes,
        &mut bad_fixture.result.types,
        &mut bad_fixture.interner,
        &bad_fixture.result.local_constant_facts,
    )
    .expect_err("d64 -> b32 generic instantiation must be refused");
    assert!(
        errors.iter().any(|err| {
            err.is_error()
                && err.diagnostic_id
                    == Some(radix_diagnostics::DiagnosticId::BitsConversionWidthMismatch)
        }),
        "expected BitsConversionWidthMismatch for d64 -> b32 generic instantiation, got: {errors:?}"
    );
}

#[test]
fn same_width_bits_to_signed_int_is_infallible_without_handler() {
    for source in [
        "functio f(b8 a) → i8 { redde a ↦ i8 }",
        "functio f(b16 a) → i16 { redde a ↦ i16 }",
        "functio f(b32 a) → i32 { redde a ↦ i32 }",
        "functio f(b64 a) → i64 { redde a ↦ i64 }",
    ] {
        test_support::assert_accepts_la(source);
    }
}

#[test]
fn a_two_word_scalar_bitcasts_to_u64_without_a_via_clause() {
    test_support::assert_accepts_la("functio f(verba[2] a) → u64 { redde a ↦ u64 }");
}

#[test]
fn a_two_word_scalar_to_bytes_still_requires_a_via_clause() {
    test_support::assert_rejects_with_id_la(
        "functio f(verba[2] a) → lista<b8> { redde a ↦ lista<b8> }",
        radix_diagnostics::DiagnosticId::BitsViaClauseRequired,
    );
    test_support::assert_accepts_la(
        "functio f(verba[2] a) → lista<b8> { redde a ↦ lista<b8> via le }",
    );
}

/// The corpus cases `conversio-matrix/list-b8-to-list-float-via-le-accepts` and
/// `conversio-matrix/list-float-to-list-b64-accepts` are `check_only` accept cases: each exact
/// source passes the checker under the `en` pack its frontmatter declares, with no error.
#[test]
fn float_list_conversion_corpus_fixtures_are_accepted_under_the_en_pack() {
    for fixture in [
        include_str!(
            "../../../../../corpus/behavior/conversio-matrix/list-b8-to-list-float-via-le-accepts/main.fab"
        ),
        include_str!(
            "../../../../../corpus/behavior/conversio-matrix/list-float-to-list-b64-accepts/main.fab"
        ),
    ] {
        let source = fixture.split_once("+++ faber\n").expect("faber section").1;
        let mut config = crate::PassConfig::for_target(crate::Target::HirRust);
        config.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .expect("load en pack"),
        );
        let result = test_support::analyze_source_with_config(source, config);
        assert!(result.success(), "{source}: {:?}", result.diagnostics);
    }
}
