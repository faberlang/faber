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
        "functio f(b8 a) → signatus { redde a ↦ signatus via le }",
    ] {
        test_support::assert_rejects_with_id_la(source, DiagnosticId::BitsViaClauseNotAllowed);
    }
}

#[test]
fn bits_widening_to_int_fits_by_construction_below_64_bits() {
    for source in [
        "functio f(b8 a) → signatus { redde a ↦ signatus }",
        "functio f(bits[63] a) → signatus { redde a ↦ signatus }",
    ] {
        test_support::assert_accepts_la(source);
    }
}

#[test]
fn bits_widening_to_int_at_64_bits_and_above_requires_a_failure_route() {
    test_support::assert_rejects_with_id_la(
        "functio f(b64 a) → signatus { redde a ↦ signatus }",
        DiagnosticId::FailableConversionRequiresHandler,
    );
    test_support::assert_rejects_with_id_la(
        "functio f(bits[129] a) → signatus { redde a ↦ signatus }",
        DiagnosticId::FailableConversionRequiresHandler,
    );
    for source in [
        "functio f(b64 a) → signatus { redde (a ↦ signatus ⊥ 0) }",
        "functio f(bits[129] a) → signatus { redde (a ↦ signatus ⊥ 0) }",
        "functio f(bits[64] a) → signatus ⇥ textus { redde a ↦ signatus }",
    ] {
        test_support::assert_accepts_la(source);
    }
}

#[test]
fn bits_widening_symbolic_unsigned_proves_direction() {
    test_support::assert_accepts_la(
        "functio f<magnitudo W>(bits[W] a) → insignatus[W + 1] { redde a ↦ insignatus[W + 1] }",
    );
    test_support::assert_rejects_with_id_la(
        "functio f<magnitudo W>(bits[W + 1] a) → insignatus[W] { redde a ↦ insignatus[W] }",
        DiagnosticId::BitsConversionWidthMismatch,
    );
}

#[test]
fn generic_bits_to_int_checks_each_specialization() {
    for (generic, argument, witness) in [
        ("bits B", "B", "bits[{width}]"),
        ("magnitudo W", "bits[W]", "magnitudo {width}"),
        ("magnitudo W", "bits[W + 1]", "magnitudo {previous}"),
    ] {
        for (width, body, channel, expected) in [
            (63, "redde a ↦ signatus", "", None),
            (
                64,
                "redde a ↦ signatus",
                "",
                Some(DiagnosticId::FailableConversionRequiresHandler),
            ),
            (64, "redde (a ↦ signatus ⊥ 0)", "", None),
            (64, "redde a ↦ signatus", " ⇥ textus", None),
            (63, "redde a ↦ signatus", " ⇥ signatus", None),
            (
                64,
                "redde a ↦ signatus",
                " ⇥ signatus",
                Some(DiagnosticId::ConversionFailureChannelFaultRequired),
            ),
            (
                64,
                "sit _ r ← capta { a ↦ signatus }\n nota r\n redde 0",
                "",
                None,
            ),
            (
                64,
                "fac { redde a ↦ signatus } cape err { redde 0 }",
                "",
                None,
            ),
            (
                64,
                "fac { nota a ↦ signatus } cape err { }\n redde a ↦ signatus",
                "",
                Some(DiagnosticId::FailableConversionRequiresHandler),
            ),
        ] {
            let witness = witness
                .replace("{width}", &width.to_string())
                .replace("{previous}", &(width - 1).to_string());
            let caller_channel = if channel == " ⇥ signatus" {
                " ⇥ signatus"
            } else {
                " ⇥ textus"
            };
            let source = format!(
                "functio g<{generic}>({argument} a) → signatus{channel} {{ {body} }}\nfunctio caller(bits[{width}] a) → signatus{caller_channel} {{ redde g<{witness}>(a) }}"
            );
            let mut fixture = test_support::analyze_source_la(&source);
            assert!(
                fixture.result.is_ok(),
                "definition: {source}\n{:?}",
                fixture.result.diagnostics
            );
            if body.contains("capta") {
                assert!(
                    !fixture.result.diagnostics.iter().any(
                        |d| d.diagnostic_id == Some(DiagnosticId::WarnTrapErrorChannelEmpty036)
                    ),
                    "trap must collect the deferred text failure: {:?}",
                    fixture.result.diagnostics
                );
            }
            let mut hir = fixture.result.hir.take().unwrap();
            let report = crate::passes::numeric_specialize::materialize_checked(
                &mut hir,
                &mut fixture.result.radix_lanes,
                &mut fixture.result.types,
                &mut fixture.interner,
                &fixture.result.resolver,
                None,
                &fixture.result.local_constant_facts,
                &[],
                if generic == "bits B" {
                    crate::passes::air_specialize::SpecializationSelector::NumericHost
                } else {
                    crate::passes::air_specialize::SpecializationSelector::SizeOnly
                },
                true,
            );
            match expected {
                None => assert!(
                    report.as_ref().is_ok_and(|r| !r.instance_defs.is_empty()),
                    "{source}\n{report:?}"
                ),
                Some(id) => assert!(
                    report
                        .as_ref()
                        .is_err_and(|errors| errors.iter().any(|e| e.diagnostic_id == Some(id))),
                    "{source}\n{report:?}"
                ),
            }
        }
    }
    for width in [63, 64] {
        let source = format!(
            "@ radix lane \"air\"\nfunctio g<bits B>(B a) → signatus {{ redde a ↦ signatus }}\nfunctio caller(bits[{width}] a) → signatus {{ redde g<bits[{width}]>(a) }}"
        );
        let fixture =
            test_support::analyze_source_for_target_la(&source, radix_target::Target::MirWasm);
        if width == 63 {
            assert!(
                !fixture
                    .diagnostics
                    .iter()
                    .any(|e| e.diagnostic_id
                        == Some(DiagnosticId::FailableConversionRequiresHandler)),
                "{source}\n{:?}",
                fixture.diagnostics
            );
        } else {
            assert!(
                fixture
                    .diagnostics
                    .iter()
                    .any(|e| e.diagnostic_id
                        == Some(DiagnosticId::FailableConversionRequiresHandler)),
                "{source}\n{:?}",
                fixture.diagnostics
            );
        }
    }
    for source in [
        "functio f<bits B>(B a) → signatus { redde a ↦ signatus via le }",
        "functio f<magnitudo W>(bits[W] a) → signatus { redde a ↦ signatus via le }",
    ] {
        test_support::assert_rejects_with_id_la(source, DiagnosticId::BitsViaClauseNotAllowed);
    }
    for source in [
        "functio f<bits B>(signatus a) → B { redde a ↦ B }",
        "functio f<magnitudo W>(signatus a) → bits[W] { redde a ↦ bits[W] }",
        "functio f<bits B>(lista<B> a) → lista<signatus> { redde a ↦ lista<signatus> }",
    ] {
        test_support::assert_rejects_with_id_la(source, DiagnosticId::BitsConversionWidthMismatch);
    }
}

#[test]
fn bits_widening_param_and_symbolic_to_int_are_admitted_at_definition() {
    for source in [
        "functio f<bits B>(B a) → signatus { redde a ↦ signatus }",
        "functio f<bits B>(B a) → signatus { redde (a ↦ signatus ⊥ 0) }",
        "functio f<magnitudo W>(bits[W] a) → signatus { redde a ↦ signatus }",
    ] {
        test_support::assert_accepts_la(source);
    }
    for source in [
        "functio f<bits B>(B a) → fractus { redde a ↦ fractus }",
        "functio f<bits B>(signatus a) → B { redde a ↦ B }",
        "functio f<magnitudo W>(bits[W] a) → fractus { redde a ↦ fractus }",
    ] {
        test_support::assert_rejects_with_id_la(source, DiagnosticId::BitsConversionWidthMismatch);
    }
}
