use crate::test_support;

#[test]
fn complex_tensor_bytes_both_directions_and_orders() {
    for source in [
        "functio f(lista<b8> a) → tensor<cf32, [2]> ⇥ textus { redde a ↦ tensor<cf32, [2]> via le }",
        "functio f(lista<b8> a) → tensor<cf64, [2]> ⇥ textus { redde a ↦ tensor<cf64, [2]> via be }",
        "functio f(tensor<cf32, [2]> a) → lista<b8> ⇥ textus { redde a ↦ lista<b8> via be }",
        "functio f(tensor<cf64, [2]> a) → lista<b8> ⇥ textus { redde a ↦ lista<b8> via le }",
    ] {
        test_support::assert_accepts_la(source);
    }
}

#[test]
fn complex_tensor_bytes_refuse_missing_hint_and_unaligned_components() {
    for source in [
        "functio f(lista<b8> a) → tensor<cf32, [2]> ⇥ textus { redde a ↦ tensor<cf32, [2]> }",
        "functio f(tensor<cf32, [2]> a) → lista<b8> ⇥ textus { redde a ↦ lista<b8> }",
    ] {
        test_support::assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::ComplexEndianHintRequired,
        );
    }
    test_support::assert_rejects_with_id_la(
        "functio f(lista<b8> a) → tensor<complexus<fractus[4, 7]>, [2]> ⇥ textus { redde a ↦ tensor<complexus<fractus[4, 7]>, [2]> via le }",
        radix_diagnostics::DiagnosticId::ComplexEndianWidthUnsupported,
    );
}

#[test]
fn complex_bounded_byte_buffer_sources_are_not_admitted() {
    for source in [
        "functio f(lista<b8, magnitudo 8> a) → tensor<cf32, [2]> ⇥ textus { redde a ↦ tensor<cf32, [2]> via le }",
        "functio f(lista<b8, magnitudo 1 … 8> a) → tensor<cf32, [2]> ⇥ textus { redde a ↦ tensor<cf32, [2]> via le }",
        "functio f(tensor<cf32, [2]> a) → lista<b8, magnitudo 1 … 8> ⇥ textus { redde a ↦ lista<b8, magnitudo 1 … 8> }",
    ] {
        test_support::assert_rejects_with_id_la(
            source,
            radix_diagnostics::DiagnosticId::UnsupportedConversion,
        );
    }
}

#[test]
fn complex_tensor_bounded_byte_targets_require_hint_and_failure_channel() {
    for target in ["lista<b8, magnitudo 8>"] {
        test_support::assert_accepts_la(&format!(
            "functio f(tensor<cf32, [2]> a) → {target} ⇥ textus {{ redde a ↦ {target} via le }}"
        ));
        test_support::assert_rejects_with_id_la(
            &format!("functio f(tensor<cf32, [2]> a) → {target} ⇥ textus {{ redde a ↦ {target} }}"),
            radix_diagnostics::DiagnosticId::ComplexEndianHintRequired,
        );
        test_support::assert_rejects_with_id_la(
            &format!("functio f(tensor<cf32, [2]> a) → {target} {{ redde a ↦ {target} via le }}"),
            radix_diagnostics::DiagnosticId::FailableConversionRequiresHandler,
        );
    }
}

#[test]
fn complex_sparse_tensor_bytes_are_not_admitted() {
    // Complex elements are numeric; the sparse conversion row itself does
    // not accept an endian hint (unlike dense tensor byte conversions).
    test_support::assert_rejects_with_id_la(
        "functio f(lista<b8> a) → sparsa<cf32, [2]> ⇥ textus { redde a ↦ sparsa<cf32, [2]> via le }",
        radix_diagnostics::DiagnosticId::ConversionViaTargetTakesNoHint,
    );
    test_support::assert_rejects_with_id_la(
        "functio f(lista<b8> a) → sparsa<cf32, [2]> ⇥ textus { redde a ↦ sparsa<cf32, [2]> }",
        radix_diagnostics::DiagnosticId::SparsaCollectionUnsupported,
    );
}

#[test]
fn complex_lista_tensor_conversions_are_admitted() {
    for source in [
        "functio f(lista<cf32> a) → tensor<cf32, [2, 2]> ⇥ textus { redde a ↦ tensor<cf32, [2, 2]> }",
        "functio f(tensor<cf32, [2, 2]> a) → lista<cf32> { redde a ↦ lista<cf32> }",
        "functio f(lista<complexus<f16>> a) → tensor<complexus<f16>, [2]> ⇥ textus { redde a ↦ tensor<complexus<f16>, [2]> }",
        "functio f(tensor<complexus<f16>, [2]> a) → lista<complexus<f16>> { redde a ↦ lista<complexus<f16>> }",
    ] {
        test_support::assert_accepts_la(source);
    }
}
