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
        test_support::assert_rejects_with_issue_la(source, "complex_endian_hint_required");
    }
    test_support::assert_rejects_with_issue_la(
        "functio f(lista<b8> a) → tensor<complexus<fractus[4, 7]>, [2]> ⇥ textus { redde a ↦ tensor<complexus<fractus[4, 7]>, [2]> via le }",
        "complex_endian_width_unsupported",
    );
}

#[test]
fn complex_bounded_byte_buffer_tensors_are_not_admitted() {
    for source in [
        "functio f(lista<b8, magnitudo 8> a) → tensor<cf32, [2]> ⇥ textus { redde a ↦ tensor<cf32, [2]> via le }",
        "functio f(lista<b8, magnitudo 1 … 8> a) → tensor<cf32, [2]> ⇥ textus { redde a ↦ tensor<cf32, [2]> via le }",
        "functio f(tensor<cf32, [2]> a) → lista<b8, magnitudo 8> ⇥ textus { redde a ↦ lista<b8, magnitudo 8> via le }",
        "functio f(tensor<cf32, [2]> a) → lista<b8, magnitudo 1 … 8> ⇥ textus { redde a ↦ lista<b8, magnitudo 1 … 8> }",
    ] {
        test_support::assert_rejects_with_issue_la(source, "unsupported_conversio");
    }
}

#[test]
fn complex_sparse_tensor_bytes_are_not_admitted() {
    test_support::assert_rejects_with_issue_la(
        "functio f(lista<b8> a) → sparsa<cf32, [2]> ⇥ textus { redde a ↦ sparsa<cf32, [2]> via le }",
        "sparsa_element_non_numeric",
    );
}
