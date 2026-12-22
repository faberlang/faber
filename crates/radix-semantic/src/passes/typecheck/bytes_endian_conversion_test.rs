//! Typecheck pins for `octeti` window ↦ `W via be|le`.

use crate::test_support;

// --- bounded `octeti<N> ↦ W via be|le` read -----------------

#[test]
fn bounded_bytes_endian_read_accepts_all_widths() {
    for (ty, width) in [
        ("u16", 2),
        ("i16", 2),
        ("u32", 4),
        ("i32", 4),
        ("f32", 4),
        ("u64", 8),
        ("i64", 8),
        ("f64", 8),
    ] {
        for hint in ["le", "be"] {
            let source = format!(
                "functio r(lista<b8, magnitudo {width}> b) → {ty} {{ redde b ↦ {ty} via {hint} }}"
            );
            test_support::assert_accepts_la(&source);
        }
    }
}

#[test]
fn u8_list_endian_read_accepts_all_widths() {
    for ty in ["u16", "i16", "u32", "i32", "f32", "u64", "i64", "f64"] {
        for hint in ["le", "be"] {
            let source = format!("functio r(lista<u8> b) → {ty} {{ redde b ↦ {ty} via {hint} }}");
            test_support::assert_accepts_la(&source);
        }
    }
}

#[test]
fn u8_list_endian_read_requires_endian_hint_and_rejects_u8() {
    test_support::assert_rejects_with_id_la(
        "functio r(lista<u8> b) → u16 { redde b ↦ u16 }",
        radix_diagnostics::DiagnosticId::BytesToIntUnspecified,
    );
    test_support::assert_rejects_with_id_la(
        "functio r(lista<u8> b) → u8 { redde b ↦ u8 via le }",
        radix_diagnostics::DiagnosticId::BytesToIntUnspecified,
    );
}

// --- ruled `f16`/`bf16` scalar and shaped-tensor rows -----------------------

#[test]
fn half_float_endian_rows_accept_scalar_and_tensor_in_both_orders() {
    for ty in ["f16", "bf16"] {
        for hint in ["le", "be"] {
            test_support::assert_accepts_la(&format!(
                "functio r(lista<u8> b) → {ty} {{ redde b ↦ {ty} via {hint} }}"
            ));
            test_support::assert_accepts_la(&format!(
                "functio r({ty} x) → lista<b8, magnitudo 2> {{ redde x ↦ lista<b8, magnitudo 2> via {hint} }}"
            ));
            // 12 bytes = product([2, 3]) x 2, decoded in lane order.
            test_support::assert_accepts_la(&format!(
                "incipit {{ sit _ t ← |00 01 02 03 04 05 06 07 08 09 0a 0b| ↦ tensor<{ty}, [2, 3]> via {hint} }}"
            ));
            test_support::assert_accepts_la(&format!(
                "functio r(tensor<{ty}, [2, 3]> t) → lista<b8> {{ redde t ↦ lista<b8> via {hint} }}"
            ));
        }
    }
}

#[test]
fn half_float_endian_rows_keep_the_hint_width_and_length_refusals() {
    for ty in ["f16", "bf16"] {
        test_support::assert_rejects_with_id_la(
            &format!("functio r(lista<u8> b) → {ty} {{ redde b ↦ {ty} }}"),
            radix_diagnostics::DiagnosticId::BytesToFloatUnspecified,
        );
        // A static byte window must hold exactly `product(shape) x 2` bytes.
        test_support::assert_rejects_with_id_la(
            &format!("incipit {{ sit _ t ← |00 01 02 03|[0‥3] ↦ {ty} via le }}"),
            radix_diagnostics::DiagnosticId::BytesEndianWidthMismatch,
        );
        test_support::assert_rejects_with_id_la(
            &format!("incipit {{ sit _ t ← |00 01 02 03|[0‥3] ↦ tensor<{ty}, [2]> via le }}"),
            radix_diagnostics::DiagnosticId::ListB8ToTensorLengthMismatch,
        );
        test_support::assert_rejects_with_id_la(
            &format!("incipit {{ sit _ t ← |00 01 02 03|[0‥4] ↦ tensor<{ty}, [2]> }}"),
            radix_diagnostics::DiagnosticId::ListB8ToTensorUnspecified,
        );
        test_support::assert_accepts_la(&format!(
            "incipit {{ sit _ t ← |00 01 02 03|[0‥4] ↦ tensor<{ty}, [2]> via be }}"
        ));
        test_support::assert_rejects_with_id_la(
            &format!("functio r(tensor<{ty}, [2]> t) → lista<b8> {{ redde t ↦ lista<b8> }}"),
            radix_diagnostics::DiagnosticId::TensorToListB8Unspecified,
        );
    }
}

// --- ruled register windows: every fixed-width byte-layout element ---------

const REGISTER_WINDOW_ELEMENTS: [(&str, usize); 16] = [
    ("u8", 1),
    ("i8", 1),
    ("u16", 2),
    ("i16", 2),
    ("u32", 4),
    ("i32", 4),
    ("u64", 8),
    ("i64", 8),
    ("f16", 2),
    ("bf16", 2),
    ("f32", 4),
    ("f64", 8),
    ("b8", 1),
    ("b16", 2),
    ("b32", 4),
    ("b64", 8),
];

#[test]
fn register_windows_admit_every_fixed_width_byte_layout_element() {
    for (ty, width) in REGISTER_WINDOW_ELEMENTS {
        for hint in ["le", "be"] {
            let bytes = width * 2;
            test_support::assert_accepts_la(&format!(
                "functio r(lista<b8, magnitudo {bytes}> b) → vector<{ty}, [2]> {{ redde b ↦ vector<{ty}, [2]> via {hint} }}"
            ));
            test_support::assert_accepts_la(&format!(
                "functio r(vector<{ty}, [2]> v) → lista<b8, [{bytes}]> {{ redde v ↦ lista<b8, [{bytes}]> via {hint} }}"
            ));
        }
        // The window still needs its byte order, and it must be exact.
        test_support::assert_rejects_with_id_la(
            &format!(
                "functio r(lista<b8, magnitudo {}> b) → vector<{ty}, [2]> {{ redde b ↦ vector<{ty}, [2]> }}",
                width * 2
            ),
            radix_diagnostics::DiagnosticId::BytesToVectorUnspecified,
        );
        test_support::assert_rejects_with_id_la(
            &format!(
                "functio r(vector<{ty}, [2]> v) → lista<b8, [{}]> {{ redde v ↦ lista<b8, [{}]> }}",
                width * 2,
                width * 2
            ),
            radix_diagnostics::DiagnosticId::VectorToBytesUnspecified,
        );
        let short = width * 2 + 1;
        test_support::assert_rejects_with_id_la(
            &format!(
                "functio r(lista<b8, magnitudo {short}> b) → vector<{ty}, [2]> {{ redde b ↦ vector<{ty}, [2]> via le }}"
            ),
            radix_diagnostics::DiagnosticId::RegisterWindowWidthMismatch,
        );
        test_support::assert_rejects_with_id_la(
            &format!(
                "functio r(vector<{ty}, [2]> v) → lista<b8, [{short}]> {{ redde v ↦ lista<b8, [{short}]> via le }}"
            ),
            radix_diagnostics::DiagnosticId::RegisterWindowWidthMismatch,
        );
    }
}

#[test]
fn register_windows_refuse_elements_without_an_exact_byte_row() {
    for ty in ["signatus", "bivalens", "textus", "b128"] {
        test_support::assert_rejects_with_id_la(
            &format!(
                "functio r(lista<b8, magnitudo 8> b) → vector<{ty}, [2]> {{ redde b ↦ vector<{ty}, [2]> via le }}"
            ),
            radix_diagnostics::DiagnosticId::RegisterWindowWidthMismatch,
        );
        test_support::assert_rejects_with_id_la(
            &format!(
                "functio r(vector<{ty}, [2]> v) → lista<b8, [8]> {{ redde v ↦ lista<b8, [8]> via le }}"
            ),
            radix_diagnostics::DiagnosticId::RegisterWindowWidthMismatch,
        );
    }
}
