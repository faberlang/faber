//! Typecheck pins for `octeti ↦ lista<numerus<u8>>` (OEC-2 boundary bridge).

use crate::test_support;

#[test]
fn bytes_bits_lists_require_endian_when_width_changes_both_directions() {
    for (_width, ty) in [(16, "b16"), (32, "b32"), (64, "b64")] {
        let bytes_decode = format!("incipit {{ sit _ b ← |de ad| ↦ lista<{ty}> }}");
        test_support::assert_rejects_with_id_la(
            &bytes_decode,
            radix_diagnostics::DiagnosticId::BitsViaClauseRequired,
        );
        let bytes_encode =
            format!("functio encode(lista<{ty}> o) → lista<b8> {{ redde o ↦ lista<b8> }}");
        test_support::assert_rejects_with_id_la(
            &bytes_encode,
            radix_diagnostics::DiagnosticId::BitsViaClauseRequired,
        );
        for hint in ["le", "be"] {
            test_support::assert_accepts_la(&format!(
                "incipit {{ sit _ b ← |de ad| ↦ lista<{ty}> via {hint} }}"
            ));
            test_support::assert_accepts_la(&format!(
                "functio encode(lista<{ty}> o) → lista<b8> {{ redde o ↦ lista<b8> via {hint} }}"
            ));
        }
        let decode =
            format!("functio decode(lista<b8> o) → lista<{ty}> {{ redde o ↦ lista<{ty}> }}");
        test_support::assert_rejects_with_id_la(
            &decode,
            radix_diagnostics::DiagnosticId::BitsViaClauseRequired,
        );
        let encode = format!("functio encode(lista<{ty}> o) → lista<b8> {{ redde o ↦ lista<b8> }}");
        test_support::assert_rejects_with_id_la(
            &encode,
            radix_diagnostics::DiagnosticId::BitsViaClauseRequired,
        );
        for hint in ["le", "be"] {
            test_support::assert_accepts_la(&format!(
                "functio decode(lista<b8> o) → lista<{ty}> {{ redde o ↦ lista<{ty}> via {hint} }}"
            ));
            test_support::assert_accepts_la(&format!(
                "functio encode(lista<{ty}> o) → lista<b8> {{ redde o ↦ lista<b8> via {hint} }}"
            ));
        }
    }
}

#[test]
fn bytes_list_numeric_elements_accept_both_directions() {
    for (ty, width) in [
        ("u8", 1),
        ("i8", 1),
        ("i16", 2),
        ("u16", 2),
        ("i32", 4),
        ("u32", 4),
        ("i64", 8),
        ("u64", 8),
        ("f32", 4),
        ("f64", 8),
    ] {
        let hints: &[&str] = if width == 1 {
            &[""]
        } else {
            &[" via le", " via be"]
        };
        for hint in hints {
            let decode = format!(
                "functio decode(lista<b8> o) → lista<{ty}> {{ redde o ↦ lista<{ty}>{hint} }}"
            );
            test_support::assert_accepts_la(&decode);

            let encode = format!(
                "functio encode(lista<{ty}> n) → lista<b8> {{ redde n ↦ lista<b8>{hint} }}"
            );
            test_support::assert_accepts_la(&encode);
        }
    }
}

// --- write inverse: `W ↦ octeti<N> via be|le` -------------------------------

#[test]
fn scalar_to_bytes_all_widths_and_endians_accept() {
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
                "functio w({ty} n) → lista<b8, magnitudo {width}> {{ redde n ↦ lista<b8, magnitudo {width}> via {hint} }}"
            );
            test_support::assert_accepts_la(&source);
        }
    }
}

// --- `lista<b8, magnitudo N>` is the bounded buffer spelling ----------

#[test]
fn list_b8_n_write_row_all_widths_accept() {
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
                "functio w({ty} n) → lista<b8, magnitudo {width}> {{ redde n ↦ lista<b8, magnitudo {width}> via {hint} }}"
            );
            test_support::assert_accepts_la(&source);
        }
    }
}
