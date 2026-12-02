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
