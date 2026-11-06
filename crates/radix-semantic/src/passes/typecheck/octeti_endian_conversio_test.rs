//! Typecheck pins for `octeti` window ↦ `W via Be|Le`.

use crate::test_support;

// --- bounded `octeti<N> ↦ W via Be|Le` read -----------------

#[test]
fn bounded_octeti_endian_read_accepts_all_widths() {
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
        for hint in ["Le", "Be"] {
            let source = format!(
                "functio r(lista<b8, magnitudo {width}> b) → {ty} {{ redde b ↦ {ty} via {hint} }}"
            );
            test_support::assert_accepts_la(&source);
        }
    }
}

#[test]
fn bounded_octeti_endian_read_without_hint_rejects() {
    test_support::assert_rejects_with_issue_la(
        "functio r(lista<b8, magnitudo 2> b) → u16 { redde b ↦ u16 }",
        "octeti_to_numerus_unspecified",
    );
    test_support::assert_rejects_with_issue_la(
        "functio r(lista<b8, magnitudo 4> b) → f32 { redde b ↦ f32 }",
        "octeti_to_fractus_unspecified",
    );
}

#[test]
fn bounded_octeti_endian_read_too_small_capacity_rejects() {
    test_support::assert_rejects_with_issue_la(
        "functio r(lista<b8, magnitudo 2> b) → u32 { redde b ↦ u32 via Le }",
        "octeti_endian_width_mismatch",
    );
    test_support::assert_rejects_with_issue_la(
        "functio r(lista<b8, magnitudo 4> b) → f64 { redde b ↦ f64 via Le }",
        "octeti_endian_width_mismatch",
    );
}
