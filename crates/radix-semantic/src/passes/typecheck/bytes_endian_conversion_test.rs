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
