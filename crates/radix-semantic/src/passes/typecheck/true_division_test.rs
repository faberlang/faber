//! `÷` true division (d11-6 ruling 15) and cross-family comparison
//! (ruling 22) typecheck probes.

use crate::test_support::assert_accepts_la;

#[test]
fn cross_family_comparison_is_accepted() {
    for (lhs, rhs) in [
        ("numerus", "f64"),
        ("u8", "f32"),
        ("d64", "f64"),
        ("d64", "numerus"),
        ("f32", "i64"),
        ("f64", "d64"),
    ] {
        for glyph in ["≺", "≻", "≤", "≥", "≅", "≇", "≈", "≉"] {
            assert_accepts_la(&format!(
                "functio p({lhs} a, {rhs} b) → bivalens {{ redde a {glyph} b }}"
            ));
        }
    }
}
