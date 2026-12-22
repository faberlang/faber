//! decimal-widths D1 probes: annotated decimal literals carry exact digit
//! text through typing, and the d64 marker law holds at the surface.

use crate::test_support::analyze_source_la;

#[test]
fn d64_literal_out_of_range_rejects() {
    // The i64 scaled carrier cannot hold 1e20.
    let fixture = analyze_source_la("incipit { sit d64 a ← 1e20 }");
    assert!(fixture.is_err(), "1e20 exceeds the d64 scaled carrier");
}

#[test]
fn bare_decimal_stays_float() {
    // Ruling: bare 4.2 stays float — it must not flow into bare number.
    let fixture = analyze_source_la("incipit { sit signatus a ← 4.2 }");
    assert!(fixture.is_err(), "bare 4.2 keeps fractus inference");
}

// --- d32 was removed (design note): a dedicated diagnostic points at d64 ---

#[test]
fn removed_d32_help_points_at_d64() {
    let fixture = analyze_source_la("incipit { sit d32 a ← 4.2 }");
    let text = format!("{:?}", fixture.diagnostics);
    assert!(text.contains("removed_decimal_width_d32"), "{text}");
}

// --- design note: scale 8; a written literal is never rounded (ruling 20) ---
