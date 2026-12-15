//! Typecheck pins for expressions over the raw-bits markers
//! `b8 b16 b32 b64` (prior work, unit 1.3a): equality, unsigned ordering
//! and the bit operations are accepted; arithmetic, mixing with numbers or
//! another width, and out-of-range literals are named errors.

use crate::test_support;
use radix_diagnostics::DiagnosticId;

fn accepts(source: &str) {
    test_support::assert_accepts_la(source);
}

fn rejects(source: &str, id: DiagnosticId) {
    test_support::assert_rejects_with_id_la(source, id);
}

fn rejects_any(source: &str) {
    let result = test_support::analyze_source_la(source);
    assert!(
        !result.is_ok(),
        "expected failure for {source:?}, got: {:?}",
        result.diagnostics
    );
}

// --- accepted: bit operations, equality, ordering ---

// --- accepted: literals take the cell's type (B3) ---

// --- refused: arithmetic (3) ---

#[test]
fn bits_arithmetic_is_refused() {
    for op in ["+", "-", "*", "/", "%", "÷"] {
        rejects(
            &format!("functio f(b8 a, b8 b) → b8 {{ redde a {op} b }}"),
            DiagnosticId::BitsArithmeticRefused,
        );
    }
    rejects(
        "functio f(b8 a) → b8 { redde a + 1 }",
        DiagnosticId::BitsArithmeticRefused,
    );
}

// --- refused: mixing (4) ---

#[test]
fn bits_is_not_a_number() {
    // B1: a bN is not assignable where a number is expected; `↦` comes
    // with the conversion unit.
    rejects_any("functio f(b8 a) → u8 { redde a }");
    rejects_any("incipit { sit b8 a ← 0x01\n sit u8 z ← a }");
    rejects_any("functio f(u8 a) → b8 { redde a }");
}

// --- refused: literals (5) ---

/// The named refusal is the only error for the fault: the refused literal
/// takes the cell's type, so no store mismatch follows it.
#[test]
fn refused_bits_literal_reports_once_without_cascade() {
    for source in [
        "incipit { sit b8 x ← 0x1ff }",
        "incipit { sit b16 x ← 0x1ffff }",
        "incipit { sit b8 x ← -1 }",
    ] {
        let ids: Vec<DiagnosticId> = test_support::analyze_source_la(source)
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .filter_map(|d| d.diagnostic_id)
            .collect();
        assert_eq!(ids, vec![DiagnosticId::BitsLiteralOutOfRange], "{source:?}");
    }
}

#[test]
fn coalesce_fallback_literal_takes_the_bits_option_width() {
    // `vel` hands a written integer fallback the option's bN width.
    accepts("functio f(b8 ∪ nihil x) → b8 { redde x vel 0x00 }");
    accepts("functio f(b16 ∪ nihil x) → b16 { redde x vel 0x00 }");

    // The refused literal still takes the option's cell type, so it has no
    // fallback mismatch cascade.
    let source = "functio f(b8 ∪ nihil x) → b8 { redde x vel 0x1ff }";
    rejects(source, DiagnosticId::BitsLiteralOutOfRange);
    let ids: Vec<DiagnosticId> = test_support::analyze_source_la(source)
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .filter_map(|d| d.diagnostic_id)
        .collect();
    assert_eq!(ids, vec![DiagnosticId::BitsLiteralOutOfRange]);
}

#[test]
fn number_expression_in_a_bits_slot_is_refused() {
    // `3 ⇐ 2` is a number shift; only a written literal takes the cell type.
    rejects_any("incipit { sit b8 y ← 3 ⇐ 2 }");
}

// --- A5 regression: number types are unchanged ---

#[test]
fn number_literal_overflow_diagnostics_are_unchanged() {
    rejects_any("incipit { sit u8 x ← 0x1ff }");
}
