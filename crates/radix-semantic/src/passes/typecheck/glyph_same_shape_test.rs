//! The elementwise glyphs (`+`, `-`, `⊙`, `⊘`) stay strictly same-shape:
//! there is no implicit right-aligned broadcast, so a `[4, 4]` operand with a
//! `[4]` operand is refused for every one of them instead of silently
//! spreading the vector down rows or across columns (the `[T, T] ⊘ [T]`
//! trap on square tensors). Explicit `.expanded(...)` is the only road.

use radix_diagnostics::{DiagnosticArg, DiagnosticId};

/// Glyph, its name, and whether it is a plain arithmetic word. `+`/`-`
/// refuse the non-numeric operand pair (SEM011); `⊙`/`⊘` report the glyph
/// product law with their `op` argument (unsupported rank pair or shape
/// mismatch, both fail-closed).
const GLYPHS: [(&str, &str, bool); 4] = [
    ("+", "add", true),
    ("-", "sub", true),
    ("⊙", "hadamard", false),
    ("⊘", "hadamard-div", false),
];

fn source(glyph: &str) -> String {
    format!(
        "functio f(matrix<f32, [4, 4]> a, vector<f32, magnitudo 4> b) → matrix<f32, [4, 4]> {{\n    redde a {glyph} b\n}}"
    )
}

#[test]
fn all_four_elementwise_glyphs_reject_square_with_vector() {
    for (glyph, name, plain_arithmetic) in GLYPHS {
        let result = crate::test_support::analyze_source_la(&source(glyph));
        assert!(
            !result.is_ok(),
            "{name} must refuse a [4, 4] operand with a [4] operand, but was accepted"
        );
        let op_arg = DiagnosticArg::new("op", glyph);
        let reported = if plain_arithmetic {
            result.diagnostics.iter().any(|d| {
                d.is_error()
                    && d.diagnostic_id == Some(DiagnosticId::SemanticNumericOperandsRequired011)
            })
        } else {
            result.diagnostics.iter().any(|d| {
                d.is_error()
                    && matches!(
                        d.diagnostic_id,
                        Some(
                            DiagnosticId::GlyphHadamardShapesMismatch
                                | DiagnosticId::GlyphOperandsUnsupported
                        )
                    )
                    && d.args.contains(&op_arg)
            })
        };
        assert!(
            reported,
            "{name} must report its own refusal, got: {:?}",
            result.diagnostics
        );
    }
}

/// The neighbouring same-shape pairs still pass: `[4, 4]` with `[4, 4]` for
/// `⊙` and `⊘`, and `[4]` with `[4]` for all four glyphs.
#[test]
fn same_shape_glyph_pairs_still_accepted() {
    for (glyph, name, _) in GLYPHS {
        let vector_pair = format!(
            "functio f(vector<f32, magnitudo 4> a, vector<f32, magnitudo 4> b) → vector<f32, magnitudo 4> {{\n    redde a {glyph} b\n}}"
        );
        let result = crate::test_support::analyze_source_la(&vector_pair);
        assert!(
            result.is_ok(),
            "{name} on [4] with [4] must pass, got: {:?}",
            result.diagnostics
        );
    }
    for glyph in ["⊙", "⊘"] {
        let matrix_pair = format!(
            "functio f(matrix<f32, [4, 4]> a, matrix<f32, [4, 4]> b) → matrix<f32, [4, 4]> {{\n    redde a {glyph} b\n}}"
        );
        let result = crate::test_support::analyze_source_la(&matrix_pair);
        assert!(
            result.is_ok(),
            "{glyph} on [4, 4] with [4, 4] must pass, got: {:?}",
            result.diagnostics
        );
    }
}
