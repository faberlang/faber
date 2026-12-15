//! Companion unit tests for product glyphs (`⋅`, `×`, `⊗`, `⊙`, `⊘`) and aggregate `+`/`-`.

use crate::passes::typecheck::test_support::{analyze_source_la, assert_accepts_la};
use radix_diagnostics::{DiagnosticArg, DiagnosticId};

fn assert_rejects_glyph(source: &str, expected: DiagnosticId, op: &str) {
    let fixture = analyze_source_la(source);
    assert!(
        !fixture.is_ok(),
        "expected glyph rejection `{expected:?}` for `{op}`, got ok"
    );
    assert!(
        fixture.diagnostics.iter().any(|diag| {
            diag.is_error()
                && diag.diagnostic_id == Some(expected)
                && diag.args.contains(&DiagnosticArg::new("op", op))
        }),
        "expected diagnostic `{expected:?}` with op `{op}`, got: {:?}",
        fixture.diagnostics
    );
}

#[test]
fn dot_product_validates_vector_and_matrix_inner_dimensions() {
    assert_accepts_la(
        "functio d(vector<f32, magnitudo 3> a, vector<f32, magnitudo 3> b) → f32 { redde a ⋅ b }",
    );
    assert_rejects_glyph(
        "functio d(vector<f32, magnitudo 3> a, vector<f32, magnitudo 4> b) → f32 { redde a ⋅ b }",
        DiagnosticId::GlyphInnerDimMismatch,
        "⋅",
    );
    assert_accepts_la(
        "functio m(matrix<f32, [2, 3]> a, matrix<f32, [3, 4]> b) → matrix<f32, [2, 4]> { redde a ⋅ b }",
    );
}

#[test]
fn cross_product_requires_equal_width_three_vectors() {
    assert_accepts_la(
        "functio c(vector<f32, magnitudo 3> a, vector<f32, magnitudo 3> b) → vector<f32, magnitudo 3> { redde a × b }",
    );
    assert_rejects_glyph(
        "functio c(vector<f32, magnitudo 2> a, vector<f32, magnitudo 2> b) → vector<f32, magnitudo 2> { redde a × b }",
        DiagnosticId::GlyphCrossWidthThreeRequired,
        "×",
    );
    assert_rejects_glyph(
        "functio c(vector<f32, magnitudo 3> a, vector<f32, magnitudo 4> b) → vector<f32, magnitudo 3> { redde a × b }",
        DiagnosticId::GlyphCrossWidthMismatch,
        "×",
    );
}

#[test]
fn tensor_product_constructs_matrix_and_rejects_non_vectors() {
    assert_accepts_la(
        "functio o(vector<f32, magnitudo 2> a, vector<f32, magnitudo 3> b) → matrix<f32, [2, 3]> { redde a ⊗ b }",
    );
    assert_rejects_glyph(
        "functio o(f32 a, f32 b) → f32 { redde a ⊗ b }",
        DiagnosticId::GlyphOperandsUnsupported,
        "⊗",
    );
}

#[test]
fn hadamard_refuses_scalar_peers_and_mismatched_shapes() {
    assert_accepts_la(
        "functio h(vector<f32, magnitudo 4> a, vector<f32, magnitudo 4> b) → vector<f32, magnitudo 4> { redde a ⊙ b }",
    );
    assert_rejects_glyph(
        "functio h(vector<f32, magnitudo 4> a, vector<f32, magnitudo 3> b) → vector<f32, magnitudo 4> { redde a ⊙ b }",
        DiagnosticId::GlyphHadamardShapesMismatch,
        "⊙",
    );
    assert_rejects_glyph(
        "functio h(vector<f32, magnitudo 4> a, f32 s) → vector<f32, magnitudo 4> { redde a ⊙ s }",
        DiagnosticId::GlyphScalarOperand,
        "⊙",
    );
}
