//! A glyph tensor operand that carries the `copy` access marker
//! (`varia tensor<f32, [2, 2]> acc ← copy w`) must reach the glyph
//! operator checks value-transparently, like any other copy-marked
//! carrier: `glyph_operand_types` peels the marker before dispatch, so
//! `acc ⋅ w` typechecks instead of failing closed SEM011
//! `glyph_operands_unsupported`.
//!
//! Fixtures use latin spellings because the radix unit-test harness compiles
//! bare source without the en-locale lex pack.

use crate::SemanticErrorKind;
use crate::test_support;
use radix_diagnostics::DiagnosticId;

fn is_glyph_diagnostic(id: Option<DiagnosticId>) -> bool {
    matches!(
        id,
        Some(
            DiagnosticId::GlyphCrossWidthMismatch
                | DiagnosticId::GlyphCrossWidthThreeRequired
                | DiagnosticId::GlyphElementTypeMismatch
                | DiagnosticId::GlyphHadamardShapesMismatch
                | DiagnosticId::GlyphInnerDimMismatch
                | DiagnosticId::GlyphOpNumericElementRequired
                | DiagnosticId::GlyphOperandsUnsupported
                | DiagnosticId::GlyphRoundingTensorUnsupported
                | DiagnosticId::GlyphScalarOperand
                | DiagnosticId::GlyphStaticShapeRequired
                | DiagnosticId::GlyphTransposeOperandsUnsupported
                | DiagnosticId::GlyphTransposeRank1NoRowColumnDistinction
                | DiagnosticId::GlyphTransposeStaticRankRequired
                | DiagnosticId::GlyphTransposeSuffixTakesNoArguments
        )
    )
}

/// No diagnostic may be the glyph operand rejection itself: kind
/// `OperandTypesInvalid` (SEM011) or any `Glyph*` diagnostic.
fn assert_no_glyph_operand_rejection(source: &str) {
    let result = test_support::analyze_source_la(source);
    let rejected = result
        .diagnostics
        .iter()
        .find(|err| {
            err.is_error()
                && (matches!(err.kind, SemanticErrorKind::OperandTypesInvalid)
                    || is_glyph_diagnostic(err.diagnostic_id))
        })
        .map(|err| (err.kind, err.diagnostic_id));
    assert!(
        rejected.is_none(),
        "expected no glyph operand rejection, got {rejected:?} in {:?}",
        result.diagnostics
    );
}

#[test]
fn glyph_matmul_accepts_copy_marked_tensor_operand() {
    assert_no_glyph_operand_rejection(
        "functio product(tensor<f32, [2, 2]> w) → tensor<f32, [2, 2]> {\n    varia tensor<f32, [2, 2]> acc ← copy w\n    sit tensor<f32, [2, 2]> prod ← acc ⋅ w\n    nota prod\n    redde acc\n}",
    );
}
