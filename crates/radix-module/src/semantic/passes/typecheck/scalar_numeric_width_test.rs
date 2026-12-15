//! Regression coverage for scalar numeric width inference, arithmetic, and codegen emission.
//!
//! These tests lock the typecheck rules for float widths (f16, f32, f64, bf16),
//! number widths (i8, i16, i32, i64, u8, u16, u32, u64), modular word arithmetic,
//! cross-family rejection, explicit widening/narrowing conversion, and target-level
//! unsupported-width diagnostics.

use crate::codegen::Target;
use crate::semantic::passes::typecheck::test_support;

#[cfg(feature = "hir-faber")]
#[test]
fn faber_codegen_roundtrips_modular_word_type() {
    let result = test_support::compile_for_target_and_get_result_la(
        r"
functio add(modulus<u32> x, modulus<u32> y) → modulus<u32> {
    redde x + y
}
",
        Target::HirFaber,
    );
    assert!(result.success(), "diagnostics: {:?}", result.diagnostics);
    let Some(crate::Output::Faber(output)) = result.output else {
        panic!("expected Faber output")
    };
    assert!(output.code.contains("modulus<u32>"), "{}", output.code);
}

#[test]
fn explicit_list_target_warns_only_for_sized_numeric_narrowing() {
    let source = r"
incipit {
    sit f64 wide ← 1.0 ∷ f64
    sit lista<f32> xs ← [wide] ∷ lista<f32>
}
";
    let diagnostics = test_support::analyze_and_get_diagnostics_la(source);
    assert!(
        !diagnostics
            .iter()
            .any(radix_diagnostics::Diagnostic::is_error),
        "expected no errors for sized numeric narrowing, got: {diagnostics:?}",
    );
    let warning_count = diagnostics.iter().filter(|d| !d.is_error()).count();
    assert!(
        warning_count > 0,
        "expected at least one warning for sized numeric narrowing, but no diagnostics were emitted"
    );
}
