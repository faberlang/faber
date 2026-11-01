//! Assertion-based regression gates for sized numerics, tensor types, and conversions.
//!
//! These public harness entry points allocate local type arenas and analyze fixed Latin-source
//! snippets through `crate::driver::analyze_source`. They are not semantic pipeline passes and do
//! not emit or execute a program. Failures panic rather than return diagnostics, so they belong in
//! a test/proof harness, not a user-source error path. Locale setup may read the checkout's Latin
//! reader pack; the companion `tensor_goal_gate_test.rs` invokes both gates as unit tests.

use crate::diagnostics::DiagnosticArg;
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::semantic::{NumericWidth, Primitive, Type, TypeTable};

/// Assert `i32`-to-`i64` widening (not narrowing), the Rust `i32` spelling, tensor element storage,
/// and tensor declaration admission through semantic analysis.
///
/// The tensor assertion checks its stored element type; it is not an exhaustive shape or backend
/// support proof. The analyzed declaration uses an unspecified tensor shape and a Latin session.
/// All arenas and the session are local; no output artifact or external tool is produced.
///
/// # Panics
///
/// Panics if any gate assertion fails: width assignability, the Rust `i32` spelling, stored tensor
/// element type, or successful analysis of the tensor declaration.
pub fn run_types_gate() {
    let mut types = TypeTable::new();
    let i32 = types.sized_numeric(Primitive::Numerus, NumericWidth::I32);
    let i64 = types.sized_numeric(Primitive::Numerus, NumericWidth::I64);
    assert!(types.is_assignable(i32, i64));
    assert!(!types.is_assignable(i64, i32));
    assert_eq!(NumericWidth::I32.rust_type(), "i32");

    let elem = types.sized_numeric(Primitive::Fractus, NumericWidth::F32);
    let rank0 = types.rank0_shape();
    let tensor = types.tensor_with_shape(elem, rank0);
    assert!(matches!(types.get(tensor), Type::Tensor(inner, _) if *inner == elem));

    let rank0 = types.rank0_shape();
    let _tensor_id = types.tensor_with_shape(elem, rank0);
    // Type-arena admission is separate from backend representability. This gate makes no emitter
    // call, so accepting a tensor here does not establish that a target can spell or execute it.

    let session = Session::new(Config::default().with_latin_locale());
    let result = analyze_source(
        &session,
        "gate-tensor-decl.fab",
        "functio hold(tensor<f32, _> value) → vacuum {}",
        AnalyzeRequest::default(),
    );
    assert!(result.is_ok(), "tensor decl should typecheck: {:?}", result.err());
}

/// Assert analysis accepts text-to-`i32` and text-to-`f32` conversions and rejects `numerus<f32>`.
///
/// The rejection must include the exact named arguments `issue`, `form`, and `bare`; localized
/// prose is deliberately not compared. These are typechecking checks only: the conversions are
/// not executed and their runtime values are not asserted. A local Latin session supplies keywords.
///
/// # Panics
///
/// Panics if a sized conversio unexpectedly fails to typecheck, or if the
/// retired `numerus<f32>` spelling is not rejected with the expected wrapper
/// diagnostic.
pub fn run_convert_gate() {
    let session = Session::new(Config::default().with_latin_locale());

    let i32_ok = analyze_source(
        &session,
        "sized-i32.fab",
        r#"incipit {
  sit i32 n ← "42" ↦ i32
  nota n
}"#,
        AnalyzeRequest::default(),
    );
    assert!(i32_ok.is_ok(), "expected sized i32 conversio to typecheck: {:?}", i32_ok.err());

    let f32_ok = analyze_source(
        &session,
        "sized-f32.fab",
        r#"incipit {
  sit f32 f ← "1.5" ↦ f32
  nota f
}"#,
        AnalyzeRequest::default(),
    );
    assert!(f32_ok.is_ok(), "expected sized f32 conversio to typecheck: {:?}", f32_ok.err());

    let family_err = analyze_source(
        &session,
        "family-error.fab",
        r"incipit {
  sit numerus<f32> invalid ← 1.0 ∷ f32
  nota invalid
}",
        AnalyzeRequest::default(),
    );
    assert!(
        family_err.is_err(),
        "expected the retired wrapped numeric spelling to be rejected"
    );
    if let Err(diags) = family_err {
        assert!(
            diags.iter().any(|d| d.args
                == vec![
                    DiagnosticArg::new("issue", "numeric_wrapper_retired"),
                    DiagnosticArg::new("form", "numerus<f32>"),
                    DiagnosticArg::new("bare", "f32")
                ]),
            "expected wrapper diagnostic, got: {diags:?}"
        );
    }
}

#[cfg(test)]
#[path = "tensor_goal_gate_test.rs"]
mod tests;
