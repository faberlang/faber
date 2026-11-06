//! Focused assertion entry points for sized numeric types, tensors, and numeric conversions.
//!
//! Integration and in-crate tests call these functions; they are not a semantic pipeline phase.
//! Each call constructs fresh type/session state, checks arena behavior or analyzes small Latin
//! source strings, and returns only by passing its assertions. A regression panics with the
//! failing assertion or analysis diagnostics instead of returning a recoverable service result.
//! Analysis uses the driver's locale configuration and may read locale resources; these gates
//! do not emit target code, run the source program, or invoke external build tools. General
//! assignability and typechecking remain in `crate::semantic`, coordinated by `crate::driver`.
//! Each analysis uses a default `AnalyzeRequest` without import contracts. The fixed snippets are
//! self-contained; these assertions do not exercise package linking or provide backend coverage.

use crate::diagnostics::DiagnosticArg;
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::semantic::{NumericWidth, Primitive, Type, TypeTable};

/// Assert numeric widening, rank-zero tensor construction, and tensor parameter acceptance.
///
/// Uses a fresh type arena to check `i32`-to-`i64` assignability (not the reverse), the Rust
/// spelling of `i32`, and preservation of an `f32` tensor element type. Then analyzes a Latin
/// declaration with an unspecified tensor shape. This is analysis acceptance, not a backend
/// tensor-support or execution proof; repeated tensor construction is not compared for identity.
/// The arena's empty-tuple rank-zero shape is distinct from the source parameter's `_` shape;
/// this gate does not establish equality between them or check the parameter's inferred rank.
///
/// # Panics
///
/// Panics if any gate assertion fails: width assignability, the `i32` type
/// spelling, tensor element preservation, or the tensor-declaration typecheck.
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

    // Exercise a repeated construction without promising arena deduplication in this gate;
    // the assertions above establish element preservation, not tensor TypeId identity.
    let rank0 = types.rank0_shape();
    let _tensor_id = types.tensor_with_shape(elem, rank0);
    // Arena construction is target-neutral. Backend type-spelling rejection belongs in
    // codegen tests, so source acceptance here must not depend on a source emitter's subset.

    let session = Session::new(Config::default().with_latin_locale());
    let result = analyze_source(
        &session,
        "gate-tensor-decl.fab",
        "functio hold(tensor<f32, _> value) → vacuum {}",
        AnalyzeRequest::default(),
    );
    assert!(result.is_ok(), "tensor decl should typecheck: {:?}", result.err());
}

/// Assert sized string-conversion acceptance and rejection of the retired numeric wrapper.
///
/// Analyzes Latin snippets converting text to `i32` and `f32`; it does not execute conversions
/// or check their runtime values. The negative snippet must fail with the exact structured
/// `issue`/`form`/`bare` argument list for `numeric_wrapper_retired`, not localized prose.
/// Additional diagnostics are allowed, and the matching diagnostic's severity/code are not
/// asserted separately. Failure must still be returned by `analyze_source` as a whole.
///
/// # Panics
///
/// Panics if a sized conversion unexpectedly fails to typecheck, or if the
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
