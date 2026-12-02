//! K5 (gpu-reset rule 15): the built-in scalar math functions lift over a
//! tensor; a user function does not.
//!
//! Registry-driven: the lifted set is `MirMathFunction::ALL` by canonical Latin
//! name. Element typing follows the scalar function: `absolutum` takes any
//! numeric element and range-types an integer element to the smallest holder
//! of `|x|`; every other member takes float elements only.

use radix_diagnostics::DiagnosticId;
use radix_types::MirMathFunction;

const ID_FLOAT_ELEMENT: DiagnosticId = DiagnosticId::TensorMathFloatElementRequired;
const ID_NOT_LIFTED: DiagnosticId = DiagnosticId::TensorFunctionNotLifted;

fn accepts(source: &str) {
    let result = crate::test_support::analyze_source_la(source);
    assert!(
        result.is_ok(),
        "expected typecheck ok: {:?}",
        result.diagnostics
    );
}

fn errors_of(source: &str) -> Vec<Option<DiagnosticId>> {
    crate::test_support::analyze_source_la(source)
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| d.diagnostic_id)
        .collect()
}

fn rejects_with_id(source: &str, id: DiagnosticId) {
    crate::test_support::assert_rejects_with_id_la(source, id);
}

#[test]
fn every_lifted_function_preserves_a_float_tensor_type() {
    for function in MirMathFunction::ALL {
        let name = function.latin_name();
        accepts(&format!(
            "functio lifted(tensor<f32, [2, 3]> x) → tensor<f32, [2, 3]> {{\n    redde x.{name}()\n}}"
        ));
        accepts(&format!(
            "functio lifted(tensor<f64, [4]> x) → tensor<f64, [4]> {{\n    redde x.{name}()\n}}"
        ));
    }
}

#[test]
fn float_only_functions_reject_integer_elements() {
    for function in MirMathFunction::ALL.into_iter().filter(|f| f.float_only()) {
        let name = function.latin_name();
        rejects_with_id(
            &format!(
                "functio lifted(tensor<i32, [3]> x) → tensor<i32, [3]> {{\n    redde x.{name}()\n}}"
            ),
            ID_FLOAT_ELEMENT,
        );
    }
}

#[test]
fn lerp_rejects_integer_elements() {
    // `lerp` is a codegen composition rather than a `MirMathFunction`, so its
    // float-only element gate is separate from the lifted math rows.
    rejects_with_id(
        "functio lifted(tensor<i32, [3]> a, tensor<i32, [3]> b) → tensor<i32, [3]> {\n    redde a.lerp(b, 0.5)\n}",
        ID_FLOAT_ELEMENT,
    );
}

#[test]
fn lerp_accepts_float_elements() {
    accepts(
        "functio lifted(tensor<f64, [3]> a, tensor<f64, [3]> b) → tensor<f64, [3]> {\n    redde a.lerp(b, 0.5)\n}",
    );
}

#[test]
fn lerp_accepts_float_vectors_and_matrices() {
    accepts(
        "functio lifted(vector<f64, magnitudo 3> a, vector<f64, magnitudo 3> b) → vector<f64, magnitudo 3> {\n    redde a.lerp(b, 0.5)\n}",
    );
    accepts(
        "functio lifted(matrix<f64, [2, 2]> a, matrix<f64, [2, 2]> b) → matrix<f64, [2, 2]> {\n    redde a.lerp(b, 0.5)\n}",
    );
}

#[test]
fn lerp_rejects_integer_vectors_and_matrices() {
    rejects_with_id(
        "functio lifted(vector<i32, magnitudo 3> a, vector<i32, magnitudo 3> b) → vector<i32, magnitudo 3> {\n    redde a.lerp(b, 0.5)\n}",
        ID_FLOAT_ELEMENT,
    );
    rejects_with_id(
        "functio lifted(matrix<i32, [2, 2]> a, matrix<i32, [2, 2]> b) → matrix<i32, [2, 2]> {\n    redde a.lerp(b, 0.5)\n}",
        ID_FLOAT_ELEMENT,
    );
}

#[test]
fn lerp_accepts_equal_shape_weight_and_rejects_shape_mismatch() {
    accepts(
        "functio lifted(tensor<f64, [3]> a, tensor<f64, [3]> b, tensor<f64, [3]> t) → tensor<f64, [3]> {\n    redde a.lerp(b, t)\n}",
    );
    accepts(
        "functio lifted(vector<f32, magnitudo 3> a, vector<f32, magnitudo 3> b, vector<f32, magnitudo 3> t) → vector<f32, magnitudo 3> {\n    redde a.lerp(b, t)\n}",
    );
    accepts(
        "functio lifted(matrix<f64, [2, 2]> a, matrix<f64, [2, 2]> b, matrix<f64, [2, 2]> t) → matrix<f64, [2, 2]> {\n    redde a.lerp(b, t)\n}",
    );
    assert!(
        !errors_of(
            "functio lifted(tensor<f64, [3]> a, tensor<f64, [3]> b, tensor<f64, [4]> t) → tensor<f64, [3]> {\n    redde a.lerp(b, t)\n}",
        )
        .is_empty(),
        "mismatched tensor weight shape must be rejected"
    );
    assert!(
        !errors_of(
            "functio lifted(vector<f64, magnitudo 3> a, vector<f64, magnitudo 3> b, vector<f64, magnitudo 2> t) → vector<f64, magnitudo 3> {\n    redde a.lerp(b, t)\n}",
        )
        .is_empty(),
        "mismatched vector weight width must be rejected"
    );
}

#[test]
fn fma_accepts_float_tensors_vectors_and_matrices() {
    accepts(
        "functio lifted(tensor<f64, [3]> a, tensor<f64, [3]> b, tensor<f64, [3]> c) → tensor<f64, [3]> {\n    redde a.fma(b, c)\n}",
    );
    accepts(
        "functio lifted(tensor<f32, [3]> a, tensor<f32, [3]> b, tensor<f32, [3]> c) → tensor<f32, [3]> {\n    redde a.fma(b, c)\n}",
    );
    accepts(
        "functio lifted(vector<f64, magnitudo 3> a, vector<f64, magnitudo 3> b, vector<f64, magnitudo 3> c) → vector<f64, magnitudo 3> {\n    redde a.fma(b, c)\n}",
    );
    accepts(
        "functio lifted(matrix<f64, [2, 2]> a, matrix<f64, [2, 2]> b, matrix<f64, [2, 2]> c) → matrix<f64, [2, 2]> {\n    redde a.fma(b, c)\n}",
    );
}

#[test]
fn fma_rejects_integer_tensors_vectors_and_matrices() {
    rejects_with_id(
        "functio lifted(tensor<i32, [3]> a, tensor<i32, [3]> b, tensor<i32, [3]> c) → tensor<i32, [3]> {\n    redde a.fma(b, c)\n}",
        ID_FLOAT_ELEMENT,
    );
    rejects_with_id(
        "functio lifted(vector<i32, magnitudo 3> a, vector<i32, magnitudo 3> b, vector<i32, magnitudo 3> c) → vector<i32, magnitudo 3> {\n    redde a.fma(b, c)\n}",
        ID_FLOAT_ELEMENT,
    );
    rejects_with_id(
        "functio lifted(matrix<i32, [2, 2]> a, matrix<i32, [2, 2]> b, matrix<i32, [2, 2]> c) → matrix<i32, [2, 2]> {\n    redde a.fma(b, c)\n}",
        ID_FLOAT_ELEMENT,
    );
}

#[test]
fn absolute_takes_integer_elements_and_range_types_them() {
    // Scalar `absolutum` of an `i8` is a `u8` (the range rule); the tensor
    // lift is "the scalar operation per element", so the element follows.
    accepts("functio lifted(tensor<i8, [3]> x) → tensor<u8, [3]> {\n    redde x.abs()\n}");
    accepts("functio lifted(tensor<u8, [3]> x) → tensor<u8, [3]> {\n    redde x.abs()\n}");
    // Under ruling Q-X3 (2026-10-15, need) the i8 return slot
    // accepts the tensor<u8,[3]> absolutum as a checked u8→i8 element
    // narrowing (run-time trap for |x| > 127).
    accepts("functio lifted(tensor<i8, [3]> x) → tensor<i8, [3]> {\n    redde x.abs()\n}");
    // Q-X3 narrows only same-family integer elements, so a float-element
    // return slot still errors.
    assert!(
        !errors_of("functio lifted(tensor<i8, [3]> x) → tensor<f32, [3]> {\n    redde x.abs()\n}")
            .is_empty(),
        "an i8 tensor's absolutum is not a float tensor"
    );
}

#[test]
fn math_functions_reject_non_numeric_elements() {
    rejects_with_id(
        "functio lifted(tensor<textus, [2]> x) → tensor<textus, [2]> {\n    redde x.abs()\n}",
        DiagnosticId::TensorArithmeticNumericElementRequired,
    );
}

#[test]
fn a_user_function_is_not_lifted_over_a_tensor() {
    let source = "functio duplum(f32 x) → f32 {\n    redde x * 2.0\n}\n\
                  functio lifted(tensor<f32, [3]> t) → tensor<f32, [3]> {\n    redde duplum(t)\n}";
    rejects_with_id(source, ID_NOT_LIFTED);
    let errors = errors_of(source);
    assert_eq!(
        errors.len(),
        1,
        "the lifting attempt is one diagnostic, not a cascade: {errors:?}"
    );
}

#[test]
fn shaped_rounding_is_uncommitted_whole_number() {
    // Unconstrained shaped rounding defaults to same-shape signed (ℝ → ℤ).
    accepts(
        "functio unconstrained(tensor<f32, [3]> t, vector<f32, magnitudo 3> v, matrix<f32, [2, 2]> m) → vacuum {\n\
         sit _ yt ← ⌊t⌋\n\
         sit tensor<numerus, [3]> check_t ← yt\n\
         sit _ yv ← ⌊v⌋\n\
         sit vector<numerus, magnitudo 3> check_v ← yv\n\
         sit _ ym ← ⌊m⌋\n\
         sit matrix<numerus, [2, 2]> check_m ← ym\n\
         }",
    );
    // Typed integer destinations & store policies materialize directly.
    accepts(
        "functio integer_destinations(tensor<f32, [3]> t, vector<f32, magnitudo 3> v, matrix<f32, [2, 2]> m) → vacuum {\n\
         sit tensor<i32, [3]> ids ← ⌊t⌋\n\
         sit tensor<saturatus<u8>, [3]> sat ← ⌊t⌋\n\
         sit tensor<modulus<u8>, [3]> wrap ← ⌊t⌋\n\
         sit vector<i32, magnitudo 3> iv ← ⌊v⌋\n\
         sit matrix<i32, [2, 2]> im ← ⌊m⌋\n\
         }",
    );
    // Float destinations and float peers stay float via ℤ ↪ ℝ.
    accepts(
        "functio float_peers(tensor<f32, [3]> t, f32 s) → tensor<f32, [3]> {\n\
         sit tensor<f32, [3]> q ← ⌊t⌋\n\
         sit tensor<f32, [3]> frac ← t - ⌊t⌋\n\
         sit tensor<f32, [3]> scaled ← ⌊t / s⌉ * s\n\
         redde q + frac + scaled\n\
         }",
    );
}
