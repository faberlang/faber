//! The binary tensor lifts (`hypot`, `atan2`) take a second tensor of the
//! receiver's own shape: an unequal-shape argument and a scalar argument are
//! argument-type errors, not broadcasts. Both members are float-only, so an
//! integer element emits the tensor math float issue like the unary lifts.

use radix_diagnostics::SemanticErrorKind;

fn accepts(source: &str) {
    let result = crate::test_support::analyze_source_la(source);
    assert!(
        result.is_ok(),
        "expected typecheck ok: {:?}\n{source}",
        result.diagnostics
    );
}

/// Every error diagnostic as `(kind, issue)`, the diagnostic identity a test
/// may assert; the message text is not part of it.
fn identities_of(source: &str) -> Vec<(SemanticErrorKind, Option<String>)> {
    crate::test_support::analyze_source_la(source)
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| (d.kind, d.issue().map(str::to_owned)))
        .collect()
}

#[test]
fn equal_shape_tensor_arguments_lift() {
    for name in ["hypot", "atan2"] {
        accepts(&format!(
            "functio lifted(tensor<f64, [2, 3]> y, tensor<f64, [2, 3]> x) → tensor<f64, [2, 3]> {{\n    redde y.{name}(x)\n}}"
        ));
        accepts(&format!(
            "functio lifted(tensor<f32, [4]> y, tensor<f32, [4]> x) → tensor<f32, [4]> {{\n    redde y.{name}(x)\n}}"
        ));
    }
}

#[test]
fn unequal_shape_argument_is_rejected() {
    for name in ["hypot", "atan2"] {
        let source = format!(
            "functio lifted(tensor<f64, [2]> y, tensor<f64, [3]> x) → tensor<f64, [2]> {{\n    redde y.{name}(x)\n}}"
        );
        let identities = identities_of(&source);
        assert!(
            identities
                .iter()
                .any(|(kind, issue)| *kind == SemanticErrorKind::TypeMismatch
                    && issue.as_deref() == Some("argument_type_mismatch")),
            "expected `TypeMismatch`/`argument_type_mismatch` for an unequal-shape {name} argument: {identities:?}"
        );
    }
}

#[test]
fn scalar_argument_is_rejected() {
    for name in ["hypot", "atan2"] {
        let source = format!(
            "functio lifted(tensor<f64, [2]> y) → tensor<f64, [2]> {{\n    redde y.{name}(1.0)\n}}"
        );
        let identities = identities_of(&source);
        assert!(
            identities
                .iter()
                .any(|(kind, issue)| *kind == SemanticErrorKind::TypeMismatch
                    && issue.as_deref() == Some("argument_type_mismatch")),
            "expected `TypeMismatch`/`argument_type_mismatch` for a scalar {name} argument: {identities:?}"
        );
    }
}

#[test]
fn integer_elements_emit_the_tensor_math_float_issue() {
    for name in ["hypot", "atan2"] {
        let source = format!(
            "functio lifted(tensor<i64, [2]> y, tensor<i64, [2]> x) → tensor<i64, [2]> {{\n    redde y.{name}(x)\n}}"
        );
        let identities = identities_of(&source);
        assert!(
            identities
                .iter()
                .any(|(_, issue)| issue.as_deref() == Some("tensor_math_float_element_required")),
            "expected `tensor_math_float_element_required` for an integer {name} element: {identities:?}"
        );
    }
}
