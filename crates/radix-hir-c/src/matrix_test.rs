//! C-target coverage for fixed-shape floating matrix carriers and glyph operations.

use crate::test_support::rejected_shaped_lift;

#[test]
fn matrix_non_float_elements_fail_closed() {
    let issue = crate::test_support::rejected_construct(
        "matrix_int.corpus.fab",
        "fn take(matrix<int, [2, 2]> value) → int {\n    return 0\n}\nmain {}",
    );
    assert!(
        issue.contains("matrix element type outside the C carrier family"),
        "{issue}"
    );
}

#[test]
fn matrix_division_uses_the_shared_matrix_lift_refusal() {
    let op = rejected_shaped_lift(
        "matrix_division.corpus.fab",
        "main {\n    let matrix<f32, [2, 2]> a ← [[1.0, 2.0], [3.0, 4.0]] ↦ matrix<f32, [2, 2]>\n    let matrix<f32, [2, 2]> b ← a\n    let matrix<f32, [2, 2]> result ← a ÷ b\n    print result\n}",
        &radix_codegen_shared::not_yet_issue(radix_codegen_shared::tensor_lift_gate::MATRIX_ISSUE),
    );
    assert_eq!(op, "÷");
}
