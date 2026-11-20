//! C-target coverage for fixed-shape floating matrix carriers and glyph operations.

use crate::test_support::{emitted, rejected_shaped_lift};

#[test]
fn matrix_glyph_corpus_surface_emits_carriers_and_operations() {
    let code = emitted(
        "main {\n\
            let vector<f32, size 3> a ← [1.0, 2.0, 3.0] ↦ vector<f32, size 3>\n\
            let vector<f32, size 2> p ← [1.0, 1.0] ↦ vector<f32, size 2>\n\
            let matrix<f32, [3, 2]> o ← a ⊗ p\n\
            let vector<f32, size 2> q ← [1.0, 1.0] ↦ vector<f32, size 2>\n\
            let vector<f32, size 4> s ← [1.0, 2.0, 3.0, 4.0] ↦ vector<f32, size 4>\n\
            let matrix<f32, [2, 4]> right ← q ⊗ s\n\
            print o · right\n\
            print o.transpose()\n\
            print o.apply([2.0, 3.0] ↦ vector<f32, size 2>)\n\
            print o ⊙ o\n\
            let matrix<f32, [2, 2]> m ← [[4.0, 7.0], [2.0, 6.0]] ↦ matrix<f32, [2, 2]>\n\
            let matrix<f32, [2, 2]> ∪ none inverted ← m.invert()\n\
            print inverted coalesce m\n\
            print m ≡ m\n\
        }",
    );
    assert!(
        code.contains("typedef struct faber_matrix_f32x3x2"),
        "{code}"
    );
    assert!(code.contains("faber_matrix_f32x3x4_text"), "{code}");
    assert!(code.contains("faber_m"), "{code}");
    assert!(code.contains("faber_alloc(faber_a, sizeof *"), "{code}");
    assert!(code.contains("double accum = 0.0"), "{code}");
    assert!(code.contains("if (det != 0.0)"), "{code}");
    assert!(code.contains("faber_eq"), "{code}");
}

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
        radix_codegen_shared::tensor_lift_gate::MATRIX_ISSUE,
    );
    assert_eq!(op, "÷");
}

#[test]
fn matrix_elementwise_and_equality_require_matching_shapes() {
    let code = emitted(
        "main {\n\
            let matrix<f64, [2, 2]> a ← [[1.0, 2.0], [3.0, 4.0]] ↦ matrix<f64, [2, 2]>\n\
            let matrix<f64, [2, 2]> b ← a ⊙ a\n\
            print b, a ≡ b\n\
        }",
    );
    assert!(code.contains("cells[i] *"), "{code}");
    assert!(code.contains("cells[faber_i"), "{code}");
}
