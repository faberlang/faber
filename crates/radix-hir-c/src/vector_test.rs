//! C emission coverage for by-value fixed-lane register carriers.

use crate::test_support::{emitted, rejected_construct};

#[test]
fn vectors_are_lane_count_specific_values_with_scalar_reads_and_display() {
    let code = emitted(
        "fn identity(vector<u32, size 4> value) → vector<u32, size 4> {\n    return value\n}\nmain {\n    mut vector<u32, size 4> original ← [1, 2, 3, 4] ↦ vector<u32, size 4>\n    mut vector<u32, size 4> copied ← original\n    let vector<u32, size 4> returned ← identity(original)\n    copied[1] ← 7\n    print original, copied, returned, original[0]\n}",
    );
    assert!(
        code.contains(
            "typedef struct faber_vector_u32x4 { uint32_t lanes[4]; } faber_vector_u32x4;"
        ),
        "{code}"
    );
    assert!(code.contains("faber_vector_u32x4 p_value"), "{code}");
    assert!(
        code.contains("f_identity(faber_vector_u32x4 p_value)"),
        "{code}"
    );
    assert!(
        code.contains("faber_vector_u32x4 l_copied = l_original;"),
        "{code}"
    );
    assert!(code.contains("(l_copied).lanes[1] ="), "{code}");
    assert!(code.contains("(int64_t)(l_original).lanes[0]"), "{code}");
    assert!(
        code.contains("FABER_VECTOR_SHOW(u32x4, 4, faber_i128_text, 41)"),
        "{code}"
    );
    assert!(code.contains("faber_vector_u32x4_text"), "{code}");
}

#[test]
fn vectors_convert_to_lists_bounded_lists_and_the_two_numeric_bridges() {
    let source = crate::test_support::inline(
        "main {\n    let vector<u32, size 4> words ← [1, 2, 3, 4] ↦ vector<u32, size 4>\n    let list<u32> items ← words ↦ list<u32>\n    let list<u32, size 4> bounded ← [5, 6, 7, 8]\n    let vector<u32, size 4> restored ← bounded ↦ vector<u32, size 4>\n    let vector<f32, size 4> floats ← words ↦ vector<f32, size 4>\n    let vector<f64, size 4> doubles ← floats ↦ vector<f64, size 4>\n    print items, restored, floats, doubles\n}",
    );
    let result = crate::test_support::compile_c("vector_conversions.corpus.fab", &source);
    let Some(radix_module::Output::C(output)) = result.output else {
        panic!("expected C output, got {:?}", result.diagnostics);
    };
    let code = output.code;
    assert!(
        code.contains("faber_list_u32_of(faber_a, 4, (l_words).lanes)"),
        "{code}"
    );
    assert!(code.contains("memcpy(faber_v"), "{code}");
    assert!(code.contains("(float)"), "{code}");
    assert!(code.contains("(double)"), "{code}");
    assert!(code.contains("faber_vector_f32x4"), "{code}");
    assert!(code.contains("faber_vector_f64x4"), "{code}");
}

#[test]
fn dynamic_lane_access_keeps_its_named_bounds_refusal() {
    let construct = rejected_construct(
        "dynamic_vector_lane.corpus.fab",
        &crate::test_support::inline(
            "fn lane(vector<u32, size 4> value, int index) → u32 {\n    return value[index]\n}\nmain {}",
        ),
    );
    assert!(
        construct.contains("vector lane read requiring a runtime bounds trap"),
        "{construct}"
    );
}

#[test]
fn vector_lane_arithmetic_uses_scalar_helpers_and_checked_element_stores() {
    let code = emitted(
        "main {\n    let vector<i8, size 2> low ← [-128, 1] ↦ vector<i8, size 2>\n    print -low\n    let vector<u8, size 2> a ← [200, 1] ↦ vector<u8, size 2>\n    print a + a\n    print a ⊙ a\n    print a - a\n}",
    );
    assert!(code.contains("faber_store_i8"), "{code}");
    assert!(code.contains("faber_store_u8"), "{code}");
    assert!(code.contains("collection element"), "{code}");
    assert!(code.contains("faber_mul"), "{code}");
    assert!(code.contains("faber_sub"), "{code}");
    assert!(
        !code.contains("vector lane lift outside the C carrier subset"),
        "{code}"
    );
}

#[test]
fn vector_comparisons_logic_whole_equality_and_select_emit_boolean_lanes() {
    let code = emitted(
        "main {\n    let vector<f32, size 3> a ← [1.0, 5.0, 3.0] ↦ vector<f32, size 3>\n    let vector<f32, size 3> b ← [4.0, 5.0, 2.0] ↦ vector<f32, size 3>\n    let vector<bool, size 3> low ← a ≺ b\n    print low\n    print low and a ≥ 3.0\n    print not low\n    print low ✓ a ✗ b\n    print low ✓ 9.0 ✗ a\n    print a ≡ b\n    print a ≢ a\n}",
    );
    assert!(code.contains("faber_vector_boolx3"), "{code}");
    assert!(code.contains("faber_vector_bool_show"), "{code}");
    assert!(code.contains("\"true\""), "{code}");
    assert!(code.contains("\"false\""), "{code}");
    assert!(code.contains(" && "), "{code}");
}

#[test]
fn vector_scalar_lifts_preserve_operand_order_and_extrema_methods() {
    let code = emitted(
        "fn inverted(vector<f32, size 3> a, f32 s) → vector<f32, size 3> {\n    return s / a\n}\nfn shifted(vector<f32, size 3> a, f32 s) → vector<f32, size 3> {\n    return s - a\n}\nmain {\n    let vector<f32, size 3> a ← [1.0, 2.0, 4.0] ↦ vector<f32, size 3>\n    print inverted(a, 8.0)\n    print shifted(a, 10.0)\n    print a.maximum(2.0)\n    let vector<f32, size 3> b ← [4.0, 2.0, 1.0] ↦ vector<f32, size 3>\n    print a.minimum(b)\n    print a ÷ b\n}",
    );
    assert!(code.contains("faber_minimum_f32"), "{code}");
    assert!(code.contains("faber_maximum_f32"), "{code}");
    assert!(code.contains("(faber_t0 / (faber_t1).lanes[0])"), "{code}");
    assert!(code.contains("(faber_t2 - (faber_t3).lanes[0])"), "{code}");
}

#[test]
fn unsupported_vector_products_keep_a_named_refusal() {
    let construct = rejected_construct(
        "vector_product.corpus.fab",
        &crate::test_support::inline(
            "main {\n    let vector<f32, size 3> a ← [1.0, 2.0, 3.0] ↦ vector<f32, size 3>\n    print a · a\n}",
        ),
    );
    assert!(construct.contains("tensor product operator"), "{construct}");
}

#[test]
fn fixed_vector_names_are_deterministic_for_distinct_lane_counts() {
    let code = emitted(
        "main {\n    let vector<f32, size 2> pair ← [1.0, 2.0] ↦ vector<f32, size 2>\n    let vector<f32, size 4> quad ← [1.0, 2.0, 3.0, 4.0] ↦ vector<f32, size 4>\n    print pair, quad\n}",
    );
    assert!(
        code.contains("typedef struct faber_vector_f32x2 { float lanes[2]; } faber_vector_f32x2;"),
        "{code}"
    );
    assert!(
        code.contains("typedef struct faber_vector_f32x4 { float lanes[4]; } faber_vector_f32x4;"),
        "{code}"
    );
}
