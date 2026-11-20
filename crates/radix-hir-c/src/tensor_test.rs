//! The C tensor carrier admission boundary and generated family instantiations.

use crate::helpers::{Helper, Support};
use crate::test_support::{emitted, rejected_construct, rejected_shaped_lift};
use crate::ty::{IntWidth, TensorElem};

#[test]
fn tensor_family_instantiations_share_identical_integer_layouts() {
    let mut support = Support::default();
    support.need(Helper::Tensor(TensorElem::Sized(IntWidth::I32).family()));
    support.need(Helper::Tensor(TensorElem::Modular(IntWidth::I32).family()));
    assert_eq!(
        support
            .text(false)
            .matches("FABER_TENSOR(i32, int32_t)")
            .count(),
        1
    );
}

#[test]
fn tensors_are_values_with_shared_shape_families_across_calls() {
    let source = "fn identity(tensor<f32, []> value) → tensor<f32, []> {\n    return value\n}\nfn integer_length(tensor<int, []> value) → int {\n    return value.length()\n}\nmain {\n    let tensor<f32, []> seed ← empty\n    let tensor<f32, []> roundtrip ← identity(seed)\n    let tensor<int, []> integer ← empty\n    print roundtrip.length(), integer_length(integer)\n}";
    let result = crate::test_support::compile_c(
        "tensor_value.corpus.fab",
        &crate::test_support::inline(source),
    );
    assert!(result.output.is_some(), "{:?}", result.diagnostics);
    let code = emitted(source);
    assert_eq!(
        code.matches("FABER_TENSOR(f32, float)").count(),
        1,
        "{code}"
    );
    assert_eq!(
        code.matches("FABER_TENSOR(i64, int64_t)").count(),
        1,
        "{code}"
    );
    assert!(
        code.contains("faber_tensor_f32_empty_shape(0, NULL)"),
        "{code}"
    );
    assert!(
        code.contains("faber_tensor_i64_empty_shape(0, NULL)"),
        "{code}"
    );
    assert!(
        code.contains("faber_tensor_f32_length(l_roundtrip)"),
        "{code}"
    );
    assert!(code.contains("faber_tensor_i64_length(p_value)"), "{code}");
    assert!(
        code.contains("f_identity(faber_tensor_f32 p_value)"),
        "{code}"
    );
}

#[test]
fn tensor_bracket_indexing_reads_and_writes_full_coordinate_tuples() {
    let code = emitted(
        "main {\n    let tensor<f32, [2, 2]> grid ← empty\n    grid[[1, 0]] ← 4.0\n    print grid[[1, 0]]\n}",
    );
    assert!(code.contains("faber_tensor_f32_set("), "{code}");
    assert!(code.contains("faber_tensor_f32_at("), "{code}");
}

#[test]
fn tensor_accipe_and_ponde_lower_static_and_dynamic_coordinate_lists() {
    let source = "+++ toml\nlocale = \"la\"\n+++ faber\nincipit {\n    varia tf32[2, 2] grid ← vacua\n    sit lista<numerus> ix ← [1, 0]\n    grid.ponde([1, 0], 4.0)\n    grid.ponde(ix, 5.0)\n    nota grid.accipe([1, 0]), grid.accipe(ix)\n}\n";
    let code = crate::test_support::program("tensor_methods.corpus.fab", source);
    assert!(code.contains("tensor accipe invalid index"), "{code}");
    assert!(code.contains("tensor ponde invalid index"), "{code}");
    assert!(code.contains("faber_tensor_f32_offset("), "{code}");
    assert!(code.contains("->items"), "{code}");
}

#[test]
fn tensor_iteration_is_row_major_with_and_without_coordinate_bindings() {
    let code = emitted(
        "main {\n    let tensor<int, [2]> line ← empty\n    for from line let value {\n        print value\n    }\n    let tensor<int, [2, 3]> grid ← empty\n    for from grid at [row, column] let value {\n        print row, column, value\n    }\n}",
    );
    assert!(code.contains("faber_tensor_i64_flat_at("), "{code}");
    assert!(code.contains("for (faber_i"), "{code}");
    assert!(code.matches("flat_at(").count() >= 2, "{code}");
}

#[test]
fn tensor_methods_outside_the_carrier_subset_remain_named_refusals() {
    let issue = rejected_construct(
        "tensor_rank.corpus.fab",
        "main {\n    let tensor<f32, []> value ← empty\n    print value.rank()\n}",
    );
    assert!(
        issue.contains("tensor method outside the C carrier subset"),
        "{issue}"
    );
}

#[test]
fn matrix_and_sparse_families_keep_their_own_rejection_names() {
    let issue = rejected_construct(
        "tensor_family.corpus.fab",
        "+++ toml\nlocale = \"la\"\n+++ faber\nfunctio f(sparsa<f32, [1, 1]> value) → numerus { redde 0 }\nincipit {}\n",
    );
    assert!(issue.contains("sparsa type"), "{issue}");
}

#[test]
fn unsupported_tensor_element_types_fail_closed_by_name() {
    let issue = rejected_construct(
        "tensor_element.corpus.fab",
        "fn take(tensor<string, []> value) → int {\n    return 0\n}\nmain {}",
    );
    assert!(
        issue.contains("tensor element type outside the C carrier family"),
        "{issue}"
    );
}

#[test]
fn float_tensor_arithmetic_sum_and_matrix_product_are_admitted() {
    let code = emitted(
        "main {\n    mut tf64[2, 2] a ← tf64[2, 2] {}\n    let tf64[2, 2] b ← tf64[2, 2] {}\n    let tf64[2, 2] s ← a + b - a * 2.0\n    let tf64[2, 2] p ← a · b\n    print s.sum(), p.sum()\n}",
    );
    assert!(code.contains("FABER_TENSOR_ARITH(f64, double)"), "{code}");
    assert!(code.contains("FABER_TENSOR_SUM(f64)"), "{code}");
}

#[test]
fn integer_tensor_arithmetic_stays_refused_by_name() {
    let issue = rejected_construct(
        "tensor_int_add.corpus.fab",
        "main {\n    let tensor<int, [2]> a ← empty\n    let tensor<int, [2]> b ← empty\n    let tensor<int, [2]> c ← a + b\n    print c.length()\n}",
    );
    assert!(
        issue.contains("tensor arithmetic outside float elements"),
        "{issue}"
    );
}

#[test]
fn integer_tensor_scalar_arithmetic_uses_the_shared_lift_refusal() {
    let op = rejected_shaped_lift(
        "tensor_int_mul.corpus.fab",
        "main {\n    let tensor<int, [2]> a ← empty\n    let tensor<int, [2]> c ← a * 2\n    print c.length()\n}",
        radix_codegen_shared::tensor_lift_gate::ISSUE,
    );
    assert_eq!(op, "*");
}
