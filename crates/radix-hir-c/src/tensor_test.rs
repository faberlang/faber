//! The C tensor carrier admission boundary and generated family instantiations.

use crate::helpers::{Helper, Support};
use crate::test_support::{emitted, rejected_construct};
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
fn tensor_methods_outside_length_remain_named_refusals() {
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
fn neighboring_tensor_families_keep_their_own_rejection_names() {
    for (type_name, expected) in [
        ("vector<f32, magnitudo 2>", "vector type"),
        ("matrix<f32, [1, 1]>", "matrix type"),
        ("sparsa<f32, [1, 1]>", "sparsa type"),
    ] {
        let source = format!(
            "+++ toml\nlocale = \"la\"\n+++ faber\nfunctio f({type_name} value) → numerus {{ redde 0 }}\nincipit {{}}\n"
        );
        let issue = rejected_construct("tensor_family.corpus.fab", &source);
        assert!(issue.contains(expected), "expected {expected}, got {issue}");
    }
}

#[test]
fn tensor_indexing_fails_closed_with_a_tensor_specific_issue() {
    let issue = rejected_construct(
        "tensor_index.corpus.fab",
        "main {\n    let tensor<f32, [2]> value ← empty\n    print value[0]\n}",
    );
    assert!(issue.contains("tensor"), "{issue}");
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
