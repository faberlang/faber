//! The C tensor carrier admission boundary and generated family instantiations.

use crate::helpers::{Helper, Support};
use crate::test_support::{rejected_construct, rejected_shaped_lift};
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
