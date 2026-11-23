//! The C tensor carrier admission boundary and generated family instantiations.

use crate::helpers::{Helper, Support};
use crate::test_support::{rejected_construct, rejected_shaped_lift, run_c_code, run_c_failure};
use crate::ty::{IntWidth, TensorElem};

#[test]
fn a_size_generic_call_runs_when_its_argument_extents_agree() {
    let code = crate::test_support::program(
        "size_generic_agree.fab",
        &crate::test_support::inline(
            "fn first_sum<size N>(tensor<f32, [N]> a, tensor<f32, [N]> b) → f32 {\n    return a[[0]] + b[[0]]\n}\nmain {\n    let int n ← 3\n    let size N ← n\n    let tensor<f32, [size N]> a ← tf32[size N] {}\n    let tensor<f32, [size N]> b ← tf32[size N] {}\n    print first_sum(a, b)\n}",
        ),
    );
    assert!(
        code.contains("tensor runtime shape mismatch"),
        "the call must compare the argument extents:\n{code}"
    );
    assert_eq!(run_c_code(&code), "0.0\n");
}

#[test]
fn a_failable_size_generic_call_recovers_a_genus_error() {
    let source = r#"class Fault {
    let string why
}

fn first_sum<size N>(tensor<f32, [N]> a, tensor<f32, [N]> b) → f32 ⇥ Fault {
    if a.length() ≡ 0 {
        throw Fault { why = "empty" }
    }

    return a[[0]] + b[[0]]
}

fn outer(int n) → f32 ⇥ Fault {
    let size N ← n
    let tensor<f32, [size N]> a ← tf32[size N] {}
    let tensor<f32, [size N]> b ← tf32[size N] {}
    return first_sum(a, b)
}

main {
    do {
        print outer(3)
        print outer(0)
    }
    catch err {
        print err.why
    }
}"#;
    let code = crate::test_support::program(
        "failable_size_generic_genus_error.fab",
        &crate::test_support::inline(source),
    );
    assert!(
        code.contains("tensor runtime shape mismatch"),
        "the shape guard must remain on the failable call path:\n{code}"
    );
    assert_eq!(run_c_code(&code), "0.0\nempty\n");
}

#[test]
fn a_size_generic_call_fails_the_run_when_its_argument_extents_disagree() {
    let stderr = run_c_failure(
        "fn first_sum<size N>(tensor<f32, [N]> a, tensor<f32, [N]> b) → f32 {\n    return a[[0]] + b[[0]]\n}\nfn runtime_extent(int value) → int {\n    return value\n}\nmain {\n    let int n ← runtime_extent(2)\n    let int m ← runtime_extent(3)\n    let size N ← n\n    let size M ← m\n    let tensor<f32, [size N]> a ← tf32[size N] {}\n    let tensor<f32, [size M]> b ← tf32[size M] {}\n    print first_sum(a, b)\n}",
    );
    assert_eq!(
        stderr, "error: tensor runtime shape mismatch: 2 != 3\n",
        "the guard must report the differing extents"
    );
}

#[test]
fn runtime_size_lift_constructs_empty_and_filled_tensors_with_a_guarded_extent() {
    let code = crate::test_support::program(
        "tensor_runtime_extent.fab",
        &crate::test_support::inline(
            "main {\n    let int n ← 3\n    let size N ← n\n    let tf32[size N] empty_value ← empty\n    let tf32[size N] made ← tf32[size N] {}\n    print empty_value.length()\n    print made.length()\n}",
        ),
    );
    assert!(
        code.contains("!= ((int64_t)(l_N))"),
        "crea must compare the supplied shape with the resolved runtime extent:\n{code}"
    );
    assert_eq!(run_c_code(&code), "3\n3\n");
}

#[test]
fn runtime_size_lift_rejects_negative_values_on_c() {
    let stderr = run_c_failure(
        "fn negative() → int {\n    return -3\n}\nmain {\n    let int n ← negative()\n    let size N ← n\n    print N\n}",
    );
    assert_eq!(stderr, "error: size lift must be non-negative: -3\n");
}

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
