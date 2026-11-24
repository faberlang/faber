//! The C copy-into statement: `target ⇇ value` writes the value's elements into
//! the target's existing tensor storage, keeping that storage's identity.

use crate::test_support::{inline, program, run_c_code, run_c_failure};

fn copy_into_main() -> String {
    program(
        "copy_into_main.fab",
        &inline(
            "main {\n    let tensor<f64, [3]> a ← tf64[3] {}\n    mut tensor<f64, [3]> b ← tf64[3] {}\n    b[[0]] ← 1.0\n    b[[1]] ← 2.0\n    b[[2]] ← 3.0\n    a[[0]] ← 7.0\n    a[[1]] ← 8.0\n    a[[2]] ← 9.0\n    b ⇇ a\n    print b[[0]]\n    print b[[1]]\n    print b[[2]]\n    print b.sum()\n}",
        ),
    )
}

#[test]
fn copy_into_a_mut_local_writes_its_existing_storage() {
    let code = copy_into_main();
    assert!(
        code.contains("FABER_TENSOR_COPY(f64, double)"),
        "the copy-into statement must request its runtime family:\n{code}"
    );
    assert!(
        code.contains("faber_tensor_f64_copy_into"),
        "the statement must lower to the runtime helper:\n{code}"
    );
    assert!(
        code.contains(", 0u);"),
        "a stored source must not be released by the copy:\n{code}"
    );
    assert_eq!(run_c_code(&code), "7.0\n8.0\n9.0\n24.0\n");
}

#[test]
fn a_program_without_copy_into_emits_no_copy_runtime_row() {
    let code = program(
        "plain_tensor.fab",
        &inline(
            "main {\n    let tensor<f64, [2]> a ← tf64[2] {}\n    a[[0]] ← 1.5\n    print a.sum()\n}",
        ),
    );
    assert!(
        !code.contains("FABER_TENSOR_COPY"),
        "the opt-in helper must not appear without copy-into:\n{code}"
    );
    assert!(
        !code.contains("FABER_TENSOR_TRANSPOSE"),
        "the opt-in transpose helper must not appear without transpose:\n{code}"
    );
}

#[test]
fn a_rank_two_transpose_materializes_before_copy_into() {
    let code = program(
        "copy_into_transpose.fab",
        &inline(
            "main {\n    let tensor<f64, [2, 3]> source ← [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] ↦ tensor<f64, [2, 3]>\n    mut tensor<f64, [3, 2]> target ← [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]] ↦ tensor<f64, [3, 2]>\n    target ⇇ source.transpose()\n    print target.flatten()\n}",
        ),
    );
    assert!(
        code.contains("FABER_TENSOR_TRANSPOSE(f64, double)"),
        "transpose must request its opt-in C helper:\n{code}"
    );
    assert!(
        code.contains("faber_tensor_f64_transpose("),
        "transpose must lower to a materializing runtime call:\n{code}"
    );
    assert!(
        code.contains(", 1u);"),
        "copy-into must release the fresh materialized transpose:\n{code}"
    );
    assert_eq!(run_c_code(&code), "[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]\n");
}

#[test]
fn an_alias_sees_the_write_because_storage_identity_is_kept() {
    let code = program(
        "copy_into_alias.fab",
        &inline(
            "main {\n    let tensor<f64, [3]> a ← tf64[3] {}\n    mut tensor<f64, [3]> b ← tf64[3] {}\n    a[[0]] ← 7.0\n    a[[1]] ← 8.0\n    a[[2]] ← 9.0\n    b[[0]] ← 1.0\n    b[[1]] ← 2.0\n    b[[2]] ← 3.0\n    mut tensor<f64, [3]> c ← b\n    b ⇇ a\n    print c[[0]]\n    print b[[2]]\n}",
        ),
    );
    assert_eq!(run_c_code(&code), "7.0\n9.0\n");
}

#[test]
fn a_mut_tensor_parameter_writes_the_callers_storage() {
    let code = program(
        "copy_into_param.fab",
        &inline(
            "fn fill_into(tensor<f64, [2]> a, mut tensor<f64, [2]> b) → void {\n    b ⇇ a\n}\nmain {\n    let tensor<f64, [2]> a ← tf64[2] {}\n    mut tensor<f64, [2]> b ← tf64[2] {}\n    a[[0]] ← 3.5\n    a[[1]] ← 4.5\n    fill_into(a, mut b)\n    print b[[0]]\n    print b[[1]]\n}",
        ),
    );
    assert_eq!(run_c_code(&code), "3.5\n4.5\n");
}

#[test]
fn a_mut_class_field_is_writable_storage() {
    let code = program(
        "copy_into_field.fab",
        &inline(
            "class Store {\n    mut tf64[2] data\n}\nmain {\n    let tf64[2] empty ← tf64[2] {}\n    mut Store box ← Store { data = empty }\n    box.data[[0]] ← 1.0\n    box.data[[1]] ← 2.0\n    let tensor<f64, [2]> s ← tf64[2] {}\n    s[[0]] ← 5.0\n    s[[1]] ← 6.0\n    box.data ⇇ s\n    print box.data[[0]]\n    print box.data[[1]]\n    print box.data.sum()\n}",
        ),
    );
    assert_eq!(run_c_code(&code), "5.0\n6.0\n11.0\n");
}

#[test]
fn a_fresh_arithmetic_source_is_released_by_the_copy() {
    let code = program(
        "copy_into_fresh.fab",
        &inline(
            "main {\n    let tensor<f64, [2]> a ← tf64[2] {}\n    mut tensor<f64, [2]> b ← tf64[2] {}\n    a[[0]] ← 2.0\n    a[[1]] ← 3.0\n    b ⇇ a + a\n    print b.sum()\n    print a.sum()\n}",
        ),
    );
    assert!(
        code.contains(", 1u);"),
        "a fresh arithmetic source must be handed to the copy for release:\n{code}"
    );
    assert_eq!(run_c_code(&code), "10.0\n5.0\n");
}

#[test]
fn a_failable_source_is_evaluated_once_inside_the_handler() {
    let code = program(
        "copy_into_failable.fab",
        &inline(
            "fn made() → tensor<f64, [2]> ⇥ string {\n    let tensor<f64, [2]> t ← tf64[2] {}\n    t[[0]] ← 7.0\n    t[[1]] ← 8.0\n    return t\n}\nmain {\n    let tensor<f64, [2]> a ← tf64[2] {}\n    mut tensor<f64, [2]> b ← tf64[2] {}\n    a[[0]] ← 1.0\n    a[[1]] ← 2.0\n    do {\n        b ⇇ made()\n        b ⇇ a\n    }\n    catch e {\n        print \"caught\"\n    }\n    print b.sum()\n}",
        ),
    );
    assert_eq!(run_c_code(&code), "3.0\n");
}

#[test]
fn a_rank_zero_copy_moves_its_one_cell() {
    let code = program(
        "copy_into_rank_zero.fab",
        &inline(
            "main {\n    mut tensor<f64, []> a ← empty\n    mut tensor<f64, []> b ← empty\n    let list<int> idx ← []\n    a[idx] ← 7.0\n    b ⇇ a\n    print b.get([])\n    print b.sum()\n}",
        ),
    );
    assert_eq!(
        run_c_code(&code),
        "7.0\n7.0\n",
        "two rank-0 tensors have equal shapes []; the copy must move the one cell, not trap"
    );
}

#[test]
fn a_size_generic_mismatch_traps_at_the_run() {
    let stderr = run_c_failure(
        "fn runtime_extent(int value) → int {\n    return value\n}\nfn fill<size N>(tensor<f64, [N]> a, mut tensor<f64, [N]> b) → void {\n    b ⇇ a\n}\nmain {\n    let int n ← runtime_extent(2)\n    let int m ← runtime_extent(3)\n    let size N ← n\n    let size M ← m\n    let tensor<f64, [size N]> a ← tf64[size N] {}\n    mut tensor<f64, [size M]> b ← tf64[size M] {}\n    fill(a, mut b)\n    print b.sum()\n}",
    );
    assert_eq!(
        stderr, "error: tensor runtime shape mismatch: 2 != 3\n",
        "the size-generic call guard must trap the disagreeing extents"
    );
}

#[test]
fn an_int_family_tensor_copies_its_cells() {
    let code = program(
        "copy_into_int.fab",
        &inline(
            "main {\n    let tensor<i64, [3]> a ← ti64[3] {}\n    mut tensor<i64, [3]> b ← ti64[3] {}\n    a[[0]] ← 10\n    a[[1]] ← 20\n    a[[2]] ← 30\n    b[[0]] ← 99\n    b ⇇ a\n    print b[[0]]\n    print b[[1]]\n    print b[[2]]\n}",
        ),
    );
    assert!(
        code.contains("FABER_TENSOR_COPY(i64, int64_t)"),
        "the int family must instantiate its own copy helper:\n{code}"
    );
    assert_eq!(run_c_code(&code), "10\n20\n30\n");
}
