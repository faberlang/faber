//! C emission and execution proofs for the supported scalar range-reduction slice.

use crate::test_support::{emitted, run_c, run_c_with_worker_count};
use radix_codegen_shared::HostWorkerCount;
use std::num::NonZeroU32;

#[test]
fn flat_tensor_arg_extrema_keep_the_first_all_nan_index() {
    let source = r#"
fn maximum(tensor<f64, [3]> values) → int {
    return reduce via argmax from values each
}
fn minimum(tensor<f64, [3]> values) → int {
    return reduce via argmin from values each
}
main {
    let list<f64> flat ← [nan, nan, nan]
    let tensor<f64, [3]> values ← flat ↦ tensor<f64, [3]>
    print maximum(values)
    print minimum(values)
}
"#;
    let code = emitted(source);
    assert!(code.contains(".storage->data"), "{code}");
    assert!(code.contains("isnan(faber_best"), "{code}");
    assert_eq!(run_c(source), "0\n0\n");
}

#[test]
fn float_grid_sum_and_product_use_the_fixed_block_fold() {
    let source = "@ public\nkernel total(tensor<f32, [4]> xs) → f32 {\n    return reduce via sum from xs at [i] thread lane let x { return x }\n}\n@ public\nkernel product(tensor<f32, [4]> xs) → f32 {\n    return reduce via product from xs at [i] thread lane let x { return x }\n}\nmain {\n    mut tensor<f32, [4]> xs ← tf32[4] {}\n    xs[[0]] ← 1.5\n    xs[[1]] ← 2.0\n    xs[[2]] ← 3.0\n    xs[[3]] ← 4.0\n    print total(xs)\n    print product(xs)\n}";
    let code = emitted(source);
    assert!(code.contains("faber_grid_reduce_f32"), "{code}");
    assert!(code.contains("faber_generated_worker_count"), "{code}");
    for workers in [1, 2, 4] {
        let worker_count = NonZeroU32::new(workers).expect("positive worker count");
        assert_eq!(
            run_c_with_worker_count(source, HostWorkerCount::Fixed(worker_count)),
            "10.5\n36.0\n",
            "C grid reductions with {workers} workers"
        );
    }
}

#[test]
fn float_grid_sum_keeps_the_canonical_block_order_at_every_worker_count() {
    let source = "@ public\nkernel total64(tensor<f64, [2048]> xs) → f64 {\n    return reduce via sum from xs at [i] thread lane let x { return x }\n}\n@ public\nkernel total32(tensor<f32, [2048]> xs) → f32 {\n    return reduce via sum from xs at [i] thread lane let x { return x }\n}\nmain {\n    mut tensor<f64, [2048]> wide ← tf64[2048] {}\n    mut tensor<f32, [2048]> narrow ← tf32[2048] {}\n    for range 0 ‥ 2048 let i {\n        wide[[i]] ← 1.0\n        narrow[[i]] ← 1.0\n    }\n    wide[[0]] ← 10000000000000000.0\n    wide[[2047]] ← -10000000000000000.0\n    narrow[[0]] ← 100000000.0\n    narrow[[2047]] ← -100000000.0\n    print total64(wide)\n    print total32(narrow)\n}";
    for workers in [1, 2, 4] {
        let worker_count = NonZeroU32::new(workers).expect("positive worker count");
        assert_eq!(
            run_c_with_worker_count(source, HostWorkerCount::Fixed(worker_count)),
            "1024.0\n1024.0\n",
            "canonical float sum with {workers} workers"
        );
    }
}

#[test]
fn range_sum_stays_exact_until_the_wrapping_store() {
    let source = "main {\n    let int max ← 9223372036854775807\n    let wrapping<u8> wrapped ← (reduce via sum from 0 ‥ 2 let i {\n        return max\n    }) ↦ wrapping<u8>\n    print wrapped\n}";
    let code = emitted(source);
    assert!(code.contains("faber_add("), "{code}");
    assert!(code.contains("faber_store_wrapping_u8"), "{code}");
    assert_eq!(run_c(source), "254\n");
}

#[test]
fn float_grid_full_body_captures_and_rank_two_output_abi() {
    let source = r#"
@ public
kernel total(tensor<f32, [3, 11]> xs, tensor<f32, [3, 11]> ys, f32 scale,
             mut tensor<f32, [1]> out) → void {
    let f32 bias ← 2.0
    let f32 result ← reduce via sum from xs at [i, j] thread lane let x {
        mut f32 t ← x * scale + ys[[i, j]]
        for range 0 ‥ 3 let r {
            t ← t + bias
        }
        if i ≡ 0 and j ≺ 4 {
            t ← t * 2.0
        } else {
            t ← t + 1.0
        }
        return t
    }
    out[0] ← result
}
fn read(ref tensor<f32, [1]> out) → f32 { return out[0] }
main {
    mut tensor<f32, [3, 11]> xs ← tf32[3, 11] {}
    mut tensor<f32, [3, 11]> ys ← tf32[3, 11] {}
    mut tensor<f32, [1]> out ← tf32[1] {}
    for range 0 ‥ 3 let i {
        for range 0 ‥ 11 let j {
            xs[[i, j]] ← 1.0
            ys[[i, j]] ← 2.0
        }
    }
    total(xs, ys, 1.5, mut out)
    print read(ref out)
}
"#;
    let code = emitted(source);
    assert!(code.contains("static float faber_grid_term_"), "{code}");
    assert!(code.contains("capture_"), "{code}");
    assert!(!code.contains("faber_grid_parallel("), "{code}");
    assert!(!code.contains("faber_grid_terms_"), "{code}");
    for workers in [1, 2, 3, 8, 17] {
        assert_eq!(
            run_c_with_worker_count(
                source,
                HostWorkerCount::Fixed(NonZeroU32::new(workers).unwrap())
            ),
            "380.5\n"
        );
    }
}

#[test]
fn float_grid_empty_and_partial_final_block_have_no_padded_terms() {
    let source = r#"
@ public
kernel empty_sum(tensor<f32, [0]> xs) → f32 {
    return reduce via sum from xs at [i] thread lane let x { return x }
}
@ public
kernel empty_product(tensor<f32, [0]> xs) → f32 {
    return reduce via product from xs at [i] thread lane let x { return x }
}
@ public
kernel tail(tensor<f64, [2051]> xs) → f64 {
    return reduce via sum from xs at [i] thread lane let x {
        mut f64 t ← x
        mut i32 j ← 0
        while j ≺ 2 {
            t ← t + 1.0
            j ← j + 1
        }
        return t
    }
}
main {
    let tensor<f32, [0]> empty ← tf32[0] {}
    let tensor<f64, [2051]> xs ← tf64[2051] {}
    print empty_sum(empty)
    print empty_product(empty)
    print tail(xs)
}
"#;
    for workers in [1, 2, 3, 8, 17] {
        assert_eq!(
            run_c_with_worker_count(
                source,
                HostWorkerCount::Fixed(NonZeroU32::new(workers).unwrap())
            ),
            "0.0\n1.0\n4102.0\n"
        );
    }
}

#[test]
fn unverified_kernel_lane_and_fault_protocols_fail_closed() {
    use crate::test_support::rejected;
    assert_eq!(
        rejected(
            r#"
kernel lanes(mut tensor<f32, [4]> out) → void {
    for from out at [i] thread lane let x { out[[i]] ← x + 1.0 }
}
main { }
"#
        ),
        "kernel without a verified C grid-reduction execution plan"
    );
    assert_eq!(
        rejected(
            r#"
kernel total(tensor<f32, [4]> xs) → f32 ⇥ string {
    if xs[[2]] ≺ 0.0 { throw "lane two" }
    return reduce via sum from xs at [i] thread lane let x { return x }
}
main { }
"#
        ),
        "kernel without a verified C grid-reduction execution plan"
    );
    let result = crate::test_support::compile_c(
        "unverified-call.fab",
        &crate::test_support::inline(
            r#"
kernel total(tensor<f32, [4]> xs) → f32 {
    return reduce via sum from xs at [i] thread lane let x { return x.sin() }
}
main { }
"#,
        ),
    );
    assert!(result.output.is_none());
    assert!(
        result.diagnostics.iter().any(|d| d.code == Some("SEM010")
            && d.args
                .iter()
                .any(|a| a.name == "issue" && a.value == "reducta_body_context")),
        "{:?}",
        result.diagnostics
    );
}

#[test]
fn unverified_exact_ties_are_rejected_instead_of_using_a_float_fold() {
    for op in ["argmax", "argmin", "max", "min"] {
        let ty = if op.starts_with("arg") { "i32" } else { "f32" };
        let source = format!(
            "kernel total(tensor<f32, [4]> xs) → {ty} {{\n    return reduce via {op} from xs at [i] thread lane let x {{ return x }}\n}}\nmain {{ }}"
        );
        assert_eq!(
            crate::test_support::rejected(&source),
            "grid reduction outside the C floating subset"
        );
    }
}

#[test]
fn declared_summa_corpus_bodies_emit_with_the_shared_tensor_abi() {
    for (name, source) in [
        (
            "filum.fab",
            include_str!("../../../corpus/reference/concept/summa/filum.fab"),
        ),
        (
            "summa-en.fab",
            include_str!("../../../corpus/reference/concept/summa/summa-en.fab"),
        ),
        (
            "filum-rank2.fab",
            include_str!("../../../corpus/reference/concept/summa/filum-rank2.fab"),
        ),
    ] {
        let code = crate::test_support::program(name, source);
        assert!(code.contains("faber_grid_reduce_f32"), "{name}: {code}");
        assert!(!code.contains("faber_grid_terms_"), "{name}: {code}");
    }
}

#[test]
fn grid_runtime_boundary_and_visit_count_regressions() {
    assert_eq!(
        crate::test_support::run_c_code(include_str!(
            "../../../runtime/c/tests/grid_reduce_test.c"
        )),
        ""
    );
}

#[test]
fn standalone_grid_emission_supplies_the_default_worker_policy() {
    let code = crate::test_support::program(
        "standalone-grid.fab",
        &crate::test_support::inline(
            r#"
@ public
kernel total(tensor<f32, [33]> xs) → f32 {
    return reduce via sum from xs at [i] thread lane let x { return x }
}
main {
    let tensor<f32, [33]> xs ← tf32[33] {}
    print total(xs)
}
"#,
        ),
    );
    assert_eq!(crate::test_support::run_c_code(&code), "0.0\n");
}
