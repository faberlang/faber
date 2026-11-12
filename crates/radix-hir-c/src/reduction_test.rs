//! C emission and execution proofs for the supported scalar range-reduction slice.

use crate::test_support::{emitted, run_c, run_c_with_worker_count};
use radix_codegen_shared::HostWorkerCount;
use std::num::NonZeroU32;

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
