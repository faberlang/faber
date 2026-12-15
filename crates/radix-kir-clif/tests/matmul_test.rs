#![cfg(target_os = "macos")]

use radix_kir_clif::matmul::product;

#[test]
fn empty_inner_dimension_clears_output() {
    let mut out = [7.0_f32; 6];
    // SAFETY: the empty inputs contain zero cells; output holds 2 * 3 cells.
    unsafe { product([].as_ptr(), [].as_ptr(), out.as_mut_ptr(), 2, 0, 3) };
    assert_eq!(out, [0.0; 6]);
}

#[test]
#[ignore = "operator baseline timing on macOS"]
fn accelerate_product_512_baseline() {
    const N: usize = 512;
    let left = vec![1.0_f32; N * N];
    let right = vec![1.0_f32; N * N];
    let mut out = vec![0.0_f32; N * N];
    // SAFETY: all buffers have N * N cells and output is disjoint.
    unsafe {
        product(
            left.as_ptr(),
            right.as_ptr(),
            out.as_mut_ptr(),
            512,
            512,
            512,
        )
    };
    let start = std::time::Instant::now();
    // SAFETY: the same disjoint buffers and dimensions remain valid.
    unsafe {
        product(
            left.as_ptr(),
            right.as_ptr(),
            out.as_mut_ptr(),
            512,
            512,
            512,
        )
    };
    eprintln!("Accelerate product 512^3: {:?}", start.elapsed());
    assert!(out.iter().all(|&value| value == 512.0));
}
