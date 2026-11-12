//! Native dense f32 products on macOS. Accelerate owns the SIMD/parallel reduction;
//! this bridge never changes the Metal recipe or decomposes a product into launches.

#[cfg(target_os = "macos")]
#[link(name = "Accelerate", kind = "framework")]
unsafe extern "C" {
    fn cblas_sgemm(
        order: i32,
        trans_a: i32,
        trans_b: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: f32,
        c: *mut f32,
        ldc: i32,
    );
    fn cblas_sgemv(
        order: i32,
        trans: i32,
        m: i32,
        n: i32,
        alpha: f32,
        a: *const f32,
        lda: i32,
        x: *const f32,
        inc_x: i32,
        beta: f32,
        y: *mut f32,
        inc_y: i32,
    );
}

/// One row-major product into private scratch. The lowering checks ranks, shapes,
/// byte lengths and BLAS integer bounds before calling. Zero extents need no BLAS
/// call (BLAS leading dimensions must remain positive even for empty products).
///
/// # Safety
/// Dimensions are nonnegative and at most `i32::MAX`. The pointers expose
/// rows*inner, inner*cols and rows*cols live, aligned f32 cells respectively;
/// output is private writable scratch, disjoint from both input snapshots.
#[cfg(target_os = "macos")]
pub(super) unsafe extern "C" fn product(
    left: *const f32,
    right: *const f32,
    out: *mut f32,
    rows: i32,
    inner: i32,
    cols: i32,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    if inner == 0 {
        // SAFETY: the caller checked the output's complete byte length.
        unsafe {
            std::ptr::write_bytes(
                out,
                0,
                rows.cast_unsigned() as usize * cols.cast_unsigned() as usize,
            );
        }
    } else if cols == 1 {
        // SAFETY: shape and storage checks precede the call; row-major, no transpose.
        unsafe {
            cblas_sgemv(
                101, 111, rows, inner, 1.0, left, inner, right, 1, 0.0, out, 1,
            );
        }
    } else {
        // SAFETY: same checks; all leading dimensions are positive and fit i32.
        unsafe {
            cblas_sgemm(
                101, 111, 111, rows, cols, inner, 1.0, left, inner, right, cols, 0.0, out, cols,
            );
        }
    }
}

/// Expand BF16 weights once per product, then use the same optimized BLAS path.
///
/// # Safety
/// Same shape/disjointness contract as `product`; left has rows*inner u16 cells.
#[cfg(target_os = "macos")]
pub(super) unsafe extern "C" fn product_bf16(
    left: *const f32,
    right: *const f32,
    out: *mut f32,
    rows: i32,
    inner: i32,
    cols: i32,
) {
    if rows == 0 || inner == 0 || cols == 0 {
        // SAFETY: the zero-size path never reads either input.
        unsafe { product(left, right, out, rows, inner, cols) };
        return;
    }
    let count = rows.cast_unsigned() as usize * inner.cast_unsigned() as usize;
    // SAFETY: the caller validated the complete BF16 byte span.
    let weights = unsafe { std::slice::from_raw_parts(left.cast::<u16>(), count) };
    let expanded: Vec<f32> = weights
        .iter()
        .map(|bits| f32::from_bits(u32::from(*bits) << 16))
        .collect();
    // SAFETY: expansion preserves shape and is disjoint from the output.
    unsafe { product(expanded.as_ptr(), right, out, rows, inner, cols) };
}
