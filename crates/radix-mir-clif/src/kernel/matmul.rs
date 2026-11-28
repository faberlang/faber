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
pub(crate) unsafe extern "C" fn product(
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

/// Per-thread widen scratch for [`product_bf16`]: cleared and refilled per call,
/// keeping its grown capacity so a steady product allocates nothing. `product`
/// never calls back into `product_bf16`, so the one borrow is never reentered.
#[cfg(target_os = "macos")]
thread_local! {
    static WIDEN: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Mixed BF16 weights / f32 activations. Widen each weight exactly once before
/// handing the complete product to the same SIMD/parallel BLAS implementation;
/// there is no scalar dot-product fallback or extra kernel launch.
///
/// # Safety
/// The product contract applies, except `left` exposes rows*inner BF16 cells.
#[cfg(target_os = "macos")]
pub(super) unsafe extern "C" fn product_bf16(
    left: *const u16,
    right: *const f32,
    out: *mut f32,
    rows: i32,
    inner: i32,
    cols: i32,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    let count = rows.cast_unsigned() as usize * inner.cast_unsigned() as usize;
    // SAFETY: checked shape and byte length cover this whole BF16 snapshot.
    let weights = unsafe { std::slice::from_raw_parts(left, count) };
    let widened = WIDEN.with(|buffer| {
        let mut buffer = buffer.borrow_mut();
        buffer.clear();
        buffer.extend(
            weights
                .iter()
                .map(|cell| f32::from_bits(u32::from(*cell) << 16)),
        );
        // The buffer outlives the borrow; `product` never refills it.
        buffer.as_ptr()
    });
    // SAFETY: widening preserves shape; the other buffers obey the product contract.
    unsafe { product(widened, right, out, rows, inner, cols) };
}
