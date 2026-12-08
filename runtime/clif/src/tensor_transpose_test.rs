//! Shared-storage strided transpose view tests for the CLIF AOT host runtime.

use super::{
    __faber_clif_v1_frame_enter, __faber_clif_v1_frame_leave, __faber_clif_v1_packed_tensor_create,
    __faber_clif_v1_tensor_copy_into, __faber_clif_v1_tensor_create,
    __faber_clif_v1_tensor_duplicate, __faber_clif_v1_tensor_extent,
    __faber_clif_v1_tensor_extremum, __faber_clif_v1_tensor_fill, __faber_clif_v1_tensor_fill_row,
    __faber_clif_v1_tensor_flatten, __faber_clif_v1_tensor_fma, __faber_clif_v1_tensor_from_flat,
    __faber_clif_v1_tensor_get, __faber_clif_v1_tensor_get_opt, __faber_clif_v1_tensor_index,
    __faber_clif_v1_tensor_ldexp_scalar, __faber_clif_v1_tensor_ldexp_tensor,
    __faber_clif_v1_tensor_length, __faber_clif_v1_tensor_lift, __faber_clif_v1_tensor_map,
    __faber_clif_v1_tensor_map2, __faber_clif_v1_tensor_matmul, __faber_clif_v1_tensor_mean,
    __faber_clif_v1_tensor_narrow_checked, __faber_clif_v1_tensor_rows, __faber_clif_v1_tensor_set,
    __faber_clif_v1_tensor_shape, __faber_clif_v1_tensor_shaped_compare,
    __faber_clif_v1_tensor_sum, __faber_clif_v1_tensor_transpose, TAG_FLOAT, TAG_INT, host,
};
use crate::{Arena, List, TAG_TENSOR, list_new_from, list_ref};

fn arena() -> &'static Arena {
    Box::leak(Box::new(Arena::new()))
}

fn shape_list(arena: *const Arena, extents: &[i64]) -> *mut List {
    let cells: Vec<(i32, i64)> = extents.iter().map(|&extent| (TAG_INT, extent)).collect();
    list_new_from(arena, &cells)
}

fn cells_of(list: *mut List) -> Vec<(i32, i64)> {
    // SAFETY: live list handle for the test.
    unsafe { list_ref(list).items.as_slice() }.to_vec()
}

fn f32_tensor_from(arena: *const Arena, shape: &[i64], values: &[f32]) -> i64 {
    let cells: Vec<(i32, i64)> = values
        .iter()
        .map(|&v| (TAG_FLOAT, f64::from(v).to_bits() as i64))
        .collect();
    // SAFETY: live arena and lists.
    unsafe {
        __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, &cells),
            shape_list(arena, shape),
            0,
            TAG_FLOAT,
            0,
            0,
        )
    }
}

fn f64_tensor_from(arena: *const Arena, shape: &[i64], values: &[f64]) -> i64 {
    let cells: Vec<(i32, i64)> = values
        .iter()
        .map(|&v| (TAG_FLOAT, v.to_bits() as i64))
        .collect();
    // SAFETY: live arena and lists.
    unsafe {
        __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, &cells),
            shape_list(arena, shape),
            1,
            TAG_FLOAT,
            0,
            0,
        )
    }
}

fn i64_tensor_from(arena: *const Arena, shape: &[i64], values: &[i64]) -> i64 {
    let cells: Vec<(i32, i64)> = values.iter().map(|&v| (TAG_INT, v)).collect();
    // SAFETY: live arena and lists.
    unsafe {
        __faber_clif_v1_tensor_from_flat(
            arena,
            list_new_from(arena, &cells),
            shape_list(arena, shape),
            3,
            TAG_INT,
            0,
            0,
        )
    }
}

fn read_f64(arena: *const Arena, handle: i64, coords: &[i64]) -> f64 {
    // SAFETY: live arena and handle.
    let bits = unsafe { __faber_clif_v1_tensor_get(arena, handle, shape_list(arena, coords)) };
    f64::from_bits(bits as u64)
}

fn flatten_f64(arena: *const Arena, handle: i64) -> Vec<f64> {
    // SAFETY: live arena and handle.
    let flat = unsafe { __faber_clif_v1_tensor_flatten(arena, handle, TAG_FLOAT) };
    cells_of(flat)
        .into_iter()
        .map(|(_, bits)| f64::from_bits(bits as u64))
        .collect()
}

fn flatten_i64(arena: *const Arena, handle: i64) -> Vec<i64> {
    // SAFETY: live arena and handle.
    let flat = unsafe { __faber_clif_v1_tensor_flatten(arena, handle, TAG_INT) };
    cells_of(flat).into_iter().map(|(_, bits)| bits).collect()
}

#[test]
fn non_square_transpose_shape_indexing_flatten_and_double_transpose() {
    let arena = arena();
    // 2x3 matrix:
    //   [1, 2, 3]
    //   [4, 5, 6]
    let source = i64_tensor_from(arena, &[2, 3], &[1, 2, 3, 4, 5, 6]);
    let view = unsafe { __faber_clif_v1_tensor_transpose(arena, source) };

    assert_eq!(
        cells_of(unsafe { __faber_clif_v1_tensor_shape(arena, view) }),
        [(TAG_INT, 3), (TAG_INT, 2)]
    );
    assert_eq!(unsafe { __faber_clif_v1_tensor_extent(arena, view, 0) }, 3);
    assert_eq!(unsafe { __faber_clif_v1_tensor_extent(arena, view, 1) }, 2);
    assert_eq!(unsafe { __faber_clif_v1_tensor_length(arena, view) }, 6);

    // Coordinate reads swap axes.
    for r in 0..3 {
        for c in 0..2 {
            let v_rc =
                unsafe { __faber_clif_v1_tensor_get(arena, view, shape_list(arena, &[r, c])) };
            let s_cr =
                unsafe { __faber_clif_v1_tensor_get(arena, source, shape_list(arena, &[c, r])) };
            assert_eq!(v_rc, s_cr, "view[{r}, {c}] must match source[{c}, {r}]");
        }
    }

    // Linear logical reads follow transposed row-major order, not untransposed storage order.
    let linear: Vec<i64> = (0..6)
        .map(|i| unsafe { __faber_clif_v1_tensor_index(arena, view, i) })
        .collect();
    assert_eq!(linear, [1, 4, 2, 5, 3, 6]);
    assert_eq!(flatten_i64(arena, view), [1, 4, 2, 5, 3, 6]);

    // Optional reads enforce the transposed bounds [3, 2].
    let present =
        unsafe { __faber_clif_v1_tensor_get_opt(arena, view, shape_list(arena, &[2, 1])) };
    assert_ne!(present, 0);
    assert_eq!(
        unsafe { crate::__faber_clif_v1_opt_bits(arena, present as *const crate::Present) },
        6
    );
    assert_eq!(
        unsafe { __faber_clif_v1_tensor_get_opt(arena, view, shape_list(arena, &[1, 2])) },
        0,
        "column 2 is out of bounds for transposed [3, 2]"
    );

    // Double transpose restores original shape, order, and shared storage.
    let double = unsafe { __faber_clif_v1_tensor_transpose(arena, view) };
    assert_eq!(
        cells_of(unsafe { __faber_clif_v1_tensor_shape(arena, double) }),
        [(TAG_INT, 2), (TAG_INT, 3)]
    );
    assert_eq!(flatten_i64(arena, double), [1, 2, 3, 4, 5, 6]);
    unsafe { __faber_clif_v1_tensor_set(arena, double, shape_list(arena, &[1, 2]), TAG_INT, 60) };
    assert_eq!(
        unsafe { __faber_clif_v1_tensor_get(arena, source, shape_list(arena, &[1, 2])) },
        60
    );
    assert_eq!(
        unsafe { __faber_clif_v1_tensor_get(arena, view, shape_list(arena, &[2, 1])) },
        60
    );
}

#[test]
fn transpose_view_aliases_storage_duplicates_independently_and_survives_parent_gc() {
    let arena = arena();
    let parent = f64_tensor_from(arena, &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let view = unsafe { __faber_clif_v1_tensor_transpose(arena, parent) };

    // Mutation through parent is immediately visible in transposed view and vice versa.
    unsafe {
        __faber_clif_v1_tensor_set(
            arena,
            parent,
            shape_list(arena, &[0, 2]),
            TAG_FLOAT,
            99.0_f64.to_bits() as i64,
        );
    }
    assert_eq!(read_f64(arena, view, &[2, 0]), 99.0);
    unsafe {
        __faber_clif_v1_tensor_set(
            arena,
            view,
            shape_list(arena, &[1, 1]),
            TAG_FLOAT,
            (-7.5_f64).to_bits() as i64,
        );
    }
    assert_eq!(read_f64(arena, parent, &[1, 1]), -7.5);

    // Duplicate materializes independent contiguous storage in transposed logical order.
    let copy = unsafe { __faber_clif_v1_tensor_duplicate(arena, view) };
    assert_eq!(flatten_f64(arena, copy), [1.0, 4.0, 2.0, -7.5, 99.0, 6.0]);
    unsafe {
        __faber_clif_v1_tensor_set(
            arena,
            copy,
            shape_list(arena, &[0, 0]),
            TAG_FLOAT,
            500.0_f64.to_bits() as i64,
        );
    }
    assert_eq!(read_f64(arena, view, &[0, 0]), 1.0);
    assert_eq!(read_f64(arena, parent, &[0, 0]), 1.0);

    // Aliased in-place copy_into(square, square.transpose()) snapshots before writing.
    let square = i64_tensor_from(arena, &[2, 2], &[1, 2, 3, 4]);
    let square_t = unsafe { __faber_clif_v1_tensor_transpose(arena, square) };
    unsafe { __faber_clif_v1_tensor_copy_into(arena, square, square_t) };
    assert_eq!(flatten_i64(arena, square), [1, 3, 2, 4]);

    // In-place fill and fill_row through a transposed view mutate shared storage.
    let fill_base = i64_tensor_from(arena, &[2, 3], &[0, 0, 0, 0, 0, 0]);
    let fill_view = unsafe { __faber_clif_v1_tensor_transpose(arena, fill_base) };
    let row_vals = i64_tensor_from(arena, &[3], &[10, 20, 30]);
    unsafe { __faber_clif_v1_tensor_fill_row(arena, fill_view, row_vals, 0) };
    assert_eq!(flatten_i64(arena, fill_view), [10, 10, 20, 20, 30, 30]);
    assert_eq!(flatten_i64(arena, fill_base), [10, 20, 30, 10, 20, 30]);
    unsafe { __faber_clif_v1_tensor_fill(arena, fill_view, TAG_INT, 42, 0) };
    assert_eq!(flatten_i64(arena, fill_base), [42, 42, 42, 42, 42, 42]);

    // Lifetime / GC: root only `view`, let `parent` be swept, verify `view` stays intact.
    let frame = unsafe { __faber_clif_v1_frame_enter(arena, 1) };
    unsafe { frame.write(view) };
    for _ in 0..128 {
        unsafe {
            __faber_clif_v1_tensor_create(arena, TAG_INT, 0, shape_list(arena, &[4]), 3);
        }
    }
    assert!(
        unsafe { host(arena) }.live(parent).is_none(),
        "unrooted parent handle should be collected"
    );
    assert!(
        unsafe { host(arena) }.live(view).is_some(),
        "rooted transpose view must survive parent collection"
    );
    assert_eq!(flatten_f64(arena, view), [1.0, 4.0, 2.0, -7.5, 99.0, 6.0]);
    unsafe { __faber_clif_v1_frame_leave(arena, frame) };
}

#[test]
fn non_square_transpose_matmul_vjp_and_batched_products_match_reference() {
    let arena = arena();
    // Forward: y = x [2, 3] * w [3, 4] -> [2, 4]
    // Backward VJP: dx = dy [2, 4] * w^T [4, 3] -> [2, 3], dw = x^T [3, 2] * dy [2, 4] -> [3, 4]
    let x = f32_tensor_from(arena, &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let w = f32_tensor_from(
        arena,
        &[3, 4],
        &[
            1.0, 0.0, 2.0, -1.0, // row 0
            0.5, 1.0, -1.0, 2.0, // row 1
            2.0, -0.5, 1.0, 0.0, // row 2
        ],
    );
    let dy = f32_tensor_from(arena, &[2, 4], &[1.0, -2.0, 0.5, 3.0, -1.0, 2.0, 1.5, -0.5]);

    let w_t = unsafe { __faber_clif_v1_tensor_transpose(arena, w) };
    let x_t = unsafe { __faber_clif_v1_tensor_transpose(arena, x) };
    let w_t_copy = unsafe { __faber_clif_v1_tensor_duplicate(arena, w_t) };
    let x_t_copy = unsafe { __faber_clif_v1_tensor_duplicate(arena, x_t) };

    let dx = unsafe { __faber_clif_v1_tensor_matmul(arena, dy, w_t, 0) };
    let dx_ref = unsafe { __faber_clif_v1_tensor_matmul(arena, dy, w_t_copy, 0) };
    assert_eq!(
        cells_of(unsafe { __faber_clif_v1_tensor_shape(arena, dx) }),
        [(TAG_INT, 2), (TAG_INT, 3)]
    );
    assert_eq!(flatten_f64(arena, dx), flatten_f64(arena, dx_ref));
    // Expected dx[0, 0] = 1*1 + (-2)*0 + 0.5*2 + 3*(-1) = -1.0
    // Expected dx[0, 1] = 1*0.5 + (-2)*1 + 0.5*(-1) + 3*2 = 4.0
    // Expected dx[0, 2] = 1*2 + (-2)*(-0.5) + 0.5*1 + 3*0 = 3.5
    // Expected dx[1, 0] = -1*1 + 2*0 + 1.5*2 + (-0.5)*(-1) = 2.5
    // Expected dx[1, 1] = -1*0.5 + 2*1 + 1.5*(-1) + (-0.5)*2 = -1.0
    // Expected dx[1, 2] = -1*2 + 2*(-0.5) + 1.5*1 + (-0.5)*0 = -1.5
    assert_eq!(flatten_f64(arena, dx), [-1.0, 4.0, 3.5, 2.5, -1.0, -1.5]);

    let dw = unsafe { __faber_clif_v1_tensor_matmul(arena, x_t, dy, 0) };
    let dw_ref = unsafe { __faber_clif_v1_tensor_matmul(arena, x_t_copy, dy, 0) };
    assert_eq!(
        cells_of(unsafe { __faber_clif_v1_tensor_shape(arena, dw) }),
        [(TAG_INT, 3), (TAG_INT, 4)]
    );
    assert_eq!(flatten_f64(arena, dw), flatten_f64(arena, dw_ref));
    assert_eq!(
        flatten_f64(arena, dw),
        [
            -3.0, 6.0, 6.5, 1.0, // row 0: 1*dy[0] + 4*dy[1]
            -3.0, 6.0, 8.5, 3.5, // row 1: 2*dy[0] + 5*dy[1]
            -3.0, 6.0, 10.5, 6.0, // row 2: 3*dy[0] + 6*dy[1]
        ]
    );

    // Self-aliased Gram products: x * x^T [2, 2] and x^T * x [3, 3].
    let xxt = unsafe { __faber_clif_v1_tensor_matmul(arena, x, x_t, 0) };
    assert_eq!(flatten_f64(arena, xxt), [14.0, 32.0, 32.0, 77.0]);
    let xtx = unsafe { __faber_clif_v1_tensor_matmul(arena, x_t, x, 0) };
    assert_eq!(
        flatten_f64(arena, xtx),
        [17.0, 22.0, 27.0, 22.0, 29.0, 36.0, 27.0, 36.0, 45.0]
    );

    // Transposed matrix-vector product: x^T [3, 2] * v [2] -> [3].
    let v = f32_tensor_from(arena, &[2], &[10.0, 1.0]);
    let mv = unsafe { __faber_clif_v1_tensor_matmul(arena, x_t, v, 0) };
    assert_eq!(flatten_f64(arena, mv), [14.0, 25.0, 36.0]);

    // Batched rank-3 transpose: [2, 2, 3]^T -> [2, 3, 2], multiplied by [2, 2, 2] -> [2, 3, 2].
    let b_left = i64_tensor_from(arena, &[2, 2, 3], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    let b_left_t = unsafe { __faber_clif_v1_tensor_transpose(arena, b_left) };
    let b_right = i64_tensor_from(arena, &[2, 2, 2], &[1, 0, 0, 1, 2, 0, 0, 2]);
    let b_out = unsafe { __faber_clif_v1_tensor_matmul(arena, b_left_t, b_right, 3) };
    assert_eq!(
        cells_of(unsafe { __faber_clif_v1_tensor_shape(arena, b_out) }),
        [(TAG_INT, 2), (TAG_INT, 3), (TAG_INT, 2)]
    );
    assert_eq!(
        flatten_i64(arena, b_out),
        [1, 4, 2, 5, 3, 6, 14, 20, 16, 22, 18, 24]
    );

    // Exact issue #12509 matmul backward math:
    // x = [[1, -2], [0.5, 1]], w = [[2, 1], [1, 2]]
    // z = x * w = [[0, -3], [2, 2.5]], y = relu(z) = [[0, 0], [2, 2.5]]
    // upstream = 2.0, dy = upstream * y * relu'(z) = [[0, 0], [4, 5]]
    let rx = f32_tensor_from(arena, &[2, 2], &[1.0, -2.0, 0.5, 1.0]);
    let rw = f32_tensor_from(arena, &[2, 2], &[2.0, 1.0, 1.0, 2.0]);
    let rdy = f32_tensor_from(arena, &[2, 2], &[0.0, 0.0, 4.0, 5.0]);
    let rw_t = unsafe { __faber_clif_v1_tensor_transpose(arena, rw) };
    let rx_t = unsafe { __faber_clif_v1_tensor_transpose(arena, rx) };
    let rdx = unsafe { __faber_clif_v1_tensor_matmul(arena, rdy, rw_t, 0) };
    let rdw = unsafe { __faber_clif_v1_tensor_matmul(arena, rx_t, rdy, 0) };
    assert_eq!(flatten_f64(arena, rdx), [0.0, 0.0, 13.0, 14.0]);
    assert_eq!(flatten_f64(arena, rdw), [2.0, 2.5, 4.0, 5.0]);
}

#[test]
fn non_square_transpose_downstream_lift_compare_reductions_maps_and_rows() {
    let arena = arena();
    // a: [2, 3] = [[1, 2, 3], [4, 5, 6]], a_t: [3, 2] = [[1, 4], [2, 5], [3, 6]]
    let a = f64_tensor_from(arena, &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let a_t = unsafe { __faber_clif_v1_tensor_transpose(arena, a) };
    let b = f64_tensor_from(arena, &[3, 2], &[10.0, 20.0, 30.0, 40.0, 50.0, 60.0]);

    // Elementwise lift (add) against contiguous [3, 2] and against self.
    let added = unsafe { __faber_clif_v1_tensor_lift(arena, 0, TAG_TENSOR, a_t, TAG_TENSOR, b, 1) };
    assert_eq!(
        flatten_f64(arena, added),
        [11.0, 24.0, 32.0, 45.0, 53.0, 66.0]
    );
    let doubled =
        unsafe { __faber_clif_v1_tensor_lift(arena, 0, TAG_TENSOR, a_t, TAG_TENSOR, a_t, 1) };
    assert_eq!(
        flatten_f64(arena, doubled),
        [2.0, 8.0, 4.0, 10.0, 6.0, 12.0]
    );

    // Shaped compare honors transposed element order.
    let cmp_lt =
        unsafe { __faber_clif_v1_tensor_shaped_compare(arena, 0, TAG_TENSOR, a_t, TAG_TENSOR, b) };
    assert_eq!(cmp_lt, 1);
    let tight = f64_tensor_from(arena, &[3, 2], &[2.0, 5.0, 3.0, 6.0, 4.0, 7.0]);
    assert_eq!(
        unsafe {
            __faber_clif_v1_tensor_shaped_compare(arena, 0, TAG_TENSOR, a_t, TAG_TENSOR, tight)
        },
        1
    );
    let fails_transposed = f64_tensor_from(arena, &[3, 2], &[2.0, 3.5, 3.0, 6.0, 4.0, 7.0]);
    assert_eq!(
        unsafe {
            __faber_clif_v1_tensor_shaped_compare(
                arena,
                0,
                TAG_TENSOR,
                a_t,
                TAG_TENSOR,
                fails_transposed,
            )
        },
        0,
        "a_t[0, 1] is 4.0 (not 2.0), which must fail < 3.5"
    );

    // Reductions: sum, mean, extremum (and empty transpose).
    let sum_bits = unsafe { __faber_clif_v1_tensor_sum(arena, a_t, 1) };
    assert_eq!(f64::from_bits(sum_bits as u64), 21.0);
    assert_eq!(unsafe { __faber_clif_v1_tensor_mean(arena, a_t) }, 3.5);
    let max_opt = unsafe { __faber_clif_v1_tensor_extremum(arena, a_t, 1, std::ptr::null()) };
    let min_opt = unsafe { __faber_clif_v1_tensor_extremum(arena, a_t, 0, std::ptr::null()) };
    assert_eq!(
        f64::from_bits(unsafe { crate::__faber_clif_v1_opt_bits(arena, max_opt) } as u64),
        6.0
    );
    assert_eq!(
        f64::from_bits(unsafe { crate::__faber_clif_v1_opt_bits(arena, min_opt) } as u64),
        1.0
    );

    let empty = f64_tensor_from(arena, &[0, 3], &[]);
    let empty_t = unsafe { __faber_clif_v1_tensor_transpose(arena, empty) };
    assert_eq!(
        cells_of(unsafe { __faber_clif_v1_tensor_shape(arena, empty_t) }),
        [(TAG_INT, 3), (TAG_INT, 0)]
    );
    assert!(unsafe { __faber_clif_v1_tensor_mean(arena, empty_t) }.is_nan());
    assert_eq!(
        f64::from_bits(unsafe { __faber_clif_v1_tensor_sum(arena, empty_t, 1) } as u64),
        0.0
    );

    // Row ops: sum_axis on transposed [3, 2] distinguishes row vs column sums.
    // a_t = [[1, 4], [2, 5], [3, 6]] -> axis 0 = [6, 15], axis 1 = [5, 7, 9]
    let sum_axis0 = unsafe { __faber_clif_v1_tensor_rows(arena, a_t, 9, 0, 0.0, 0, 1) };
    let sum_axis1 = unsafe { __faber_clif_v1_tensor_rows(arena, a_t, 9, 1, 0.0, 0, 1) };
    assert_eq!(flatten_f64(arena, sum_axis0), [6.0, 15.0]);
    assert_eq!(flatten_f64(arena, sum_axis1), [5.0, 7.0, 9.0]);

    // Map / map2 / ldexp / fma / narrow_checked over transposed views.
    let as_f32 = unsafe { __faber_clif_v1_tensor_map(arena, a_t, 102, 0) };
    assert_eq!(flatten_f64(arena, as_f32), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

    let hyp = unsafe { __faber_clif_v1_tensor_map2(arena, a_t, b, 1, 1) };
    assert_eq!(
        flatten_f64(arena, hyp)[1],
        4.0_f64.hypot(20.0),
        "map2 must pair a_t[0, 1] = 4.0 with b[0, 1] = 20.0"
    );

    let scaled = unsafe { __faber_clif_v1_tensor_ldexp_scalar(arena, a_t, 1, 0, 1) };
    assert_eq!(flatten_f64(arena, scaled), [2.0, 8.0, 4.0, 10.0, 6.0, 12.0]);

    let exps = i64_tensor_from(arena, &[2, 3], &[1, 2, 0, 3, 0, 1]);
    let exps_t = unsafe { __faber_clif_v1_tensor_transpose(arena, exps) };
    let scaled_t = unsafe { __faber_clif_v1_tensor_ldexp_tensor(arena, a_t, exps_t, 0, 1) };
    // a_t = [1, 4, 2, 5, 3, 6], exps_t = [1, 3, 2, 0, 0, 1] -> [2, 32, 8, 5, 3, 12]
    assert_eq!(
        flatten_f64(arena, scaled_t),
        [2.0, 32.0, 8.0, 5.0, 3.0, 12.0]
    );

    let fused = unsafe { __faber_clif_v1_tensor_fma(arena, a_t, b, a_t, 1) };
    // a_t * b + a_t = [11, 84, 62, 205, 153, 366]
    assert_eq!(
        flatten_f64(arena, fused),
        [11.0, 84.0, 62.0, 205.0, 153.0, 366.0]
    );

    let narrowed = unsafe { __faber_clif_v1_tensor_narrow_checked(arena, exps_t, 4) };
    assert_ne!(narrowed, 0);
    assert_eq!(flatten_i64(arena, narrowed), [1, 3, 2, 0, 0, 1]);
}

#[test]
fn packed_tensor_transpose_traps_with_invalid_view_message() {
    const CHILD: &str = "FABER_TEST_PACKED_TRANSPOSE_TRAP";
    if std::env::var(CHILD).is_ok() {
        let arena = arena();
        let packed = unsafe {
            __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[3, 4]), 6, 0)
        };
        unsafe { __faber_clif_v1_tensor_transpose(arena, packed) };
        panic!("packed tensor transpose returned");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "tensor::transpose_test::packed_tensor_transpose_traps_with_invalid_view_message",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "error: tensor transpose view is invalid\n"
    );
}
