//! Behavior proofs for the host-tensor registry, collector and arithmetic.

use super::{
    __faber_clif_v1_packed_tensor_create, __faber_clif_v1_packed_tensor_flatten,
    __faber_clif_v1_packed_tensor_from_bytes, __faber_clif_v1_packed_tensor_from_flat,
    __faber_clif_v1_packed_tensor_from_words, __faber_clif_v1_packed_tensor_get,
    __faber_clif_v1_packed_tensor_index, __faber_clif_v1_packed_tensor_reshape,
    __faber_clif_v1_packed_tensor_set, __faber_clif_v1_packed_tensor_set_index,
    __faber_clif_v1_packed_tensor_slice, __faber_clif_v1_packed_tensor_slice_nd,
    __faber_clif_v1_packed_tensor_to_bytes, __faber_clif_v1_packed_tensor_to_words,
    __faber_clif_v1_packed_tensor_transpose, __faber_clif_v1_tensor_copy_into,
    __faber_clif_v1_tensor_create, __faber_clif_v1_tensor_duplicate, __faber_clif_v1_tensor_extent,
    __faber_clif_v1_tensor_fill, __faber_clif_v1_tensor_fill_row,
    __faber_clif_v1_tensor_from_bytes, __faber_clif_v1_tensor_get, __faber_clif_v1_tensor_length,
    __faber_clif_v1_tensor_lift, __faber_clif_v1_tensor_matmul, __faber_clif_v1_tensor_mean,
    __faber_clif_v1_tensor_narrow_checked, __faber_clif_v1_tensor_narrow_failure,
    __faber_clif_v1_tensor_pin, __faber_clif_v1_tensor_rows, __faber_clif_v1_tensor_set,
    __faber_clif_v1_tensor_shape, __faber_clif_v1_tensor_sum, DenseKind, TAG_FLOAT, TAG_INT,
    TAG_LIST, Tensor, TensorHost, TensorSlot, host,
};
use crate::arena_region::{RegionAllocator, collect};
use crate::{Arena, List, list_new_from, test_arena_ptr};

/// The test arena pointer; one arena per test thread.
fn arena() -> *const Arena {
    test_arena_ptr()
}

fn allocator() -> RegionAllocator {
    // SAFETY: the test's thread-local arena outlives all tensors and hosts.
    unsafe { RegionAllocator::new(arena()) }
}

/// A shape list handle of integer cells.
fn shape_list(arena: *const Arena, extents: &[i64]) -> *mut List {
    let cells: Vec<(i32, i64)> = extents.iter().map(|&extent| (TAG_INT, extent)).collect();
    list_new_from(arena, &cells)
}

/// Create one filled f64 tensor and return its handle.
fn f64_tensor(arena: *const Arena, fill: f64, shape: &[i64]) -> i64 {
    let fill_bits = fill.to_bits() as i64;
    // SAFETY: the test arena is live; the shape list is a live handle.
    unsafe {
        __faber_clif_v1_tensor_create(arena, TAG_FLOAT, fill_bits, shape_list(arena, shape), 1)
    }
}

/// One tensor's element as f64.
fn element(arena: *const Arena, handle: i64, index: &[i64]) -> f64 {
    let cells: Vec<(i32, i64)> = index.iter().map(|&i| (TAG_INT, i)).collect();
    let index = list_new_from(arena, &cells);
    // SAFETY: live handles for the call.
    let bits = unsafe { __faber_clif_v1_tensor_get(arena, handle, index) };
    f64::from_bits(bits as u64)
}

#[test]
fn object_tensor_seed_predicate_preserves_backed_rank_zero_cells() {
    let arena = arena();
    // SAFETY: all handles belong to the live test arena.
    unsafe {
        let empty = super::__faber_clif_v1_tensor_empty(arena);
        let scalar = f64_tensor(arena, 3.5, &[]);
        assert_eq!(super::__faber_clif_v1_tensor_unbacked_seed(arena, empty), 0);
        assert_eq!(
            super::__faber_clif_v1_tensor_unbacked_seed(arena, scalar),
            0
        );
        assert_eq!(element(arena, scalar, &[]), 3.5);
    }
}

/// Linear projections preserve scalar carriers at every rank and allocate no arena cells.
#[test]
fn tensor_linear_index_matches_coordinate_reads_without_allocating() {
    let arena = arena();
    for (kind, tag, fill) in [
        (0, TAG_FLOAT, f64::to_bits(1.25) as i64),
        (1, TAG_FLOAT, f64::to_bits(-2.5) as i64),
        (2, TAG_INT, i64::from(i32::MIN)),
        (3, TAG_INT, i64::MIN),
        (4, TAG_INT, 255),
        (5, TAG_INT, i64::from(u32::MAX)),
        (6, TAG_INT, -1),
        (7, super::TAG_BOOL, 1),
    ] {
        // SAFETY: the test arena and newly allocated shape list are live.
        let handle = unsafe {
            __faber_clif_v1_tensor_create(arena, tag, fill, shape_list(arena, &[2, 3]), kind)
        };
        for i in 0..6 {
            // SAFETY: the tensor and coordinates are live; both values fit the cell kind.
            unsafe {
                __faber_clif_v1_tensor_set(
                    arena,
                    handle,
                    shape_list(arena, &[i / 3, i % 3]),
                    tag,
                    if i % 2 == 0 { fill } else { 0 },
                );
            }
        }
        let expected: Vec<_> = (0..6)
            .map(|i| {
                // SAFETY: all coordinates and the tensor handle are live and in bounds.
                unsafe {
                    __faber_clif_v1_tensor_get(arena, handle, shape_list(arena, &[i / 3, i % 3]))
                }
            })
            .collect();
        // SAFETY: this test owns the arena for the whole call.
        let allocations = unsafe { &*arena }.allocations();
        for (i, expected) in expected.into_iter().enumerate() {
            // SAFETY: the tensor handle is live and the linear index is in bounds.
            let bits = unsafe { super::__faber_clif_v1_tensor_index(arena, handle, i as i64) };
            assert_eq!(bits, expected, "kind {kind}, linear index {i}");
        }
        assert_eq!(unsafe { &*arena }.allocations(), allocations);
    }
}

/// A collection is due after enough registrations; force one for the test.
fn force_collection(host: &mut TensorHost) {
    host.registered_since_collection = usize::MAX;
}

/// Handles are generational: a freed slot's old handle stops resolving instead of
/// naming the tensor that reuses the slot.
#[test]
fn freed_handles_stop_resolving_by_generation() {
    let mut host = TensorHost::new(allocator());
    let first = host.register(TensorSlot::Dense(
        Tensor::filled(
            allocator(),
            DenseKind::F64,
            (TAG_FLOAT, f64::to_bits(0.0) as i64),
            collect(allocator(), [1]),
        )
        .unwrap(),
    ));
    force_collection(&mut host);
    host.collect_if_due(&[]);
    assert!(host.live(first).is_none());
    let second = host.register(TensorSlot::Dense(
        Tensor::filled(
            allocator(),
            DenseKind::F64,
            (TAG_FLOAT, f64::to_bits(0.0) as i64),
            collect(allocator(), [1]),
        )
        .unwrap(),
    ));
    assert_ne!(first, second);
    assert!(host.live(second).is_some());
}

/// A root frame keeps its tensors across a collection; closing it lets the next
/// collection free them.
#[test]
fn root_frames_keep_tensors_across_collections() {
    let arena = arena();
    // SAFETY: the test arena is live for the whole test.
    let handle = unsafe { host(arena) }.register(TensorSlot::Dense(
        Tensor::filled(
            allocator(),
            DenseKind::F64,
            (TAG_FLOAT, f64::to_bits(1.0) as i64),
            collect(allocator(), [1]),
        )
        .unwrap(),
    ));
    // SAFETY: the test arena is live; one word is within the root stack.
    let frame = unsafe { host(arena) }.roots.enter(1).expect("root frame");
    // SAFETY: the frame is one word inside the allocation.
    unsafe { *frame = handle };
    force_collection(unsafe { host(arena) });
    unsafe { host(arena) }.collect_if_due(&[]);
    assert!(
        unsafe { host(arena) }.live(handle).is_some(),
        "rooted tensor survives"
    );
    unsafe { host(arena) }.roots.leave(frame);
    force_collection(unsafe { host(arena) });
    unsafe { host(arena) }.collect_if_due(&[]);
    assert!(
        unsafe { host(arena) }.live(handle).is_none(),
        "unrooted tensor frees"
    );
}

/// A pinned tensor survives collections forever, as an aggregate-stored handle must.
#[test]
fn pinned_tensors_survive_collections() {
    let arena = arena();
    // SAFETY: the test arena is live for the whole test.
    let handle = unsafe { host(arena) }.register(TensorSlot::Dense(
        Tensor::filled(
            allocator(),
            DenseKind::F64,
            (TAG_FLOAT, f64::to_bits(2.0) as i64),
            collect(allocator(), [1]),
        )
        .unwrap(),
    ));
    assert!(unsafe { host(arena) }.pin(handle));
    for _ in 0..3 {
        force_collection(unsafe { host(arena) });
        unsafe { host(arena) }.collect_if_due(&[]);
    }
    assert!(unsafe { host(arena) }.live(handle).is_some());
}

/// Elementwise add over two tensors, read back by coordinate.
#[test]
fn tensor_lift_adds_two_tensors() {
    let arena = arena();
    let left = f64_tensor(arena, 2.0, &[2, 3]);
    let right = f64_tensor(arena, 3.5, &[2, 3]);
    // SAFETY: live arena; both handles name registry tensors.
    let sum = unsafe { __faber_clif_v1_tensor_lift(arena, 0, 19, left, 19, right, 1) };
    for row in 0..2 {
        for column in 0..3 {
            assert_eq!(element(arena, sum, &[row, column]), 5.5);
        }
    }
}

/// A scalar operand broadcasts over the whole tensor.
#[test]
fn tensor_lift_broadcasts_a_scalar() {
    let arena = arena();
    let tensor = f64_tensor(arena, 1.5, &[4]);
    let scalar = 3.0_f64.to_bits() as i64;
    // SAFETY: live arena; the handle names a registry tensor.
    let product =
        unsafe { __faber_clif_v1_tensor_lift(arena, 2, 19, tensor, TAG_FLOAT, scalar, 1) };
    for index in 0..4 {
        assert_eq!(element(arena, product, &[index]), 4.5);
    }
}

/// An integer tensor and a float scalar compute in the float domain and store
/// rounded once at the result width.
#[test]
fn tensor_lift_widens_int_tensor_by_float_scalar() {
    let arena = arena();
    let tensor = f64_tensor_of_ints(arena, &[3]);
    let scalar = 0.5_f64.to_bits() as i64;
    // SAFETY: live arena; the handle names a registry tensor.
    let sum = unsafe { __faber_clif_v1_tensor_lift(arena, 0, 19, tensor, TAG_FLOAT, scalar, 1) };
    assert_eq!(element(arena, sum, &[0]), 3.5);
}

/// A scalar broadcasts over each domain: binary64, binary32 and exact integer,
/// from either side.
#[test]
fn tensor_lift_broadcasts_a_scalar_in_each_domain() {
    let arena = arena();
    let scalar = 0.5_f64.to_bits() as i64;
    let doubles = float_tensor(arena, 1, &[1.5, 2.5], &[2]);
    // SAFETY: live arena; the handle names a registry tensor.
    let widened =
        unsafe { __faber_clif_v1_tensor_lift(arena, 0, 19, doubles, TAG_FLOAT, scalar, 1) };
    assert_eq!(element(arena, widened, &[0]), 2.0);
    assert_eq!(element(arena, widened, &[1]), 3.0);

    let singles = float_tensor(arena, 0, &[1.5, 2.5], &[2]);
    // SAFETY: live arena; the handle names a registry tensor.
    let rounded =
        unsafe { __faber_clif_v1_tensor_lift(arena, 0, 19, singles, TAG_FLOAT, scalar, 0) };
    assert_eq!(element(arena, rounded, &[0]), 2.0);
    assert_eq!(element(arena, rounded, &[1]), 3.0);

    let integers = int_tensor(arena, 3, &[3, 4], &[2]);
    // SAFETY: live arena; the handle names a registry tensor.
    let sums = unsafe { __faber_clif_v1_tensor_lift(arena, 0, 19, integers, TAG_INT, 4, 3) };
    assert_eq!(int_element(arena, sums, 0), 7);
    assert_eq!(int_element(arena, sums, 1), 8);

    // The scalar on the left broadcasts the same product.
    let factor = 3.0_f64.to_bits() as i64;
    // SAFETY: live arena; the handle names a registry tensor.
    let scaled =
        unsafe { __faber_clif_v1_tensor_lift(arena, 2, TAG_FLOAT, factor, 19, doubles, 1) };
    assert_eq!(element(arena, scaled, &[0]), 4.5);
    assert_eq!(element(arena, scaled, &[1]), 7.5);
}

/// The unsigned scalar tag preserves its high bit in either operand position.
#[test]
fn tensor_lift_unsigned_scalar_preserves_high_bit() {
    let arena = arena();
    let negative = int_tensor(arena, 3, &[-1, -2], &[2]);
    let positive = int_tensor(arena, 3, &[1, 2], &[2]);
    let high = (1_u64 << 63).cast_signed();
    // SAFETY: the arena and both tensor handles remain live for the calls.
    let sum =
        unsafe { __faber_clif_v1_tensor_lift(arena, 0, 19, negative, super::TAG_U64, high, 3) };
    // SAFETY: as above.
    let difference =
        unsafe { __faber_clif_v1_tensor_lift(arena, 1, super::TAG_U64, high, 19, positive, 3) };
    for result in [sum, difference] {
        assert_eq!(int_element(arena, result, 0), i128::from(i64::MAX));
        assert_eq!(int_element(arena, result, 1), i128::from(i64::MAX) - 1);
    }
}

/// A binary32 result rounds once at its store, from the value the wider domain
/// produced.
#[test]
fn tensor_lift_f32_result_rounds_once() {
    let arena = arena();
    let tensor = float_tensor(arena, 1, &[16_777_217.0], &[1]);
    let zero = 0.0_f64.to_bits() as i64;
    // SAFETY: live arena; the handle names a registry tensor.
    let narrowed = unsafe { __faber_clif_v1_tensor_lift(arena, 0, 19, tensor, TAG_FLOAT, zero, 0) };
    assert_eq!(element(arena, narrowed, &[0]), 16_777_216.0);
}

/// A binary32 lift rounds a wider scalar operand to binary32 before the
/// operation, so excess carrier precision never reaches the arithmetic.
#[test]
fn tensor_lift_rounds_wide_scalar_operands_to_binary32() {
    let arena = arena();
    let wide = 1.0_f64 + 2_f64.powi(-24);
    #[allow(clippy::cast_possible_truncation)]
    let rounded = f64::from(wide as f32);
    assert_eq!(rounded, 1.0, "the scalar is a binary32 tie");
    // The four operand values mirror the native binary32 probe: without operand
    // rounding, add and subtract keep a nonzero residue, multiply gains a bit,
    // and divide loses one.
    let cases = [
        (0, -1.0_f64, 0.0_f64),
        (1, 1.0, 0.0),
        (2, 1.5, 1.5),
        (3, 1.0, 1.0),
    ];
    for (op, input, expected) in cases {
        let tensor = float_tensor(arena, 0, &[input], &[1]);
        // SAFETY: live arena; the handle names a registry tensor and the scalar
        // cell carries binary64 bits.
        let result = unsafe {
            __faber_clif_v1_tensor_lift(arena, op, 19, tensor, TAG_FLOAT, wide.to_bits() as i64, 0)
        };
        assert_eq!(
            element(arena, result, &[0]).to_bits(),
            expected.to_bits(),
            "operator {op}"
        );
    }
}

/// One tensor of `kind` filled from binary64 cells in row-major order.
fn float_tensor(arena: *const Arena, kind: i64, values: &[f64], shape: &[i64]) -> i64 {
    // SAFETY: live arena; the shape list is a live handle.
    let tensor = unsafe {
        __faber_clif_v1_tensor_create(arena, TAG_FLOAT, 0, shape_list(arena, shape), kind)
    };
    for (index, value) in values.iter().enumerate() {
        let index = coordinate(arena, shape, index);
        // SAFETY: live arena and handles; the store is a float cell.
        unsafe {
            __faber_clif_v1_tensor_set(arena, tensor, index, TAG_FLOAT, value.to_bits() as i64)
        };
    }
    tensor
}

/// One tensor of `kind` filled from exact integer cells in row-major order.
fn int_tensor(arena: *const Arena, kind: i64, values: &[i64], shape: &[i64]) -> i64 {
    // SAFETY: live arena; the shape list is a live handle.
    let tensor =
        unsafe { __faber_clif_v1_tensor_create(arena, TAG_INT, 0, shape_list(arena, shape), kind) };
    for (index, value) in values.iter().enumerate() {
        let index = coordinate(arena, shape, index);
        // SAFETY: live arena and handles; the store is an integer cell.
        unsafe { __faber_clif_v1_tensor_set(arena, tensor, index, TAG_INT, *value) };
    }
    tensor
}

/// The coordinate list of one flat position under `shape`.
fn coordinate(arena: *const Arena, shape: &[i64], flat: usize) -> *mut List {
    let mut cells: Vec<(i32, i64)> = vec![(TAG_INT, 0); shape.len()];
    let mut remaining = flat;
    for axis in (0..shape.len()).rev() {
        let extent = usize::try_from(shape[axis]).unwrap();
        cells[axis].1 = i64::try_from(remaining % extent).unwrap();
        remaining /= extent;
    }
    list_new_from(arena, &cells)
}

/// One element as its exact integer carrier.
fn int_element(arena: *const Arena, handle: i64, offset: usize) -> i128 {
    // SAFETY: live arena; the handle names a registry tensor.
    unsafe { host(arena) }
        .get(handle)
        .int_at(offset)
        .expect("an integer cell")
}

/// One i64-kind tensor filled from integer cells.
fn f64_tensor_of_ints(arena: *const Arena, values: &[i64]) -> i64 {
    // SAFETY: live arena; the shape list is a live handle.
    let tensor = unsafe {
        __faber_clif_v1_tensor_create(
            arena,
            TAG_INT,
            0,
            shape_list(arena, &[values.len() as i64]),
            3,
        )
    };
    for (index, value) in values.iter().enumerate() {
        let cells: Vec<(i32, i64)> = vec![(TAG_INT, i64::try_from(index).unwrap())];
        let index = list_new_from(arena, &cells);
        // SAFETY: live arena and handles; the store fits i64.
        unsafe { __faber_clif_v1_tensor_set(arena, tensor, index, TAG_INT, *value) };
    }
    tensor
}

/// The matrix product follows the interpreter's i/k/j accumulation, which the
/// checksum oracle observes; prove it on a small known product.
#[test]
fn tensor_matmul_multiplies_rank_two() {
    let arena = arena();
    let left = f64_tensor(arena, 2.0, &[2, 2]);
    let right = f64_tensor(arena, 3.0, &[2, 2]);
    // SAFETY: live arena; both handles name registry tensors.
    let product = unsafe { __faber_clif_v1_tensor_matmul(arena, left, right, 1) };
    assert_eq!(element(arena, product, &[0, 0]), 12.0);
    assert_eq!(element(arena, product, &[1, 1]), 12.0);
}

/// A contracted sum whose terms cancel keeps the interpreter's per-cell order:
/// one-plus-a-huge term loses the one and lands on exactly zero.
#[test]
fn tensor_matmul_keeps_the_contracted_order_under_cancellation() {
    let arena = arena();
    let left = float_tensor(arena, 1, &[1.0e16, 1.0, -1.0e16], &[1, 3]);
    let right = float_tensor(arena, 1, &[1.0, 1.0, 1.0], &[3, 1]);
    // SAFETY: live arena; both handles name registry tensors.
    let product = unsafe { __faber_clif_v1_tensor_matmul(arena, left, right, 1) };
    assert_eq!(element(arena, product, &[0, 0]), 0.0);

    // The separate vector kernel must preserve the same order too.
    let vector = float_tensor(arena, 1, &[1.0, 1.0, 1.0], &[3]);
    // SAFETY: live arena; both handles name registry tensors.
    let vector_product = unsafe { __faber_clif_v1_tensor_matmul(arena, left, vector, 1) };
    assert_eq!(element(arena, vector_product, &[0]), 0.0);
}

/// Cancellation order is preserved across both row and column tile boundaries.
#[test]
fn tensor_matmul_cancellation_across_tiles() {
    let arena = arena();
    let mut left_values = vec![0.0; 65 * 3];
    for row in left_values.chunks_mut(3) {
        row.copy_from_slice(&[1.0e16, 1.0, -1.0e16]);
    }
    let left = float_tensor(arena, 1, &left_values, &[65, 3]);
    let right = float_tensor(arena, 1, &vec![1.0; 3 * 65], &[3, 65]);
    let vector = float_tensor(arena, 1, &[1.0, 1.0, 1.0], &[3]);
    // SAFETY: the arena and tensor handles are live.
    let matrix_product = unsafe { __faber_clif_v1_tensor_matmul(arena, left, right, 1) };
    // SAFETY: the arena and tensor handles are live.
    let vector_product = unsafe { __faber_clif_v1_tensor_matmul(arena, left, vector, 1) };
    for row in 0..65 {
        assert_eq!(element(arena, vector_product, &[row]), 0.0);
        for column in 0..65 {
            assert_eq!(element(arena, matrix_product, &[row, column]), 0.0);
        }
    }
}

/// A binary32 product accumulates in binary64 and rounds once: the one survives
/// where a binary32 accumulator would have lost it.
#[test]
fn tensor_matmul_f32_accumulates_in_f64_and_rounds_once() {
    let arena = arena();
    let left = float_tensor(arena, 0, &[1.0e8, 1.0, -1.0e8], &[1, 3]);
    let right = float_tensor(arena, 0, &[1.0, 1.0, 1.0], &[3, 1]);
    // SAFETY: live arena; both handles name registry tensors.
    let product = unsafe { __faber_clif_v1_tensor_matmul(arena, left, right, 0) };
    assert_eq!(element(arena, product, &[0, 0]), 1.0);
}

/// Vector products also accumulate in f64 rather than rounding each partial.
#[test]
fn tensor_matmul_f32_vector_accumulates_in_f64() {
    let arena = arena();
    let left = float_tensor(arena, 0, &[1.0e8, 1.0, -1.0e8, 1.0e8, 2.0, -1.0e8], &[2, 3]);
    let right = float_tensor(arena, 0, &[1.0, 1.0, 1.0], &[3]);
    // SAFETY: the arena and both tensor handles are live.
    let product = unsafe { __faber_clif_v1_tensor_matmul(arena, left, right, 0) };
    assert_eq!(element(arena, product, &[0]), 1.0);
    assert_eq!(element(arena, product, &[1]), 2.0);
}

/// An exact integer product checks every partial and stores each finished cell.
#[test]
fn tensor_matmul_multiplies_exact_integers() {
    let arena = arena();
    let left = int_tensor(arena, 3, &[2, 3, 4, 5], &[2, 2]);
    let right = int_tensor(arena, 3, &[1, 2, 3, 4], &[2, 2]);
    // SAFETY: live arena; both handles name registry tensors.
    let product = unsafe { __faber_clif_v1_tensor_matmul(arena, left, right, 3) };
    assert_eq!(int_element(arena, product, 0), 11);
    assert_eq!(int_element(arena, product, 1), 16);
    assert_eq!(int_element(arena, product, 2), 19);
    assert_eq!(int_element(arena, product, 3), 28);
}

/// A product whose extents cross both tile widths keeps every cell.
#[test]
fn tensor_matmul_tiles_rows_and_columns() {
    let arena = arena();
    let (rows, columns) = (70_i64, 65_i64);
    let left = float_tensor(arena, 1, &vec![2.0; 140], &[rows, 2]);
    let right = float_tensor(arena, 1, &vec![3.0; 130], &[2, columns]);
    // SAFETY: live arena; both handles name registry tensors.
    let product = unsafe { __faber_clif_v1_tensor_matmul(arena, left, right, 1) };
    for row in 0..rows {
        for column in 0..columns {
            assert_eq!(element(arena, product, &[row, column]), 12.0);
        }
    }
}

/// The matrix-vector and matrix-matrix kernels agree on the same product.
#[test]
fn tensor_matmul_vector_and_matrix_kernels_agree() {
    let arena = arena();
    let left = float_tensor(arena, 1, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let vector = float_tensor(arena, 1, &[1.0, 2.0, 3.0], &[3]);
    let column = float_tensor(arena, 1, &[1.0, 2.0, 3.0], &[3, 1]);
    // SAFETY: live arena; the handles name registry tensors.
    let by_vector = unsafe { __faber_clif_v1_tensor_matmul(arena, left, vector, 1) };
    // SAFETY: live arena; the handles name registry tensors.
    let by_matrix = unsafe { __faber_clif_v1_tensor_matmul(arena, left, column, 1) };
    for row in 0..2 {
        let expected = 14.0 + 18.0 * row as f64;
        assert_eq!(element(arena, by_vector, &[row]), expected);
        assert_eq!(element(arena, by_matrix, &[row, 0]), expected);
    }
}

/// A batched product agrees with the same matrix product computed one batch at
/// a time.
#[test]
fn tensor_matmul_batched_and_single_batches_agree() {
    let arena = arena();
    let flat = [1.0, 1.0, 1.0, 1.0, 2.0, 1.0];
    let batched = float_tensor(arena, 1, &flat, &[2, 1, 3]);
    let single = float_tensor(arena, 1, &flat[..3], &[1, 3]);
    let right = float_tensor(arena, 1, &[1.0, 1.0, 1.0], &[3, 1]);
    // SAFETY: live arena; the handles name registry tensors.
    let product = unsafe { __faber_clif_v1_tensor_matmul(arena, batched, right, 1) };
    // SAFETY: live arena; the handles name registry tensors.
    let one = unsafe { __faber_clif_v1_tensor_matmul(arena, single, right, 1) };
    assert_eq!(element(arena, product, &[0, 0, 0]), 3.0);
    assert_eq!(element(arena, product, &[1, 0, 0]), 4.0);
    assert_eq!(
        element(arena, product, &[0, 0, 0]),
        element(arena, one, &[0, 0])
    );
}

/// A rank-two left matrix serves every batch of a rank-three right: the
/// product carries the right's batch axis, one matrix per right batch.
#[test]
fn tensor_matmul_rank_two_left_broadcasts_over_the_right_batch() {
    let arena = arena();
    let left = float_tensor(arena, 1, &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
    let right = float_tensor(
        arena,
        1,
        &[1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        &[4, 3, 1],
    );
    // SAFETY: live arena; the handles name registry tensors.
    let product = unsafe { __faber_clif_v1_tensor_matmul(arena, left, right, 1) };
    // SAFETY: live arena; the handle names a registry tensor.
    let shape_cells = unsafe { crate::list_ref(__faber_clif_v1_tensor_shape(arena, product)) };
    assert_eq!(
        shape_cells.items.as_slice(),
        &[(TAG_INT, 4), (TAG_INT, 2), (TAG_INT, 1)]
    );
    let expected = [[6.0, 15.0], [12.0, 30.0], [1.0, 4.0], [3.0, 6.0]];
    for (batch, rows) in expected.iter().enumerate() {
        let batch = i64::try_from(batch).expect("batch index fits i64");
        for (row, value) in rows.iter().enumerate() {
            let row = i64::try_from(row).expect("row index fits i64");
            assert_eq!(element(arena, product, &[batch, row, 0]), *value);
        }
    }
}

/// The float sum is the exact dyadic sum rounded once, not the naive left fold:
/// these terms lose the ones to cancellation in a naive sum.
#[test]
fn tensor_sum_is_exact_dyadic() {
    let arena = arena();
    let tensor = f64_tensor(arena, 0.0, &[4]);
    let terms = [1.0e100_f64, 1.0, -1.0e100, 1.0];
    for (index, term) in terms.iter().enumerate() {
        let cells: Vec<(i32, i64)> = vec![(TAG_INT, index as i64)];
        let index = list_new_from(arena, &cells);
        // SAFETY: live arena and handles; the store is a float cell.
        unsafe {
            __faber_clif_v1_tensor_set(arena, tensor, index, TAG_FLOAT, term.to_bits() as i64);
        }
    }
    // SAFETY: live arena; the handle names a registry tensor.
    let bits = unsafe { __faber_clif_v1_tensor_sum(arena, tensor, 1) };
    assert_eq!(
        f64::from_bits(bits as u64),
        2.0,
        "exact dyadic sum keeps the lost ones"
    );
}

#[test]
fn tensor_mean_matches_binary64_float_and_integer_folds_and_empty_nan() {
    let arena = arena();
    let floats = f64_tensor(arena, 0.0, &[3]);
    let integers =
        unsafe { __faber_clif_v1_tensor_create(arena, TAG_INT, 0, shape_list(arena, &[3]), 2) };
    for (index, value) in [1.0_f64, 2.0, 5.0].into_iter().enumerate() {
        let index_list = shape_list(arena, &[index as i64]);
        // SAFETY: both handles are live and the float value is representable.
        unsafe {
            __faber_clif_v1_tensor_set(
                arena,
                floats,
                index_list,
                TAG_FLOAT,
                value.to_bits() as i64,
            );
            __faber_clif_v1_tensor_set(arena, integers, index_list, TAG_INT, [-1, 2, 5][index]);
        }
    }
    // SAFETY: the handles name live tensors in this test's arena.
    assert_eq!(
        unsafe { __faber_clif_v1_tensor_mean(arena, floats) },
        8.0 / 3.0
    );
    assert_eq!(unsafe { __faber_clif_v1_tensor_mean(arena, integers) }, 2.0);

    let empty_f64 = f64_tensor(arena, 7.0, &[0]);
    assert!(unsafe { __faber_clif_v1_tensor_mean(arena, empty_f64) }.is_nan());

    let empty_bool = unsafe {
        __faber_clif_v1_tensor_create(arena, super::TAG_BOOL, 0, shape_list(arena, &[0]), 7)
    };
    assert!(unsafe { __faber_clif_v1_tensor_mean(arena, empty_bool) }.is_nan());

    const CHILD: &str = "FABER_TEST_BOOL_MEAN";
    if std::env::var(CHILD).is_ok() {
        let nonempty = unsafe {
            __faber_clif_v1_tensor_create(arena, super::TAG_BOOL, 1, shape_list(arena, &[1]), 7)
        };
        unsafe { __faber_clif_v1_tensor_mean(arena, nonempty) };
        panic!("nonempty Bool mean returned");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "tensor::tests::tensor_mean_matches_binary64_float_and_integer_folds_and_empty_nan",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
}

#[test]
fn tensor_copy_fill_populates_all_cells() {
    let arena = arena();
    let source = f64_tensor(arena, 1.5, &[3]);
    let copy = unsafe {
        __faber_clif_v1_tensor_fill(arena, source, TAG_FLOAT, 4.25_f64.to_bits() as i64, 1)
    };

    assert_eq!(unsafe { __faber_clif_v1_tensor_length(arena, copy) }, 3);
    for index in 0..3 {
        assert_eq!(element(arena, copy, &[index]), 4.25);
    }
    assert_eq!(element(arena, source, &[0]), 1.5);
}

#[test]
fn typed_cells_decode_independent_bytes_in_both_orders_and_keep_cross_kind_bits() {
    let arena = arena();
    let cases: &[(i64, &[u8], &[u8], u64)] = &[
        (
            0,
            &[0x3f, 0xc0, 0, 0],
            &[0, 0, 0xc0, 0x3f],
            1.5_f32.to_bits() as u64,
        ),
        (
            1,
            &[0xc0, 0x04, 0, 0, 0, 0, 0, 0],
            &[0, 0, 0, 0, 0, 0, 0x04, 0xc0],
            (-2.5_f64).to_bits(),
        ),
        (
            2,
            &[0xff, 0xff, 0xff, 0xfe],
            &[0xfe, 0xff, 0xff, 0xff],
            (-2_i32) as u32 as u64,
        ),
        (
            3,
            &[0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xfe],
            &[0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
            (-2_i64) as u64,
        ),
        (4, &[0xab], &[0xab], 0xab),
        (
            5,
            &[0x89, 0xab, 0xcd, 0xef],
            &[0xef, 0xcd, 0xab, 0x89],
            0x89ab_cdef,
        ),
        (
            6,
            &[0x80, 0, 0, 0, 0, 0, 0, 1],
            &[1, 0, 0, 0, 0, 0, 0, 0x80],
            0x8000_0000_0000_0001,
        ),
        (7, &[1], &[1], 1),
    ];
    for &(kind, big, little, expected) in cases {
        for (bytes, flag) in [(big, 1), (little, 0)] {
            let image: Vec<_> = bytes.iter().map(|&b| (TAG_INT, i64::from(b))).collect();
            let tensor = unsafe {
                __faber_clif_v1_tensor_from_bytes(
                    arena,
                    cell_list(arena, &image),
                    shape_list(arena, &[1]),
                    kind,
                    flag,
                )
            };
            assert_ne!(tensor, 0, "kind {kind}, endian {flag}");
            assert_eq!(
                unsafe { host(arena) }.get(tensor).cells.borrow().raw(0),
                expected,
                "kind {kind}, endian {flag}"
            );
            let carrier_tag = match kind {
                0 | 1 => TAG_FLOAT,
                6 => super::TAG_U64,
                7 => super::TAG_BOOL,
                _ => TAG_INT,
            };
            let initial_bits = if carrier_tag == TAG_FLOAT {
                0.0_f64.to_bits() as i64
            } else {
                0
            };
            let created = unsafe {
                __faber_clif_v1_tensor_create(
                    arena,
                    carrier_tag,
                    initial_bits,
                    shape_list(arena, &[1]),
                    kind,
                )
            };
            let source_value = unsafe { host(arena) }.get(tensor).load_cell(0);
            unsafe {
                __faber_clif_v1_tensor_set(
                    arena,
                    created,
                    shape_list(arena, &[0]),
                    carrier_tag,
                    source_value,
                )
            };
            assert_eq!(
                unsafe { __faber_clif_v1_tensor_get(arena, created, shape_list(arena, &[0])) },
                source_value,
                "create/set/get kind {kind}"
            );
            let flat =
                unsafe { super::__faber_clif_v1_tensor_flatten(arena, created, carrier_tag) };
            let encode_flags = flag | if kind == 0 { 4 } else { 0 };
            let encoded = unsafe {
                crate::__faber_clif_v1_list_encode_bytes(
                    arena,
                    flat,
                    bytes.len() as i32,
                    encode_flags,
                )
            };
            let expected_bytes = bytes
                .iter()
                .map(|&b| (crate::TAG_BITS, i64::from(b)))
                .collect::<Vec<_>>();
            assert_eq!(
                cells_of(encoded),
                expected_bytes,
                "production encoding kind {kind}, endian {flag}"
            );
        }
    }
    let wide = unsafe {
        __faber_clif_v1_tensor_create(arena, super::TAG_U64, -1, shape_list(arena, &[1]), 6)
    };
    let narrow =
        unsafe { __faber_clif_v1_tensor_create(arena, TAG_INT, 0, shape_list(arena, &[1]), 4) };
    unsafe { __faber_clif_v1_tensor_copy_into(arena, narrow, wide) };
    assert_eq!(
        unsafe { host(arena) }.get(narrow).cells.borrow().raw(0),
        u64::MAX
    );
    assert_eq!(unsafe { __faber_clif_v1_tensor_sum(arena, narrow, 6) }, -1);
    let restored = unsafe {
        __faber_clif_v1_tensor_create(arena, super::TAG_U64, 0, shape_list(arena, &[1]), 6)
    };
    unsafe { __faber_clif_v1_tensor_copy_into(arena, restored, narrow) };
    assert_eq!(
        unsafe { host(arena) }.get(restored).cells.borrow().raw(0),
        u64::MAX
    );

    let duplicate = unsafe { __faber_clif_v1_tensor_duplicate(arena, narrow) };
    assert_eq!(
        unsafe { host(arena) }.get(duplicate).cells.borrow().raw(0),
        u64::MAX
    );
    unsafe { __faber_clif_v1_tensor_fill(arena, narrow, TAG_INT, 9, 0) };
    assert_eq!(unsafe { host(arena) }.get(narrow).cells.borrow().raw(0), 9);
    assert_eq!(
        unsafe { host(arena) }.get(duplicate).cells.borrow().raw(0),
        u64::MAX
    );
    unsafe { __faber_clif_v1_tensor_copy_into(arena, restored, narrow) };
    assert_eq!(
        unsafe { host(arena) }.get(restored).cells.borrow().raw(0),
        9
    );
}

#[test]
fn cross_entropy_log_softmax_extreme_and_batch() {
    let arena = arena();
    let logits = f64_tensor(arena, 0.0, &[2, 2]);
    let targets = f64_tensor(arena, 0.0, &[2, 2]);
    for (handle, values) in [
        (logits, [1000.0_f64, -1000.0, 0.0, 0.0]),
        (targets, [0.0, 1.0, 1.0, 0.0]),
    ] {
        for (index, value) in values.into_iter().enumerate() {
            unsafe {
                __faber_clif_v1_tensor_set(
                    arena,
                    handle,
                    shape_list(arena, &[(index / 2) as i64, (index % 2) as i64]),
                    TAG_FLOAT,
                    value.to_bits() as i64,
                )
            };
        }
    }
    let bits = unsafe { __faber_clif_v1_tensor_rows(arena, logits, 4, 0, 0.0, targets, 0) };
    let loss = f64::from_bits(bits as u64);
    let expected = (2000.0 + 2.0_f64.ln()) / 2.0;
    assert!((loss - expected).abs() < 1e-12, "{loss} != {expected}");
}

#[test]
fn cross_entropy_f64_limit_weight_and_batch() {
    let arena = arena();
    for (shape, logits_values, target_values, expected) in [
        (vec![2], vec![f64::MAX, -f64::MAX], vec![0.0, 0.5], f64::MAX),
        (
            vec![2, 2],
            vec![f64::MAX, 0.0, f64::MAX, 0.0],
            vec![0.0, 1.0, 0.0, 1.0],
            f64::MAX,
        ),
        (vec![2], vec![f64::MAX, -f64::MAX], vec![1.0, 0.0], 0.0),
        (
            vec![2],
            vec![0.0, -40.0],
            vec![1.0, 0.0],
            (-40.0_f64).exp().ln_1p(),
        ),
        (
            vec![2, 2],
            vec![0.0, -745.0, 0.0, -745.0],
            vec![1.0, 0.0, 1.0, 0.0],
            f64::from_bits(1),
        ),
        (vec![2], vec![0.0, 0.0], vec![1.0, 0.0], 2.0_f64.ln()),
    ] {
        let logits = f64_tensor(arena, 0.0, &shape);
        let targets = f64_tensor(arena, 0.0, &shape);
        for (handle, values) in [(logits, logits_values), (targets, target_values)] {
            for (index, value) in values.into_iter().enumerate() {
                let indices = if shape.len() == 1 {
                    vec![index as i64]
                } else {
                    vec![(index / 2) as i64, (index % 2) as i64]
                };
                unsafe {
                    __faber_clif_v1_tensor_set(
                        arena,
                        handle,
                        shape_list(arena, &indices),
                        TAG_FLOAT,
                        value.to_bits() as i64,
                    )
                };
            }
        }
        let bits = unsafe { __faber_clif_v1_tensor_rows(arena, logits, 4, 0, 0.0, targets, 0) };
        assert_eq!(f64::from_bits(bits as u64), expected);
    }
}

#[test]
fn tensor_empty_bool_row_norm_remains_zero() {
    let arena = arena();
    let empty = unsafe {
        super::__faber_clif_v1_tensor_create(arena, super::TAG_BOOL, 0, shape_list(arena, &[0]), 7)
    };
    assert_eq!(
        unsafe { __faber_clif_v1_tensor_rows(arena, empty, 5, 0, 0.0, 0, 0) },
        0.0_f64.to_bits() as i64
    );
}

/// An empty sum_axis reads no element, so it keeps the reductions' vacuous
/// result in both result kinds: the [0, n] axis-0 sums and the [n, 0] axis-1
/// sums stay positive zero under the result shape, never trapping on Bool.
#[test]
fn tensor_empty_bool_sum_axis_keeps_zero_rows() {
    let arena = arena();
    for (shape, axis, result_len) in [(&[0_i64, 3][..], 0, 3_usize), (&[2, 0][..], 1, 2)] {
        let empty = unsafe {
            __faber_clif_v1_tensor_create(arena, super::TAG_BOOL, 0, shape_list(arena, shape), 7)
        };
        for beta in [0, 1] {
            let summed =
                unsafe { __faber_clif_v1_tensor_rows(arena, empty, 9, axis, 0.0, 0, beta) };
            let result = unsafe { host(arena) }.get(summed);
            let result_shape: Vec<i64> = result.shape.iter().copied().collect();
            assert_eq!(
                result_shape,
                [i64::try_from(result_len).unwrap()],
                "axis {axis} result kind {beta}"
            );
            let cells = result.cells.borrow();
            assert_eq!(
                cells.kind(),
                if beta == 0 {
                    DenseKind::F32
                } else {
                    DenseKind::F64
                },
                "axis {axis} result kind {beta}"
            );
            assert_eq!(cells.len(), result_len, "axis {axis} result kind {beta}");
            assert!(
                (0..result_len).all(|index| cells.raw(index) == 0),
                "axis {axis} result kind {beta} sums at positive zero"
            );
        }
    }
}

/// The neighbouring case: a nonempty Bool tensor still ends the run with the
/// element rejection (the traps exit).
#[test]
fn tensor_nonempty_bool_sum_axis_still_rejects_elements() {
    const CHILD: &str = "FABER_TEST_BOOL_SUM_AXIS";
    if std::env::var(CHILD).is_ok() {
        let arena = arena();
        let filled = unsafe {
            __faber_clif_v1_tensor_create(arena, super::TAG_BOOL, 1, shape_list(arena, &[2, 3]), 7)
        };
        unsafe { __faber_clif_v1_tensor_rows(arena, filled, 9, 0, 0.0, 0, 0) };
        panic!("nonempty Bool sum_axis returned");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "tensor::tests::tensor_nonempty_bool_sum_axis_still_rejects_elements",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70), "nonempty Bool sum_axis");
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "error: tensor sum_axis requires f32 or f64 elements\n",
        "nonempty Bool sum_axis"
    );
}

#[test]
fn tensor_row_fill_preserves_cross_kind_cells_in_typed_storage() {
    let arena = arena();
    let wide = unsafe {
        __faber_clif_v1_tensor_create(arena, super::TAG_U64, 0, shape_list(arena, &[2]), 6)
    };
    let raw = [0x8000_0000_0000_0001_u64, u64::MAX];
    for (index, bits) in raw.into_iter().enumerate() {
        unsafe {
            __faber_clif_v1_tensor_set(
                arena,
                wide,
                shape_list(arena, &[index as i64]),
                super::TAG_U64,
                bits as i64,
            );
        }
    }
    let fill =
        unsafe { __faber_clif_v1_tensor_create(arena, TAG_INT, 0, shape_list(arena, &[2]), 4) };
    unsafe { __faber_clif_v1_tensor_copy_into(arena, fill, wide) };
    let receiver =
        unsafe { __faber_clif_v1_tensor_create(arena, TAG_INT, 0, shape_list(arena, &[2, 3]), 4) };
    let filled = unsafe { __faber_clif_v1_tensor_fill_row(arena, receiver, fill, 1) };
    let cells = unsafe { host(arena) }.get(filled).cells.borrow();
    assert_eq!(
        (0..6).map(|index| cells.raw(index)).collect::<Vec<_>>(),
        [raw[0], raw[0], raw[0], raw[1], raw[1], raw[1]]
    );
}

#[test]
fn tensor_f32_stores_round_once_and_u64_preserves_top_bit() {
    let arena = arena();
    let halfway = 1.0_f64 + 2.0_f64.powi(-24);
    let f32_tensor = unsafe {
        __faber_clif_v1_tensor_create(
            arena,
            TAG_FLOAT,
            halfway.to_bits() as i64,
            shape_list(arena, &[1]),
            0,
        )
    };
    assert_eq!(element(arena, f32_tensor, &[0]), 1.0);
    let u64_tensor = unsafe {
        __faber_clif_v1_tensor_create(
            arena,
            super::TAG_U64,
            i64::MIN + 1,
            shape_list(arena, &[1]),
            6,
        )
    };
    assert_eq!(
        unsafe { host(arena) }.get(u64_tensor).cells.borrow().raw(0),
        0x8000_0000_0000_0001
    );
}

#[test]
fn dense_bytes_short_input_precedes_bool_validation() {
    let arena = arena();
    for flag in [0, 1] {
        let invalid = cell_list(arena, &[(TAG_INT, 2)]);
        assert_eq!(
            unsafe {
                __faber_clif_v1_tensor_from_bytes(arena, invalid, shape_list(arena, &[2]), 7, flag)
            },
            0
        );
        let short_word = cell_list(arena, &[(TAG_INT, 1), (TAG_INT, 2), (TAG_INT, 3)]);
        assert_eq!(
            unsafe {
                __faber_clif_v1_tensor_from_bytes(
                    arena,
                    short_word,
                    shape_list(arena, &[1]),
                    5,
                    flag,
                )
            },
            0
        );
    }
}

#[test]
fn dense_bool_bytes_reject_values_other_than_zero_and_one() {
    const CHILD: &str = "FABER_TEST_DENSE_BOOL_BYTES";
    if std::env::var(CHILD).is_ok() {
        let arena = arena();
        let bytes = cell_list(arena, &[(TAG_INT, 2)]);
        unsafe { __faber_clif_v1_tensor_from_bytes(arena, bytes, shape_list(arena, &[1]), 7, 0) };
        panic!("invalid Bool bytes decoded");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "tensor::tests::dense_bool_bytes_reject_values_other_than_zero_and_one",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
}

#[test]
fn dense_narrow_store_traps_on_out_of_range_values() {
    const CHILD: &str = "FABER_TEST_DENSE_NARROW_STORE";
    if std::env::var(CHILD).is_ok() {
        let arena = arena();
        unsafe { __faber_clif_v1_tensor_create(arena, TAG_INT, 256, shape_list(arena, &[1]), 4) };
        panic!("out-of-range narrow store returned");
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "tensor::tests::dense_narrow_store_traps_on_out_of_range_values",
        ])
        .env(CHILD, "1")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(70));
}

/// A copy binding is independent storage: writes through one name never cross.
#[test]
fn tensor_duplicate_keeps_stores_independent() {
    let arena = arena();
    let source = f64_tensor(arena, 1.5, &[4]);
    // SAFETY: live arena; the handle names a registry tensor.
    let copy = unsafe { __faber_clif_v1_tensor_duplicate(arena, source) };
    let cells: Vec<(i32, i64)> = vec![(TAG_INT, 0)];
    let index = list_new_from(arena, &cells);
    // SAFETY: live arena and handles; the store is a float cell.
    unsafe { __faber_clif_v1_tensor_set(arena, copy, index, TAG_FLOAT, f64::to_bits(9.0) as i64) };
    assert_eq!(element(arena, source, &[0]), 1.5, "source keeps its value");
    assert_eq!(element(arena, copy, &[0]), 9.0, "copy takes the store");
}

/// Batched matmul with a prefix right operand broadcasts the right's matrices
/// across the left's trailing batch axis, and each batch's values stay
/// independent. Two batches, distinct rights, distinct expected dots.
#[test]
fn batched_matmul_broadcasts_the_prefix_right() {
    let arena = arena();
    // left: two batches of [[1, 2]] (shape [2, 1, 2]); right: one rank-two
    // matrix [[3], [5]] (shape [2, 1], no batch axes) broadcast to both batches.
    let left = f64_tensor(arena, 0.0, &[2, 1, 2]);
    let right = f64_tensor(arena, 0.0, &[2, 1]);
    let set = |handle: i64, index: &[i64], value: f64| {
        let cells: Vec<(i32, i64)> = index.iter().map(|&i| (TAG_INT, i)).collect();
        let index = list_new_from(arena, &cells);
        // SAFETY: live arena and handles; the store is a float cell.
        unsafe {
            __faber_clif_v1_tensor_set(arena, handle, index, TAG_FLOAT, f64::to_bits(value) as i64);
        }
    };
    // Batch zero: [[1, 2]]; batch one: [[10, 20]].
    set(left, &[0, 0, 0], 1.0);
    set(left, &[0, 0, 1], 2.0);
    set(left, &[1, 0, 0], 10.0);
    set(left, &[1, 0, 1], 20.0);
    set(right, &[0, 0], 3.0);
    set(right, &[1, 0], 5.0);
    // SAFETY: live arena; both handles name registry tensors.
    let product = unsafe { __faber_clif_v1_tensor_matmul(arena, left, right, 1) };
    // Batch zero: 1*3 + 2*5 = 13; batch one: 10*3 + 20*5 = 130.
    assert_eq!(element(arena, product, &[0, 0, 0]), 13.0);
    assert_eq!(element(arena, product, &[1, 0, 0]), 130.0);
}

/// Collection must recycle payloads, not merely invalidate handles while
/// retaining every allocation until the program exits.
#[test]
fn collectible_tensor_storage_plateaus_and_live_payloads_stay_independent() {
    let arena = Arena::new();
    // SAFETY: this local arena stays stationary until the host and all its
    // region-backed objects are dropped by arena teardown.
    let alloc = unsafe { RegionAllocator::new(&raw const arena) };
    let host = unsafe { host(&raw const arena) };
    let make =
        || Tensor::filled(alloc, DenseKind::I64, (TAG_INT, 7), collect(alloc, [256])).unwrap();
    let pinned = host.register(TensorSlot::Dense(make()));
    assert!(host.pin(pinned));
    let mut plateau = 0;
    for round in 0..100 {
        let mut last = 0;
        for _ in 0..64 {
            last = host.register(TensorSlot::Dense(make()));
        }
        force_collection(host);
        host.collect_if_due(&[]);
        assert!(host.live(last).is_none());
        assert!(
            (0..host.get(pinned).cells.borrow().len()).all(|i| host
                .get(pinned)
                .cells
                .borrow()
                .raw(i)
                == 7)
        );
        if round == 2 {
            plateau = arena.allocations();
        } else if round > 2 {
            assert_eq!(arena.allocations(), plateau);
        }
    }
}

#[test]
fn nested_lane_copies_keep_independent_collectible_buffers() {
    let arena = Arena::new();
    // SAFETY: the stationary arena outlives both handles and owns their host.
    let alloc = unsafe { RegionAllocator::new(&raw const arena) };
    let lanes = crate::arena_region::repeated(alloc, collect(alloc, [(TAG_INT, 7)]), 2);
    let tensor = Tensor::contiguous(
        alloc,
        collect(alloc, [2]),
        super::Cells::new(DenseKind::F64, alloc, 0),
        Some(lanes),
    );
    let source = unsafe { host(&raw const arena) }.register(TensorSlot::Dense(tensor));
    let copy = unsafe { __faber_clif_v1_tensor_duplicate(&raw const arena, source) };
    let host = unsafe { host(&raw const arena) };
    host.get(copy).lanes.as_ref().unwrap().borrow_mut()[0][0].1 = 99;
    assert_eq!(host.get(source).lanes.as_ref().unwrap().borrow()[0][0].1, 7);
    assert_eq!(host.get(copy).lanes.as_ref().unwrap().borrow()[0][0].1, 99);
    assert_eq!(host.get(copy).lanes.as_ref().unwrap().borrow()[1][0].1, 7);
}

/// A checked scalar projection must not read backing storage for negative or past-end indexes.
#[test]
fn tensor_linear_index_rejects_out_of_bounds() {
    const CHILD_INDEX: &str = "FABER_TEST_TENSOR_LINEAR_INDEX";
    if let Ok(index) = std::env::var(CHILD_INDEX) {
        let arena = arena();
        let shape: &[i64] = if index == "0" { &[0] } else { &[2, 3] };
        let handle = f64_tensor(arena, 1.0, shape);
        // SAFETY: the arena and tensor are live; the checked ABI rejects this invalid index.
        unsafe { super::__faber_clif_v1_tensor_index(arena, handle, index.parse().unwrap()) };
        panic!("out-of-range tensor index returned");
    }
    for index in [-1, 0, 6, i64::MAX] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "tensor::tests::tensor_linear_index_rejects_out_of_bounds",
            ])
            .env(CHILD_INDEX, index.to_string())
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(70),
            "invalid linear index {index}"
        );
    }
}

#[test]
fn tensor_negative_coordinate_keeps_the_operations_trap_text() {
    const CHILD: &str = "FABER_TEST_TENSOR_NEGATIVE_COORDINATE";
    if let Ok(operation) = std::env::var(CHILD) {
        let arena = arena();
        let tensor = f64_tensor(arena, 0.0, &[2, 2]);
        let coordinate = shape_list(arena, &[0, -1]);
        // SAFETY: live arena, tensor and coordinate list; the ABI rejects this coordinate.
        unsafe {
            if operation == "set" {
                __faber_clif_v1_tensor_set(
                    arena,
                    tensor,
                    coordinate,
                    TAG_FLOAT,
                    9.0_f64.to_bits() as i64,
                );
            } else {
                __faber_clif_v1_tensor_get(arena, tensor, coordinate);
            }
        }
        panic!("negative coordinate returned");
    }
    for (operation, expected) in [
        ("get", "error: tensor get invalid index\n"),
        ("set", "error: tensor set invalid index\n"),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "tensor::tests::tensor_negative_coordinate_keeps_the_operations_trap_text",
            ])
            .env(CHILD, operation)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(70),
            "negative coordinate {operation}"
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stderr),
            expected,
            "negative coordinate {operation}"
        );
    }
}

#[test]
fn tensor_extrema_preserve_empty_identities_and_ignore_nan_like_the_runner() {
    let arena = arena();
    let empty = f64_tensor(arena, 0.0, &[0]);
    let identity = crate::__faber_clif_v1_opt_some(arena, TAG_FLOAT, 0.5_f64.to_bits() as i64);
    // SAFETY: live tensor and optional handles in the test arena.
    unsafe {
        assert!(
            super::__faber_clif_v1_tensor_extremum(arena, empty, 1, std::ptr::null()).is_null()
        );
        assert_eq!(
            super::__faber_clif_v1_tensor_extremum(arena, empty, 0, identity),
            identity
        );
        let tensor = f64_tensor(arena, f64::NAN, &[3]);
        __faber_clif_v1_tensor_set(
            arena,
            tensor,
            shape_list(arena, &[1]),
            TAG_FLOAT,
            4.0_f64.to_bits() as i64,
        );
        __faber_clif_v1_tensor_set(
            arena,
            tensor,
            shape_list(arena, &[2]),
            TAG_FLOAT,
            (-2.0_f64).to_bits() as i64,
        );
        for (maximum, expected) in [(1, 4.0_f64), (0, -2.0_f64)] {
            let result = super::__faber_clif_v1_tensor_extremum(arena, tensor, maximum, identity);
            let bits = crate::__faber_clif_v1_opt_bits(arena, result);
            assert_eq!(f64::from_bits(bits as u64).to_bits(), expected.to_bits());
        }
    }
}

#[test]
fn tensor_float_division_broadcasts_and_keeps_ieee_zero_behavior() {
    let arena = arena();
    let tensor = f64_tensor(arena, 6.0, &[2]);
    // SAFETY: live tensor handle; scalar cells carry binary64 bits.
    unsafe {
        let result = __faber_clif_v1_tensor_lift(
            arena,
            3,
            19,
            tensor,
            TAG_FLOAT,
            3.0_f64.to_bits() as i64,
            1,
        );
        assert_eq!(element(arena, result, &[0]).to_bits(), 2.0_f64.to_bits());
        let result = __faber_clif_v1_tensor_lift(arena, 3, 19, tensor, TAG_FLOAT, 0, 1);
        assert_eq!(
            element(arena, result, &[1]).to_bits(),
            f64::INFINITY.to_bits()
        );
    }
}

/// The linked runtime uses the same one-dispatch-per-operation contract as the JIT bridge.
#[test]
#[ignore = "paired linked-runtime tensor throughput probe"]
fn floating_lift_throughput() {
    let arena = arena();
    for (op, expected) in [(0, 9.0_f64), (1, 3.0), (2, 18.0), (3, 2.0)] {
        let input = f64_tensor(arena, 6.0, &[65_536]);
        let mut samples = Vec::new();
        for sample in 0..12 {
            let start = std::time::Instant::now();
            // SAFETY: the test arena, tensor, and broadcast cell remain live.
            let result = unsafe {
                __faber_clif_v1_tensor_lift(
                    arena,
                    op,
                    19,
                    input,
                    TAG_FLOAT,
                    3.0_f64.to_bits() as i64,
                    1,
                )
            };
            let elapsed = start.elapsed().as_nanos();
            assert_eq!(
                element(arena, result, &[65_535]).to_bits(),
                expected.to_bits()
            );
            if sample > 1 {
                samples.push(elapsed);
            }
        }
        samples.sort_unstable();
        eprintln!(
            "LIFT_TIMING op={op} cells=65536 median_ns={}",
            samples[samples.len() / 2]
        );
    }
}

/// A float lane cell as the list carries it.
fn float_cell(value: f64) -> (i32, i64) {
    (TAG_FLOAT, value.to_bits() as i64)
}

/// A lane tensor of `count` copies of one four-lane float vector.
fn lane_tensor(arena: *const Arena, count: i64) -> i64 {
    let fill = list_new_from(arena, &[1.0, 2.0, 3.0, 4.0].map(float_cell));
    // SAFETY: live arena; the fill and shape lists are live handles.
    unsafe {
        super::__faber_clif_v1_tensor_create_lanes(arena, fill, shape_list(arena, &[count]), 1, 4)
    }
}

/// One lane of one lane-tensor element, read back through the linear projection.
fn lane_of(arena: *const Arena, handle: i64, element: i64, lane: usize) -> f64 {
    // SAFETY: live arena and tensor; the projection returns a fresh list handle.
    let list = unsafe { super::__faber_clif_v1_tensor_index(arena, handle, element) } as *mut List;
    // SAFETY: the list was just allocated in the test arena.
    f64::from_bits(unsafe { crate::list_ref(list).items.as_slice() }[lane].1 as u64)
}

/// Storing a vector into a lane tensor element copies it: a later change to the
/// source list reaches neither the tensor nor the sibling element.
#[test]
fn lane_tensor_set_copies_the_stored_vector() {
    let arena = arena();
    let handle = lane_tensor(arena, 2);
    let value = list_new_from(arena, &[5.0, 6.0, 7.0, 8.0].map(float_cell));
    // SAFETY: live arena, tensor and lists.
    unsafe {
        __faber_clif_v1_tensor_set(
            arena,
            handle,
            shape_list(arena, &[0]),
            TAG_LIST,
            value as i64,
        );
        crate::list_mut(value).items.as_mut_slice()[3] = float_cell(-1.0);
    }
    assert_eq!(lane_of(arena, handle, 0, 3), 8.0, "the store is a copy");
    assert_eq!(lane_of(arena, handle, 0, 0), 5.0);
    assert_eq!(
        lane_of(arena, handle, 1, 0),
        1.0,
        "the sibling is untouched"
    );
}

/// The write-back of a component store: read a row, change one lane, store the
/// row back. The row read is a copy until stored.
#[test]
fn lane_tensor_component_store_writes_back_one_row() {
    let arena = arena();
    let handle = lane_tensor(arena, 2);
    // SAFETY: live arena, tensor and lists.
    unsafe {
        let row = super::__faber_clif_v1_tensor_index(arena, handle, 0) as *mut List;
        crate::list_mut(row).items.as_mut_slice()[3] = float_cell(9.0);
        assert_eq!(lane_of(arena, handle, 0, 3), 4.0, "the read row is a copy");
        __faber_clif_v1_tensor_set(arena, handle, shape_list(arena, &[0]), TAG_LIST, row as i64);
    }
    assert_eq!(lane_of(arena, handle, 0, 3), 9.0);
    assert_eq!(lane_of(arena, handle, 1, 3), 4.0);
}

/// A lane tensor copied into another keeps its own storage.
#[test]
fn lane_tensor_copy_into_copies_every_row() {
    let arena = arena();
    let source = lane_tensor(arena, 2);
    let destination = lane_tensor(arena, 2);
    let value = list_new_from(arena, &[5.0, 6.0, 7.0, 8.0].map(float_cell));
    // SAFETY: live arena, tensors and lists.
    unsafe {
        __faber_clif_v1_tensor_set(
            arena,
            source,
            shape_list(arena, &[1]),
            TAG_LIST,
            value as i64,
        );
        super::__faber_clif_v1_tensor_copy_into(arena, destination, source);
        __faber_clif_v1_tensor_set(
            arena,
            source,
            shape_list(arena, &[1]),
            TAG_LIST,
            list_new_from(arena, &[0.0; 4].map(float_cell)) as i64,
        );
    }
    assert_eq!(lane_of(arena, destination, 1, 2), 7.0);
    assert_eq!(lane_of(arena, destination, 0, 2), 3.0);
}

/// Flattening a lane tensor yields one list cell per element.
#[test]
fn lane_tensor_flatten_yields_one_list_per_element() {
    let arena = arena();
    let handle = lane_tensor(arena, 3);
    // SAFETY: live arena and tensor.
    let flat = unsafe { super::__faber_clif_v1_tensor_flatten(arena, handle, TAG_LIST) };
    // SAFETY: the list was just allocated in the test arena.
    let cells = unsafe { crate::list_ref(flat).items.as_slice() }.to_vec();
    assert_eq!(cells.len(), 3);
    for (tag, bits) in cells {
        assert_eq!(tag, TAG_LIST);
        // SAFETY: each cell is a fresh list handle.
        let lanes = unsafe { crate::list_ref(bits as *mut List).items.as_slice() }.to_vec();
        assert_eq!(lanes.len(), 4);
        assert_eq!(f64::from_bits(lanes[3].1 as u64), 4.0);
    }
}

/// A scalar, a list of the wrong width, or an out-of-range index stored into a
/// lane tensor ends the run by name instead of writing.
#[test]
fn lane_tensor_set_rejects_mismatched_stores() {
    const CHILD: &str = "FABER_TEST_LANE_TENSOR_SET";
    if let Ok(case) = std::env::var(CHILD) {
        let arena = arena();
        let handle = lane_tensor(arena, 2);
        let short = list_new_from(arena, &[1.0, 2.0].map(float_cell));
        let (index, tag, bits) = match case.as_str() {
            "scalar" => (0, TAG_FLOAT, 9.0_f64.to_bits() as i64),
            "width" => (0, TAG_LIST, short as i64),
            _ => (2, TAG_LIST, short as i64),
        };
        // SAFETY: live arena, tensor and lists; the checked ABI rejects the store.
        unsafe {
            __faber_clif_v1_tensor_set(arena, handle, shape_list(arena, &[index]), tag, bits);
        }
        panic!("mismatched lane store returned");
    }
    for case in ["scalar", "width", "index"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "tensor::tests::lane_tensor_set_rejects_mismatched_stores",
            ])
            .env(CHILD, case)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(70), "mismatched store {case}");
    }
}

#[test]
fn packed_layout_checks_row_padding_and_allocation_limits() {
    use super::PackedLayout;
    let layout = PackedLayout::new(&[2, 11], 3, false).unwrap();
    assert_eq!(
        (layout.len, layout.inner, layout.row_words, layout.words),
        (22, 11, 2, 4)
    );
    let empty = PackedLayout::new(&[3, 0], 64, true).unwrap();
    assert_eq!((empty.len, empty.words), (0, 0));
    assert!(PackedLayout::new(&[], 1, false).is_none());
    assert!(PackedLayout::new(&[1], 1, true).is_none());
    assert!(PackedLayout::new(&[-1], 1, false).is_none());
    assert!(PackedLayout::new(&[i64::MAX, 1], 1, false).is_none());
    assert!(PackedLayout::new(&[2, i64::MAX], 1, false).is_none());
    assert!(PackedLayout::new(&[i64::MAX, 3], 64, false).is_none());
}

#[test]
fn packed_storage_crosses_words_and_preserves_row_padding() {
    let mut cells = super::PackedStorage::new(allocator(), &[2, 11], 3, true).unwrap();
    for i in 0..22 {
        cells.set(i, TAG_INT, (i % 8) as i64 - 4).unwrap();
    }
    for i in 0..22 {
        assert_eq!(cells.get(i), Some((i % 8) as i64 - 4));
    }
    assert_eq!(cells.words.borrow()[1] & !1, 0);
    assert_eq!(cells.words.borrow()[3] & !1, 0);
    assert_eq!(cells.words.borrow()[0] & 0x3f, 0b101_100);
    assert_eq!(cells.set(10, TAG_INT, 4), Err(super::NUMERUS_OVERFLOW));
    assert_eq!(
        cells.set(10, super::TAG_U64, 1),
        Err(super::trap_text::TENSOR_STORE_ELEMENT_KIND)
    );
    assert_eq!(cells.get(10), Some(-2));
    assert_eq!(cells.get(22), None);
    assert!(cells.set(22, TAG_INT, 0).is_err());

    let mut wide = super::PackedStorage::new(allocator(), &[3], 63, false).unwrap();
    wide.set(1, super::TAG_U64, i64::MAX).unwrap();
    assert_eq!(wide.get(0), Some(0));
    assert_eq!(wide.get(1), Some(i64::MAX));
    assert_eq!(wide.get(2), Some(0));
    assert!(wide.set(1, TAG_INT, -1).is_err());
    assert!(wide.set(1, super::TAG_U64, i64::MIN).is_err());
    let mut full = super::PackedStorage::new(allocator(), &[1], 64, false).unwrap();
    full.set(0, super::TAG_U64, -1).unwrap();
    assert_eq!(full.get(0), Some(-1));
    let empty = super::PackedStorage::new(allocator(), &[3, 0], 1, false).unwrap();
    assert_eq!(empty.get(0), None);
}

#[test]
fn packed_storage_all_widths_round_trip_and_isolate_neighbors() {
    for width in 1..=64 {
        for signed in [false, true] {
            if signed && width == 1 {
                continue;
            }
            let mut cells =
                super::PackedStorage::new(allocator(), &[2, 37], width, signed).unwrap();
            let (tag, low, high) = if signed {
                let low = if width == 64 {
                    i64::MIN
                } else {
                    -(1i64 << (width - 1))
                };
                let high = if width == 64 {
                    i64::MAX
                } else {
                    (1i64 << (width - 1)) - 1
                };
                (TAG_INT, low, high)
            } else {
                let high = if width == 64 {
                    -1
                } else {
                    ((1u64 << width) - 1) as i64
                };
                (super::TAG_U64, 0, high)
            };
            for index in 0..74 {
                cells
                    .set(index, tag, if index % 2 == 0 { low } else { high })
                    .unwrap();
            }
            for index in 0..74 {
                assert_eq!(
                    cells.get(index),
                    Some(if index % 2 == 0 { low } else { high }),
                    "width {width}, signed {signed}, index {index}"
                );
            }
            let used = (37 * usize::from(width)) % 32;
            if used != 0 {
                let mask = u32::MAX << used;
                assert_eq!(cells.words.borrow()[cells.layout.row_words - 1] & mask, 0);
                assert_eq!(
                    cells.words.borrow()[2 * cells.layout.row_words - 1] & mask,
                    0
                );
            }
        }
    }
}

/// The packed ABI round-trips every element of a cross-word signed width, and a
/// linear store stays visible to the coordinate read without disturbing
/// neighbors.
#[test]
fn packed_tensor_abi_round_trips_cross_word_values() {
    let arena = arena();
    // Width 3 over [2, 11]: eleven elements of three bits make 33 bits, so the
    // last element of a row spans the word boundary and one padding bit ends
    // the row before the next row's fresh word.
    // SAFETY: live arena; the shape list is a live handle.
    let handle =
        unsafe { __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[2, 11]), 3, 1) };
    for index in 0..22 {
        let value = (index % 8) as i64 - 4;
        // SAFETY: live arena, tensor and coordinate list; the value fits the width.
        unsafe {
            __faber_clif_v1_packed_tensor_set(
                arena,
                handle,
                shape_list(arena, &[index / 11, index % 11]),
                TAG_INT,
                value,
            );
        }
    }
    for index in 0..22 {
        let expected = (index % 8) as i64 - 4;
        // SAFETY: live arena, tensor and coordinate list.
        unsafe {
            assert_eq!(
                __faber_clif_v1_packed_tensor_get(
                    arena,
                    handle,
                    shape_list(arena, &[index / 11, index % 11])
                ),
                expected,
                "coordinate {index}"
            );
            assert_eq!(
                __faber_clif_v1_packed_tensor_index(arena, handle, index),
                expected,
                "linear {index}"
            );
        }
    }
    // A linear store over the word boundary reaches the coordinate read, and the
    // first element of the next row (a fresh word) survives it.
    // SAFETY: live arena, tensor; the index and value are in range.
    unsafe {
        __faber_clif_v1_packed_tensor_set_index(arena, handle, 10, TAG_INT, -4);
        assert_eq!(
            __faber_clif_v1_packed_tensor_get(arena, handle, shape_list(arena, &[0, 10])),
            -4
        );
        assert_eq!(
            __faber_clif_v1_packed_tensor_index(arena, handle, 11),
            (11 % 8) as i64 - 4
        );
    }
    // Rank three: a coordinate resolves through every axis, linearly and back.
    // SAFETY: live arena; the shape list is a live handle.
    let ranked =
        unsafe { __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[2, 2, 5]), 4, 0) };
    // SAFETY: live arena, tensor and coordinate list; the value fits the width.
    unsafe {
        __faber_clif_v1_packed_tensor_set(
            arena,
            ranked,
            shape_list(arena, &[1, 1, 3]),
            super::TAG_U64,
            15,
        );
        assert_eq!(
            __faber_clif_v1_packed_tensor_get(arena, ranked, shape_list(arena, &[1, 1, 3])),
            15
        );
        assert_eq!(
            __faber_clif_v1_packed_tensor_index(arena, ranked, 18),
            15,
            "1*(2*5) + 1*5 + 3"
        );
    }
}

/// Unsigned carriers cross word boundaries and keep their neighbors: a width-63
/// element always shares words with both neighbors.
#[test]
fn packed_tensor_unsigned_carriers_span_words() {
    let arena = arena();
    // SAFETY: live arena; the shape list is a live handle.
    let handle =
        unsafe { __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[3]), 63, 0) };
    // SAFETY: live arena, tensor and coordinate lists; the values fit the width.
    unsafe {
        __faber_clif_v1_packed_tensor_set(
            arena,
            handle,
            shape_list(arena, &[1]),
            super::TAG_U64,
            i64::MAX,
        );
        assert_eq!(
            __faber_clif_v1_packed_tensor_get(arena, handle, shape_list(arena, &[1])),
            i64::MAX
        );
        assert_eq!(__faber_clif_v1_packed_tensor_index(arena, handle, 0), 0);
        assert_eq!(__faber_clif_v1_packed_tensor_index(arena, handle, 2), 0);
        // A nonnegative TAG_INT stores the same zero-extended value.
        __faber_clif_v1_packed_tensor_set_index(arena, handle, 0, TAG_INT, 5);
        assert_eq!(
            __faber_clif_v1_packed_tensor_get(arena, handle, shape_list(arena, &[0])),
            5
        );
        assert_eq!(
            __faber_clif_v1_packed_tensor_index(arena, handle, 1),
            i64::MAX,
            "the neighbor survives the shared words"
        );
        // Width 64 keeps whole words; the full bit pattern survives.
        let full = __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[1]), 64, 0);
        __faber_clif_v1_packed_tensor_set(arena, full, shape_list(arena, &[0]), super::TAG_U64, -1);
        assert_eq!(
            __faber_clif_v1_packed_tensor_get(arena, full, shape_list(arena, &[0])),
            -1
        );
    }
}

/// A zero extent makes an empty packed tensor whose metadata still serves both
/// storage variants.
#[test]
fn packed_tensor_zero_extents_and_shared_metadata() {
    let arena = arena();
    // SAFETY: live arena; the shape list is a live handle.
    let packed =
        unsafe { __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[3, 0]), 1, 0) };
    // SAFETY: live arena; the handles name registry tensors.
    unsafe {
        assert_eq!(__faber_clif_v1_tensor_length(arena, packed), 0);
        assert_eq!(__faber_clif_v1_tensor_extent(arena, packed, 0), 3);
        assert_eq!(__faber_clif_v1_tensor_extent(arena, packed, 1), 0);
        let cells = crate::list_ref(__faber_clif_v1_tensor_shape(arena, packed))
            .items
            .as_slice()
            .to_vec();
        assert_eq!(cells, vec![(TAG_INT, 3), (TAG_INT, 0)]);
        // A rank-one zero extent is empty too.
        let rank_one_empty =
            __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[0]), 7, 1);
        assert_eq!(__faber_clif_v1_tensor_length(arena, rank_one_empty), 0);
        // The same metadata serves dense handles.
        let dense = f64_tensor(arena, 1.0, &[2, 3]);
        assert_eq!(__faber_clif_v1_tensor_length(arena, dense), 6);
        assert_eq!(__faber_clif_v1_tensor_extent(arena, dense, 1), 3);
        let cells = crate::list_ref(__faber_clif_v1_tensor_shape(arena, dense))
            .items
            .as_slice()
            .to_vec();
        assert_eq!(cells, vec![(TAG_INT, 2), (TAG_INT, 3)]);
    }
}

/// Packed tensors live and die by the same generational registry as dense ones.
#[test]
fn packed_tensors_live_and_die_by_the_registry() {
    let mut host = TensorHost::new(allocator());
    let handle = host.register(TensorSlot::Packed(
        super::PackedTensor::new(allocator(), collect(allocator(), [2, 3]), 5, false).unwrap(),
    ));
    force_collection(&mut host);
    host.collect_if_due(&[handle]);
    assert!(
        host.live(handle).is_some(),
        "an extra root keeps a packed tensor"
    );
    force_collection(&mut host);
    host.collect_if_due(&[]);
    assert!(
        host.live(handle).is_none(),
        "an unrooted packed tensor frees"
    );
}

/// A pinned packed tensor survives collections and stays writable, as an
/// aggregate-stored handle must.
#[test]
fn packed_tensor_pin_keeps_it_across_collections() {
    let arena = arena();
    // SAFETY: live arena; the shape list is a live handle.
    let handle =
        unsafe { __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[2, 3]), 5, 0) };
    // SAFETY: live arena; the handle names a registry tensor.
    unsafe { __faber_clif_v1_tensor_pin(arena, handle) };
    force_collection(unsafe { host(arena) });
    unsafe { host(arena) }.collect_if_due(&[]);
    // SAFETY: live arena; the pinned handle still names the same packed tensor.
    unsafe {
        __faber_clif_v1_packed_tensor_set(arena, handle, shape_list(arena, &[1, 2]), TAG_INT, 7);
        assert_eq!(
            __faber_clif_v1_packed_tensor_get(arena, handle, shape_list(arena, &[1, 2])),
            7
        );
    }
}

/// Packed creation, access and store failures end the run with the shared
/// contract's text, in a child process (the traps exit).
#[test]
fn packed_tensor_failures_end_the_run_by_name() {
    const CHILD: &str = "FABER_TEST_PACKED_TENSOR_FAILURE";
    if let Ok(case) = std::env::var(CHILD) {
        let arena = arena();
        // SAFETY: live arena; the shape lists are live handles.
        let signed = unsafe {
            __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[2, 11]), 3, 1)
        };
        let unsigned =
            unsafe { __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[3]), 5, 0) };
        // SAFETY: live arena, tensors and lists; every case below is rejected.
        unsafe {
            match case.as_str() {
                "create-rank0" => {
                    __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[]), 3, 0);
                }
                "create-negative" => {
                    __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[-1]), 3, 0);
                }
                "create-width-low" => {
                    __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[1]), 0, 0);
                }
                "create-width-high" => {
                    __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[1]), 65, 0);
                }
                "create-signed-one" => {
                    __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[1]), 1, 1);
                }
                "create-flag" => {
                    __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[1]), 3, 2);
                }
                "create-overflow" => {
                    __faber_clif_v1_packed_tensor_create(
                        arena,
                        shape_list(arena, &[i64::MAX, 1]),
                        1,
                        0,
                    );
                }
                "create-count-overflow" => {
                    __faber_clif_v1_packed_tensor_create(
                        arena,
                        shape_list(arena, &[2, i64::MAX]),
                        1,
                        0,
                    );
                }
                "get-index" => {
                    __faber_clif_v1_packed_tensor_get(arena, signed, shape_list(arena, &[1, 11]));
                }
                "set-index" => {
                    __faber_clif_v1_packed_tensor_set(
                        arena,
                        signed,
                        shape_list(arena, &[2, 0]),
                        TAG_INT,
                        0,
                    );
                }
                "linear-index" => {
                    __faber_clif_v1_packed_tensor_index(arena, signed, 22);
                }
                "linear-store-index" => {
                    __faber_clif_v1_packed_tensor_set_index(arena, signed, -1, TAG_INT, 0);
                }
                "set-range" => {
                    __faber_clif_v1_packed_tensor_set(
                        arena,
                        signed,
                        shape_list(arena, &[0, 0]),
                        TAG_INT,
                        4,
                    );
                }
                "set-unsigned-negative" => {
                    __faber_clif_v1_packed_tensor_set(
                        arena,
                        unsigned,
                        shape_list(arena, &[0]),
                        TAG_INT,
                        -1,
                    );
                }
                "set-tag" => {
                    __faber_clif_v1_packed_tensor_set(
                        arena,
                        signed,
                        shape_list(arena, &[0, 0]),
                        super::TAG_U64,
                        1,
                    );
                }
                _ => panic!("unknown case {case}"),
            }
        }
        panic!("packed failure {case} returned");
    }
    for (case, expected) in [
        ("create-rank0", "error: tensor create invalid shape\n"),
        ("create-negative", "error: tensor get invalid index\n"),
        ("create-width-low", "error: clif tensor element kind\n"),
        ("create-width-high", "error: clif tensor element kind\n"),
        ("create-signed-one", "error: clif tensor element kind\n"),
        ("create-flag", "error: clif tensor element kind\n"),
        ("create-overflow", "error: tensor element count overflow\n"),
        (
            "create-count-overflow",
            "error: tensor element count overflow\n",
        ),
        ("get-index", "error: tensor get invalid index\n"),
        ("set-index", "error: tensor set invalid index\n"),
        ("linear-index", "error: tensor index out of bounds\n"),
        ("linear-store-index", "error: tensor index out of bounds\n"),
        ("set-range", "error[ERR033]: integer overflow\n"),
        ("set-unsigned-negative", "error[ERR033]: integer overflow\n"),
        ("set-tag", "error: tensor store element kind\n"),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "tensor::tests::packed_tensor_failures_end_the_run_by_name",
            ])
            .env(CHILD, case)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(70), "packed failure {case}");
        assert_eq!(
            String::from_utf8_lossy(&output.stderr),
            expected,
            "packed failure {case}"
        );
    }
}

/// A list handle of arbitrary tagged cells (flat element lists, word images,
/// byte streams).
fn cell_list(arena: *const Arena, cells: &[(i32, i64)]) -> *mut List {
    list_new_from(arena, cells)
}

/// One list's cells.
fn cells_of(list: *mut List) -> Vec<(i32, i64)> {
    // SAFETY: the handle is a live list this test allocated.
    unsafe { crate::list_ref(list) }.items.as_slice().to_vec()
}

/// The [2, 11] width-3 signed row words: eleven three-bit elements per row spill
/// one bit into a second word, whose remaining 31 bits are row padding.
fn cross_word_row_words(values: &[i64]) -> Vec<u32> {
    let raw = |value: i64| (value & 7) as u32;
    let mut words = Vec::new();
    for row in 0..2 {
        let mut word = 0u32;
        for column in 0..10 {
            word |= raw(values[row * 11 + column]) << (3 * column);
        }
        // The last element spans the word boundary: two bits stay behind.
        word |= (raw(values[row * 11 + 10]) & 0b011) << 30;
        words.push(word);
        words.push(raw(values[row * 11 + 10]) >> 2);
    }
    words
}

/// The flat-list import fills the shape exactly, rejects an element the packed
/// store would reject, and flatten exports the logical elements row-major.
#[test]
fn packed_tensor_flat_import_and_flatten_round_trip() {
    let arena = arena();
    let values: Vec<i64> = (0..22).map(|index| (index % 8) as i64 - 4).collect();
    let cells: Vec<(i32, i64)> = values.iter().map(|&value| (TAG_INT, value)).collect();
    // SAFETY: live arena; the lists are live handles.
    let imported = unsafe {
        __faber_clif_v1_packed_tensor_from_flat(
            arena,
            cell_list(arena, &cells),
            shape_list(arena, &[2, 11]),
            3,
            1,
        )
    };
    // SAFETY: live arena; the handles name registry tensors.
    unsafe {
        for (index, &value) in values.iter().enumerate() {
            assert_eq!(
                __faber_clif_v1_packed_tensor_get(
                    arena,
                    imported,
                    shape_list(arena, &[index as i64 / 11, index as i64 % 11])
                ),
                value,
                "coordinate {index}"
            );
            assert_eq!(
                __faber_clif_v1_packed_tensor_index(arena, imported, index as i64),
                value,
                "linear {index}"
            );
        }
        let flat = cells_of(__faber_clif_v1_packed_tensor_flatten(
            arena, imported, TAG_INT,
        ));
        assert_eq!(flat, cells, "flatten is row-major with the call's tag");
    }
    // A width-64 unsigned element crosses as a raw TAG_U64 pattern in and out.
    // SAFETY: live arena; the lists are live handles.
    let wide = unsafe {
        __faber_clif_v1_packed_tensor_from_flat(
            arena,
            cell_list(arena, &[(super::TAG_U64, -1)]),
            shape_list(arena, &[1]),
            64,
            0,
        )
    };
    // SAFETY: live arena; the handle names a registry tensor.
    unsafe {
        assert_eq!(
            __faber_clif_v1_packed_tensor_get(arena, wide, shape_list(arena, &[0])),
            -1
        );
        assert_eq!(
            cells_of(__faber_clif_v1_packed_tensor_flatten(
                arena,
                wide,
                super::TAG_U64
            )),
            vec![(super::TAG_U64, -1)]
        );
    }
    // A zero-extent shape takes an empty list and exports nothing.
    // SAFETY: live arena; the lists are live handles.
    let empty = unsafe {
        __faber_clif_v1_packed_tensor_from_flat(
            arena,
            cell_list(arena, &[]),
            shape_list(arena, &[3, 0]),
            3,
            1,
        )
    };
    // SAFETY: live arena; the handle names a registry tensor.
    unsafe {
        assert_eq!(
            cells_of(__faber_clif_v1_packed_tensor_flatten(arena, empty, TAG_INT)),
            Vec::<(i32, i64)>::new()
        );
        assert_eq!(
            cells_of(__faber_clif_v1_packed_tensor_to_words(arena, empty)),
            Vec::<(i32, i64)>::new()
        );
        assert_eq!(
            cells_of(__faber_clif_v1_packed_tensor_to_bytes(arena, empty, 0)),
            Vec::<(i32, i64)>::new()
        );
    }
}

/// The word import takes an exactly-sized row-padded image, zeroes dirty
/// trailing row padding on the way in, and the word export reproduces it.
#[test]
fn packed_tensor_word_round_trip_zeroes_row_padding() {
    let arena = arena();
    let values: Vec<i64> = (0..22).map(|index| (index % 8) as i64 - 4).collect();
    let cells: Vec<(i32, i64)> = values.iter().map(|&value| (TAG_INT, value)).collect();
    let expected_words = cross_word_row_words(&values);
    let expected_cells: Vec<(i32, i64)> = expected_words
        .iter()
        .map(|&word| (super::TAG_B32, i64::from(word)))
        .collect();
    // SAFETY: live arena; the lists are live handles.
    let imported = unsafe {
        __faber_clif_v1_packed_tensor_from_flat(
            arena,
            cell_list(arena, &cells),
            shape_list(arena, &[2, 11]),
            3,
            1,
        )
    };
    // SAFETY: live arena; the handles name registry tensors.
    unsafe {
        assert_eq!(
            cells_of(__faber_clif_v1_packed_tensor_to_words(arena, imported)),
            expected_cells,
            "the export is row-padded with zero trailing padding"
        );
    }
    // A word image with dirty padding bits imports to the same tensor: the
    // padding is zeroed before any element is read, and the export is clean.
    let mut dirty: Vec<(i32, i64)> = expected_words
        .iter()
        .map(|&word| (super::TAG_B32, i64::from(word)))
        .collect();
    dirty[1] = (super::TAG_B32, (dirty[1].1 as u64 | 0xFFFF_FFFE) as i64);
    dirty[3] = (super::TAG_B32, (dirty[3].1 as u64 | 0xFFFF_FFFE) as i64);
    // SAFETY: live arena; the list is a live handle.
    let from_dirty = unsafe {
        __faber_clif_v1_packed_tensor_from_words(
            arena,
            cell_list(arena, &dirty),
            shape_list(arena, &[2, 11]),
            3,
            1,
        )
    };
    // SAFETY: live arena; the handles name registry tensors.
    unsafe {
        assert_eq!(
            cells_of(__faber_clif_v1_packed_tensor_to_words(arena, from_dirty)),
            expected_cells,
            "imported row padding is zeroed"
        );
        assert_eq!(
            __faber_clif_v1_packed_tensor_get(arena, from_dirty, shape_list(arena, &[0, 10])),
            values[10],
            "the boundary element survives padding cleanup"
        );
        assert_eq!(
            cells_of(__faber_clif_v1_packed_tensor_flatten(
                arena, from_dirty, TAG_INT
            )),
            cells,
            "the word import matches the flat import element for element"
        );
    }
    // A zero-extent shape takes the empty word image.
    // SAFETY: live arena; the list is a live handle.
    let empty = unsafe {
        __faber_clif_v1_packed_tensor_from_words(
            arena,
            cell_list(arena, &[]),
            shape_list(arena, &[3, 0]),
            1,
            0,
        )
    };
    // SAFETY: live arena; the handle names a registry tensor.
    unsafe {
        assert_eq!(
            cells_of(__faber_clif_v1_packed_tensor_to_words(arena, empty)),
            Vec::<(i32, i64)>::new()
        );
    }
    // A zero outer extent must not overflow padding arithmetic for a huge row.
    for bytes in [false, true] {
        unsafe {
            let shape = shape_list(arena, &[0, i64::MAX]);
            let empty = if bytes {
                __faber_clif_v1_packed_tensor_from_bytes(
                    arena,
                    cell_list(arena, &[]),
                    shape,
                    64,
                    0,
                    0,
                )
            } else {
                __faber_clif_v1_packed_tensor_from_words(arena, cell_list(arena, &[]), shape, 64, 0)
            };
            assert!(cells_of(__faber_clif_v1_packed_tensor_to_words(arena, empty)).is_empty());
        }
    }
}

/// The byte import decodes each word in the hinted byte order at an exact
/// `4 * word_count` length, and the byte export encodes the same order.
#[test]
fn packed_tensor_byte_round_trip_matches_per_word_order() {
    let arena = arena();
    let values: Vec<i64> = (0..22).map(|index| (index % 8) as i64 - 4).collect();
    let cells: Vec<(i32, i64)> = values.iter().map(|&value| (TAG_INT, value)).collect();
    let words = cross_word_row_words(&values);
    let mut little = Vec::new();
    let mut big = Vec::new();
    for &word in &words {
        for byte in word.to_le_bytes() {
            little.push((super::TAG_B8, i64::from(byte)));
        }
        for byte in word.to_be_bytes() {
            big.push((super::TAG_B8, i64::from(byte)));
        }
    }
    // SAFETY: live arena; the lists are live handles.
    let imported = unsafe {
        __faber_clif_v1_packed_tensor_from_flat(
            arena,
            cell_list(arena, &cells),
            shape_list(arena, &[2, 11]),
            3,
            1,
        )
    };
    // SAFETY: live arena; the handles name registry tensors.
    unsafe {
        assert_eq!(
            cells_of(__faber_clif_v1_packed_tensor_to_bytes(arena, imported, 0)),
            little,
            "little-endian export encodes each word low byte first"
        );
        assert_eq!(
            cells_of(__faber_clif_v1_packed_tensor_to_bytes(arena, imported, 1)),
            big,
            "big-endian export encodes each word high byte first"
        );
    }
    // Each hinted order imports back to the original tensor.
    for (image, flag) in [(little.clone(), 0), (big.clone(), 1)] {
        // SAFETY: live arena; the list is a live handle.
        let decoded = unsafe {
            __faber_clif_v1_packed_tensor_from_bytes(
                arena,
                cell_list(arena, &image),
                shape_list(arena, &[2, 11]),
                3,
                1,
                flag,
            )
        };
        // SAFETY: live arena; the handles name registry tensors.
        unsafe {
            assert_eq!(
                cells_of(__faber_clif_v1_packed_tensor_flatten(
                    arena, decoded, TAG_INT
                )),
                cells,
                "flag {flag} round trip"
            );
        }
    }
    // The wrong hint decodes a different tensor: the byte order is per word.
    // SAFETY: live arena; the list is a live handle.
    let swapped = unsafe {
        __faber_clif_v1_packed_tensor_from_bytes(
            arena,
            cell_list(arena, &big),
            shape_list(arena, &[2, 11]),
            3,
            1,
            0,
        )
    };
    // SAFETY: live arena; the handles name registry tensors.
    unsafe {
        assert_ne!(
            cells_of(__faber_clif_v1_packed_tensor_flatten(
                arena, swapped, TAG_INT
            )),
            cells,
            "the swapped word order decodes different elements"
        );
    }
    // A zero-extent shape takes the empty byte stream.
    // SAFETY: live arena; the list is a live handle.
    let empty = unsafe {
        __faber_clif_v1_packed_tensor_from_bytes(
            arena,
            cell_list(arena, &[]),
            shape_list(arena, &[0]),
            7,
            1,
            0,
        )
    };
    // SAFETY: live arena; the handle names a registry tensor.
    unsafe {
        assert_eq!(
            cells_of(__faber_clif_v1_packed_tensor_flatten(arena, empty, TAG_INT)),
            Vec::<(i32, i64)>::new()
        );
    }
}

#[test]
fn packed_image_count_mismatch_recovers() {
    let arena = arena();
    // SAFETY: all lists belong to this live arena.
    unsafe {
        for (shape, words) in [
            (&[2, 11][..], 3),
            (&[1_000_000_000_000][..], 0),
            (&[3, 0][..], 1),
        ] {
            assert_eq!(
                __faber_clif_v1_packed_tensor_from_words(
                    arena,
                    cell_list(arena, &vec![(super::TAG_B32, 0); words]),
                    shape_list(arena, shape),
                    3,
                    0
                ),
                0
            );
        }
        for (shape, bytes) in [(&[2, 11][..], 15), (&[3, 0][..], 4)] {
            assert_eq!(
                __faber_clif_v1_packed_tensor_from_bytes(
                    arena,
                    cell_list(arena, &vec![(super::TAG_B8, 0); bytes]),
                    shape_list(arena, shape),
                    3,
                    0,
                    0
                ),
                0
            );
        }
        assert_ne!(
            __faber_clif_v1_packed_tensor_from_words(
                arena,
                cell_list(arena, &[(super::TAG_B32, 0)]),
                shape_list(arena, &[1]),
                3,
                0
            ),
            0
        );
        assert_ne!(
            __faber_clif_v1_packed_tensor_from_bytes(
                arena,
                cell_list(arena, &[(super::TAG_B8, 0); 4]),
                shape_list(arena, &[1]),
                3,
                0,
                0
            ),
            0
        );
    }
}

/// Packed conversion failures end the run with the shared contract's text, in a
/// child process (the traps exit).
#[test]
fn packed_tensor_conversion_failures_end_the_run_by_name() {
    const CHILD: &str = "FABER_TEST_PACKED_TENSOR_CONVERSION_FAILURE";
    if let Ok(case) = std::env::var(CHILD) {
        let arena = arena();
        // SAFETY: live arena; the lists are live handles.
        unsafe {
            match case.as_str() {
                "flat-count" => {
                    __faber_clif_v1_packed_tensor_from_flat(
                        arena,
                        cell_list(arena, &[(TAG_INT, 0); 5]),
                        shape_list(arena, &[2, 3]),
                        5,
                        0,
                    );
                }
                "flat-count-zero-extent" => {
                    __faber_clif_v1_packed_tensor_from_flat(
                        arena,
                        cell_list(arena, &[(TAG_INT, 0)]),
                        shape_list(arena, &[3, 0]),
                        3,
                        0,
                    );
                }
                "flat-range" => {
                    __faber_clif_v1_packed_tensor_from_flat(
                        arena,
                        cell_list(arena, &[(TAG_INT, 16)]),
                        shape_list(arena, &[1]),
                        5,
                        1,
                    );
                }
                "flat-tag" => {
                    __faber_clif_v1_packed_tensor_from_flat(
                        arena,
                        cell_list(arena, &[(super::TAG_U64, 1)]),
                        shape_list(arena, &[1]),
                        5,
                        1,
                    );
                }
                "words-tag" | "bytes-tag" | "shape-tag" | "shape-empty" | "width" | "sign"
                | "layout" => {
                    let shape = match case.as_str() {
                        "shape-tag" => cell_list(arena, &[(super::TAG_B8, 1)]),
                        "shape-empty" => shape_list(arena, &[]),
                        "layout" => shape_list(arena, &[i64::MAX, i64::MAX]),
                        _ => shape_list(arena, &[1]),
                    };
                    if case == "bytes-tag" {
                        __faber_clif_v1_packed_tensor_from_bytes(
                            arena,
                            cell_list(arena, &[(TAG_INT, 0)]),
                            shape,
                            3,
                            0,
                            0,
                        );
                    } else {
                        let tag = if case == "words-tag" {
                            TAG_INT
                        } else {
                            super::TAG_B32
                        };
                        __faber_clif_v1_packed_tensor_from_words(
                            arena,
                            cell_list(arena, &[(tag, 0)]),
                            shape,
                            if case == "width" { 65 } else { 3 },
                            if case == "sign" { 2 } else { 0 },
                        );
                    }
                }
                "words-range" => {
                    __faber_clif_v1_packed_tensor_from_words(
                        arena,
                        cell_list(arena, &[(super::TAG_B32, -1)]),
                        shape_list(arena, &[1]),
                        3,
                        0,
                    );
                }
                "bytes-element" => {
                    __faber_clif_v1_packed_tensor_from_bytes(
                        arena,
                        cell_list(
                            arena,
                            &[
                                (super::TAG_B8, 256),
                                (super::TAG_B8, 0),
                                (super::TAG_B8, 0),
                                (super::TAG_B8, 0),
                            ],
                        ),
                        shape_list(arena, &[1]),
                        3,
                        0,
                        0,
                    );
                }
                _ => panic!("unknown case {case}"),
            }
        }
        panic!("packed conversion failure {case} returned");
    }
    for (case, expected) in [
        (
            "flat-count",
            "error: tensor element count does not match shape\n",
        ),
        (
            "flat-count-zero-extent",
            "error: tensor element count does not match shape\n",
        ),
        ("flat-range", "error[ERR033]: integer overflow\n"),
        ("flat-tag", "error: tensor store element kind\n"),
        ("words-tag", "error: tensor store element range\n"),
        ("bytes-tag", "error: list<b8> element is not a byte\n"),
        ("shape-tag", "error: tensor get invalid index\n"),
        ("shape-empty", "error: tensor create invalid shape\n"),
        ("width", "error: clif tensor element kind\n"),
        ("sign", "error: clif tensor element kind\n"),
        ("layout", "error: tensor element count overflow\n"),
        ("words-range", "error: tensor store element range\n"),
        ("bytes-element", "error: list<b8> element is not a byte\n"),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "tensor::tests::packed_tensor_conversion_failures_end_the_run_by_name",
            ])
            .env(CHILD, case)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(70), "packed conversion {case}");
        assert_eq!(
            String::from_utf8_lossy(&output.stderr),
            expected,
            "packed conversion {case}"
        );
    }
}

#[test]
fn packed_outer_views_share_storage_and_survive_collection() {
    const CHILD: &str = "FABER_TEST_PACKED_VIEW_REFUSAL";
    let arena = arena();
    if let Ok(case) = std::env::var(CHILD) {
        let parent = unsafe {
            __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[2, 3]), 3, 0)
        };
        match case.as_str() {
            "write" => {
                let view = unsafe { __faber_clif_v1_packed_tensor_slice(arena, parent, 0, 2, 1) };
                unsafe { __faber_clif_v1_packed_tensor_set_index(arena, view, 0, TAG_INT, 1) };
            }
            "reshape-inner" => {
                unsafe {
                    __faber_clif_v1_packed_tensor_reshape(arena, parent, shape_list(arena, &[3, 2]))
                };
            }
            "reshape-count" => {
                unsafe {
                    __faber_clif_v1_packed_tensor_reshape(arena, parent, shape_list(arena, &[4, 2]))
                };
            }
            "slice-inner" => {
                let keeps = list_new_from(arena, &[(crate::TAG_BOOL, 1), (crate::TAG_BOOL, 1)]);
                let inclusive = list_new_from(arena, &[(crate::TAG_BOOL, 0), (crate::TAG_BOOL, 0)]);
                unsafe {
                    __faber_clif_v1_packed_tensor_slice_nd(
                        arena,
                        parent,
                        shape_list(arena, &[0, 1]),
                        shape_list(arena, &[2, 3]),
                        shape_list(arena, &[1, 1]),
                        keeps,
                        inclusive,
                    );
                }
            }
            "slice-nonleading" => {
                let parent = unsafe {
                    __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[2, 2, 3]), 3, 0)
                };
                let keeps = list_new_from(arena, &[(crate::TAG_BOOL, 1); 3]);
                let inclusive = list_new_from(arena, &[(crate::TAG_BOOL, 0); 3]);
                unsafe {
                    __faber_clif_v1_packed_tensor_slice_nd(
                        arena,
                        parent,
                        shape_list(arena, &[0, 0, 0]),
                        shape_list(arena, &[2, 2, 3]),
                        shape_list(arena, &[1, 1, 1]),
                        keeps,
                        inclusive,
                    );
                }
            }
            "transpose" => unsafe {
                __faber_clif_v1_packed_tensor_transpose(arena, parent);
            },
            "view-regroup" => {
                let parent = unsafe {
                    __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[2, 2, 3]), 3, 0)
                };
                let view = unsafe { __faber_clif_v1_packed_tensor_slice(arena, parent, 0, 1, 1) };
                unsafe {
                    __faber_clif_v1_packed_tensor_reshape(arena, view, shape_list(arena, &[2, 3]));
                }
            }
            _ => panic!("unknown refusal case {case}"),
        }
        panic!("packed view refusal {case} returned");
    }

    let parent =
        unsafe { __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[3, 3]), 3, 0) };
    let reshaped = unsafe {
        __faber_clif_v1_packed_tensor_reshape(arena, parent, shape_list(arena, &[1, 3, 3]))
    };
    unsafe { __faber_clif_v1_packed_tensor_set_index(arena, parent, 4, TAG_INT, 6) };
    assert_eq!(
        unsafe { __faber_clif_v1_packed_tensor_index(arena, reshaped, 4) },
        6
    );
    let slice = unsafe { __faber_clif_v1_packed_tensor_slice(arena, parent, 1, 3, 1) };
    unsafe { __faber_clif_v1_packed_tensor_set_index(arena, parent, 7, TAG_INT, 5) };
    assert_eq!(
        unsafe { __faber_clif_v1_packed_tensor_index(arena, slice, 4) },
        5
    );
    let nd_parent =
        unsafe { __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[2, 3, 2]), 3, 0) };
    unsafe { __faber_clif_v1_packed_tensor_set_index(arena, nd_parent, 8, TAG_INT, 7) };
    let nd_keeps = list_new_from(
        arena,
        &[
            (crate::TAG_BOOL, 1),
            (crate::TAG_BOOL, 0),
            (crate::TAG_BOOL, 1),
        ],
    );
    let nd_inclusive = list_new_from(
        arena,
        &[
            (crate::TAG_BOOL, 0),
            (crate::TAG_BOOL, 0),
            (crate::TAG_BOOL, 0),
        ],
    );
    let nd_view = unsafe {
        __faber_clif_v1_packed_tensor_slice_nd(
            arena,
            nd_parent,
            shape_list(arena, &[0, 1, 0]),
            shape_list(arena, &[2, 2, 2]),
            shape_list(arena, &[1, 1, 1]),
            nd_keeps,
            nd_inclusive,
        )
    };
    assert_eq!(
        unsafe { __faber_clif_v1_packed_tensor_index(arena, nd_view, 2) },
        7
    );

    let host = unsafe { host(arena) };
    force_collection(host);
    host.collect_if_due(&[slice]);
    assert!(
        host.live(parent).is_none(),
        "collection frees the unrooted parent"
    );
    assert!(
        host.live(slice).is_some(),
        "the rooted view remains registered"
    );
    assert_eq!(
        unsafe { __faber_clif_v1_packed_tensor_index(arena, slice, 4) },
        5
    );

    for (case, expected) in [
        ("write", "error: tensor edge views do not support writes\n"),
        (
            "reshape-inner",
            "error: tensor reshape layout cannot be represented as a view\n",
        ),
        (
            "reshape-count",
            "error: tensor reshape element count mismatch\n",
        ),
        (
            "slice-inner",
            "error: tensor reshape layout cannot be represented as a view\n",
        ),
        (
            "slice-nonleading",
            "error: tensor reshape layout cannot be represented as a view\n",
        ),
        (
            "transpose",
            "error: tensor reshape layout cannot be represented as a view\n",
        ),
        (
            "view-regroup",
            "error: tensor reshape layout cannot be represented as a view\n",
        ),
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "tensor::tests::packed_outer_views_share_storage_and_survive_collection",
            ])
            .env(CHILD, case)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(70), "packed view {case}");
        assert_eq!(
            String::from_utf8_lossy(&output.stderr),
            expected,
            "packed view {case}"
        );
    }
}
/// Dense operations reject a packed handle instead of computing on its words as
/// cells: data reads, stores, sums, both copy operands and an indirect lift
/// operand all end the run with the element-kind failure.
#[test]
fn dense_operations_reject_packed_handles() {
    const CHILD: &str = "FABER_TEST_DENSE_ON_PACKED";
    if let Ok(case) = std::env::var(CHILD) {
        let arena = arena();
        // SAFETY: live arena; the shape list is a live handle.
        let packed = unsafe {
            __faber_clif_v1_packed_tensor_create(arena, shape_list(arena, &[2, 2]), 3, 0)
        };
        let dense = f64_tensor(arena, 1.0, &[2, 2]);
        // SAFETY: live arena, tensors and lists; every case below is rejected.
        unsafe {
            match case.as_str() {
                "get" => {
                    __faber_clif_v1_tensor_get(arena, packed, shape_list(arena, &[0, 0]));
                }
                "index" => {
                    super::__faber_clif_v1_tensor_index(arena, packed, 0);
                }
                "set" => {
                    __faber_clif_v1_tensor_set(
                        arena,
                        packed,
                        shape_list(arena, &[0, 0]),
                        TAG_FLOAT,
                        0,
                    );
                }
                "sum" => {
                    __faber_clif_v1_tensor_sum(arena, packed, 1);
                }
                "copy-source" => {
                    __faber_clif_v1_tensor_copy_into(arena, dense, packed);
                }
                "copy-destination" => {
                    __faber_clif_v1_tensor_copy_into(arena, packed, dense);
                }
                "lift-operand" => {
                    __faber_clif_v1_tensor_lift(arena, 0, 19, packed, TAG_FLOAT, 0, 1);
                }
                _ => panic!("unknown case {case}"),
            }
        }
        panic!("dense on packed {case} returned");
    }
    for case in [
        "get",
        "index",
        "set",
        "sum",
        "copy-source",
        "copy-destination",
        "lift-operand",
    ] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "tensor::tests::dense_operations_reject_packed_handles",
            ])
            .env(CHILD, case)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(70), "dense on packed {case}");
        assert_eq!(
            String::from_utf8_lossy(&output.stderr),
            "error: tensor store element kind\n",
            "dense on packed {case}"
        );
    }
}

/// The packed entries reject a dense or lane handle with the same element-kind
/// failure.
#[test]
fn packed_operations_reject_dense_handles() {
    const CHILD: &str = "FABER_TEST_PACKED_ON_DENSE";
    if let Ok(case) = std::env::var(CHILD) {
        let arena = arena();
        let dense = f64_tensor(arena, 1.0, &[2, 2]);
        // SAFETY: live arena, tensor and lists; every case below is rejected.
        unsafe {
            match case.as_str() {
                "get" => {
                    __faber_clif_v1_packed_tensor_get(arena, dense, shape_list(arena, &[0, 0]));
                }
                "index" => {
                    __faber_clif_v1_packed_tensor_index(arena, dense, 0);
                }
                "set" => {
                    __faber_clif_v1_packed_tensor_set(
                        arena,
                        dense,
                        shape_list(arena, &[0, 0]),
                        TAG_INT,
                        0,
                    );
                }
                "set-index" => {
                    __faber_clif_v1_packed_tensor_set_index(arena, dense, 0, TAG_INT, 0);
                }
                "lane" => {
                    let lanes = lane_tensor(arena, 2);
                    __faber_clif_v1_packed_tensor_index(arena, lanes, 0);
                }
                _ => panic!("unknown case {case}"),
            }
        }
        panic!("packed on dense {case} returned");
    }
    for case in ["get", "index", "set", "set-index", "lane"] {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "tensor::tests::packed_operations_reject_dense_handles",
            ])
            .env(CHILD, case)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(70), "packed on dense {case}");
        assert_eq!(
            String::from_utf8_lossy(&output.stderr),
            "error: tensor store element kind\n",
            "packed on dense {case}"
        );
    }
}

/// Matrix kernels must visit adjacent RHS columns together, not stream a
/// strided column for each finished dot product.
#[test]
fn tensor_matmul_matrix_streams_rhs_across_columns() {
    use std::cell::RefCell;

    struct Traced<'a> {
        value: i64,
        reads: &'a RefCell<Vec<usize>>,
    }
    macro_rules! traced_read {
        ($kind:ty) => {
            impl super::Read<$kind> for [Traced<'_>] {
                fn read(&self, index: usize) -> $kind {
                    self[index].reads.borrow_mut().push(index);
                    self[index].value as $kind
                }
            }
        };
    }
    traced_read!(f64);
    traced_read!(i128);
    traced_read!(u128);

    let reads = RefCell::new(Vec::new());
    let right: Vec<_> = (1..=6)
        .map(|value| Traced {
            value,
            reads: &reads,
        })
        .collect();
    let right_slice = super::MatrixSlice::contiguous(&right, 3);
    let mut floats = [0.0_f64; 3];
    super::matmul_float_matrix(
        &super::MatrixSlice::contiguous(&[2.0_f64, 3.0], 2),
        &right_slice,
        &mut floats,
        1,
        2,
        3,
    );
    assert_eq!(floats, [14.0, 19.0, 24.0]);
    assert_eq!(*reads.borrow(), [0, 1, 2, 3, 4, 5]);
    reads.borrow_mut().clear();
    let mut signed = [0_i64; 3];
    super::matmul_signed_matrix(
        &super::MatrixSlice::contiguous(&[2_i64, 3], 2),
        &right_slice,
        &mut signed,
        1,
        2,
        3,
    );
    assert_eq!(signed, [14, 19, 24]);
    assert_eq!(*reads.borrow(), [0, 1, 2, 3, 4, 5]);
    reads.borrow_mut().clear();
    let mut unsigned = [0_u64; 3];
    super::matmul_unsigned_matrix(
        &super::MatrixSlice::contiguous(&[2_u64, 3], 2),
        &right_slice,
        &mut unsigned,
        1,
        2,
        3,
    );
    assert_eq!(unsigned, [14, 19, 24]);
    assert_eq!(*reads.borrow(), [0, 1, 2, 3, 4, 5]);
}

/// Integer tiles on both sides of the boundary retain their independent sums.
#[test]
fn tensor_matmul_integer_tiles_cross_both_boundaries() {
    let rows = 65;
    let columns = 66;
    let left: Vec<i64> = (0..rows).flat_map(|row| [row as i64, 2]).collect();
    let right: Vec<i64> = (0..columns)
        .map(|column| column as i64)
        .chain(std::iter::repeat_n(3, columns))
        .collect();
    let mut signed = vec![0_i64; rows * columns];
    super::matmul_signed_matrix(
        &super::MatrixSlice::contiguous(&left, 2),
        &super::MatrixSlice::contiguous(&right, columns),
        &mut signed,
        rows,
        2,
        columns,
    );
    let left_unsigned: Vec<u64> = left.iter().map(|&v| v as u64).collect();
    let right_unsigned: Vec<u64> = right.iter().map(|&v| v as u64).collect();
    let mut unsigned = vec![0_u64; rows * columns];
    super::matmul_unsigned_matrix(
        &super::MatrixSlice::contiguous(&left_unsigned, 2),
        &super::MatrixSlice::contiguous(&right_unsigned, columns),
        &mut unsigned,
        rows,
        2,
        columns,
    );
    for row in 0..rows {
        for column in 0..columns {
            let expected = (row * column + 6) as i64;
            assert_eq!(signed[row * columns + column], expected);
            assert_eq!(unsigned[row * columns + column], expected as u64);
        }
    }
}

#[test]
fn byte_view_conversion_tensor_reads_window_and_rejects_short_input() {
    let arena = arena();
    let source = cell_list(
        arena,
        &[
            (TAG_INT, 99),
            (TAG_INT, 1),
            (TAG_INT, 2),
            (TAG_INT, 3),
            (TAG_INT, 4),
            (TAG_INT, 88),
        ],
    );
    let view = unsafe { crate::list::__faber_clif_v1_byte_view(arena, source, 1, 4) };
    for (flag, expected) in [(0, 0x0403_0201), (1, 0x0102_0304)] {
        let tensor = unsafe {
            super::__faber_clif_v1_byte_view_tensor(
                arena,
                view,
                4,
                shape_list(arena, &[1]),
                5,
                flag,
            )
        };
        assert_ne!(tensor, 0);
        assert_eq!(
            unsafe { host(arena) }.get(tensor).cells.borrow().raw(0),
            expected
        );
    }
    let short = unsafe {
        super::__faber_clif_v1_byte_view_tensor(arena, view, 4, shape_list(arena, &[2]), 5, 0)
    };
    assert_eq!(short, 0);
    let oversized = unsafe {
        super::__faber_clif_v1_byte_view_tensor(arena, view, 4, shape_list(arena, &[0]), 5, 0)
    };
    assert_eq!(
        oversized, 0,
        "a window longer than the tensor image must not ignore its trailing bytes"
    );
}

#[test]
fn byte_view_tensor_reads_nested_text_window() {
    let arena = arena();
    let text = crate::text::text_new(arena, &[99, 88, 1, 2, 3, 4, 77]);
    // SAFETY: each descriptor is within its parent and the backing remains live.
    let parent = unsafe { crate::list::__faber_clif_v1_byte_list_view(arena, 1, text, 1, 5) };
    let child =
        unsafe { crate::list::__faber_clif_v1_byte_list_view(arena, 2, parent.cast(), 1, 4) };
    let tensor = unsafe {
        super::__faber_clif_v1_byte_view_tensor(arena, child, 4, shape_list(arena, &[1]), 5, 0)
    };
    assert_ne!(tensor, 0);
    assert_eq!(
        unsafe { host(arena) }.get(tensor).cells.borrow().raw(0),
        0x0403_0201
    );
    let wrong_size = unsafe {
        super::__faber_clif_v1_byte_view_tensor(arena, child, 8, shape_list(arena, &[2]), 5, 0)
    };
    assert_eq!(wrong_size, 0);
}

#[test]
fn byte_list_tensor_decodes_each_carrier_and_requires_exact_length() {
    let arena = arena();
    let source = cell_list(
        arena,
        &[(TAG_INT, 1), (TAG_INT, 2), (TAG_INT, 3), (TAG_INT, 4)],
    );
    let text = crate::text::text_new(arena, &[1, 2, 3, 4]);
    let parent = unsafe { crate::list::__faber_clif_v1_byte_list_view(arena, 1, text, 0, 4) };
    for (kind, handle) in [
        (0, source.cast_const().cast()),
        (1, text),
        (2, parent.cast()),
    ] {
        for (flag, expected) in [(0, 0x0403_0201), (1, 0x0102_0304)] {
            let tensor = unsafe {
                super::__faber_clif_v1_byte_list_tensor(
                    arena,
                    kind,
                    handle,
                    shape_list(arena, &[1]),
                    5,
                    flag,
                )
            };
            assert_ne!(tensor, 0);
            assert_eq!(
                unsafe { host(arena) }.get(tensor).cells.borrow().raw(0),
                expected
            );
        }
        for size in [0, 2] {
            assert_eq!(
                unsafe {
                    super::__faber_clif_v1_byte_list_tensor(
                        arena,
                        kind,
                        handle,
                        shape_list(arena, &[size]),
                        5,
                        0,
                    )
                },
                0
            );
        }
    }
}

#[test]
fn byte_list_tensor_decodes_narrow_integer_carriers() {
    let arena = arena();
    for (element_kind, bytes, expected_le, expected_be) in [
        (10, vec![0x80], -128_i64, -128_i64),
        (11, vec![0x80, 0xff], -128_i64, -32513_i64),
        (12, vec![0x80, 0xff], 65408_i64, 33023_i64),
    ] {
        let cells: Vec<_> = bytes.iter().map(|&b| (TAG_INT, i64::from(b))).collect();
        let list = cell_list(arena, &cells);
        let text = crate::text::text_new(arena, &bytes);
        let window = unsafe {
            crate::list::__faber_clif_v1_byte_list_view(arena, 1, text, 0, bytes.len() as i64)
        };
        for (carrier, handle) in [(0, list.cast_const().cast()), (1, text), (2, window.cast())] {
            for (flags, expected) in [(0, expected_le), (1, expected_be)] {
                let tensor = unsafe {
                    super::__faber_clif_v1_byte_list_tensor(
                        arena,
                        carrier,
                        handle,
                        shape_list(arena, &[1]),
                        element_kind,
                        flags,
                    )
                };
                assert_ne!(tensor, 0);
                assert_eq!(
                    unsafe { host(arena) }.get(tensor).cells.borrow().raw(0),
                    expected as u64
                );
            }
            assert_eq!(
                unsafe {
                    super::__faber_clif_v1_byte_list_tensor(
                        arena,
                        carrier,
                        handle,
                        shape_list(arena, &[2]),
                        element_kind,
                        0,
                    )
                },
                0
            );
        }
    }
}

#[test]
fn tensor_shaped_compare_covers_all_ops_strict_nan_empty_broadcasts_and_zero_allocation() {
    use super::__faber_clif_v1_tensor_shaped_compare;
    use crate::{TAG_TENSOR, TAG_U64};
    let arena = arena();

    let make_f64 = |values: &[f64], shape: &[i64]| -> i64 {
        let handle = f64_tensor(arena, 0.0, shape);
        for (i, &v) in values.iter().enumerate() {
            unsafe {
                __faber_clif_v1_tensor_set(
                    arena,
                    handle,
                    shape_list(arena, &[i as i64]),
                    TAG_FLOAT,
                    f64::to_bits(v) as i64,
                );
            }
        }
        handle
    };

    let a = make_f64(&[1.0, 2.0, 3.0], &[3]);
    let b = make_f64(&[2.0, 3.0, 4.0], &[3]);
    let eq_mid = make_f64(&[2.0, 2.0, 4.0], &[3]);
    let nan_t = make_f64(&[1.0, f64::NAN, 3.0], &[3]);
    let empty_1d = f64_tensor(arena, 0.0, &[0]);
    let empty_2d = f64_tensor(arena, 0.0, &[2, 0]);

    // Record live tensor count before comparisons to prove zero mask tensor allocations!
    let count_before = unsafe { host(arena) }.entries.len();

    // Strict vs non-strict on same-shape f64
    // op codes: 0 = Below (<), 1 = BelowEq (<=), 2 = Above (>), 3 = AboveEq (>=)
    unsafe {
        assert_eq!(
            __faber_clif_v1_tensor_shaped_compare(arena, 0, TAG_TENSOR, a, TAG_TENSOR, b),
            1
        );
        assert_eq!(
            __faber_clif_v1_tensor_shaped_compare(arena, 1, TAG_TENSOR, a, TAG_TENSOR, b),
            1
        );
        assert_eq!(
            __faber_clif_v1_tensor_shaped_compare(arena, 2, TAG_TENSOR, a, TAG_TENSOR, b),
            0
        );
        assert_eq!(
            __faber_clif_v1_tensor_shaped_compare(arena, 3, TAG_TENSOR, a, TAG_TENSOR, b),
            0
        );

        // All-strict edge: [1, 2, 3] vs [2, 2, 4] -> Below false, BelowEq true
        assert_eq!(
            __faber_clif_v1_tensor_shaped_compare(arena, 0, TAG_TENSOR, a, TAG_TENSOR, eq_mid),
            0
        );
        assert_eq!(
            __faber_clif_v1_tensor_shaped_compare(arena, 1, TAG_TENSOR, a, TAG_TENSOR, eq_mid),
            1
        );

        // NaN in left, right, or scalar makes all four return 0
        for op in 0..=3 {
            assert_eq!(
                __faber_clif_v1_tensor_shaped_compare(arena, op, TAG_TENSOR, nan_t, TAG_TENSOR, b),
                0
            );
            assert_eq!(
                __faber_clif_v1_tensor_shaped_compare(arena, op, TAG_TENSOR, a, TAG_TENSOR, nan_t),
                0
            );
            assert_eq!(
                __faber_clif_v1_tensor_shaped_compare(
                    arena,
                    op,
                    TAG_TENSOR,
                    a,
                    TAG_FLOAT,
                    f64::to_bits(f64::NAN) as i64
                ),
                0
            );
            assert_eq!(
                __faber_clif_v1_tensor_shaped_compare(
                    arena,
                    op,
                    TAG_FLOAT,
                    f64::to_bits(f64::NAN) as i64,
                    TAG_TENSOR,
                    a
                ),
                0
            );
        }

        // Empty shapes evaluate vacuously to 1 for all four ops (even with NaN scalar)
        for op in 0..=3 {
            assert_eq!(
                __faber_clif_v1_tensor_shaped_compare(
                    arena, op, TAG_TENSOR, empty_1d, TAG_TENSOR, empty_1d
                ),
                1
            );
            assert_eq!(
                __faber_clif_v1_tensor_shaped_compare(
                    arena, op, TAG_TENSOR, empty_2d, TAG_TENSOR, empty_2d
                ),
                1
            );
            assert_eq!(
                __faber_clif_v1_tensor_shaped_compare(
                    arena,
                    op,
                    TAG_TENSOR,
                    empty_1d,
                    TAG_FLOAT,
                    f64::to_bits(f64::NAN) as i64
                ),
                1
            );
            assert_eq!(
                __faber_clif_v1_tensor_shaped_compare(
                    arena,
                    op,
                    TAG_FLOAT,
                    f64::to_bits(f64::NAN) as i64,
                    TAG_TENSOR,
                    empty_1d
                ),
                1
            );
        }

        // Both broadcast directions preserve operand order: [1, 2, 3] vs 0.0 and 0.0 vs [1, 2, 3]
        let zero_bits = f64::to_bits(0.0) as i64;
        assert_eq!(
            __faber_clif_v1_tensor_shaped_compare(arena, 2, TAG_TENSOR, a, TAG_FLOAT, zero_bits),
            1
        );
        assert_eq!(
            __faber_clif_v1_tensor_shaped_compare(arena, 0, TAG_TENSOR, a, TAG_FLOAT, zero_bits),
            0
        );
        assert_eq!(
            __faber_clif_v1_tensor_shaped_compare(arena, 0, TAG_FLOAT, zero_bits, TAG_TENSOR, a),
            1
        );
        assert_eq!(
            __faber_clif_v1_tensor_shaped_compare(arena, 2, TAG_FLOAT, zero_bits, TAG_TENSOR, a),
            0
        );

        // Unsigned u64 with high bit set (> i64::MAX)
        let u64_t = __faber_clif_v1_tensor_create(
            arena,
            TAG_U64,
            (u64::MAX - 1) as i64,
            shape_list(arena, &[2]),
            6,
        );
        assert_eq!(
            __faber_clif_v1_tensor_shaped_compare(arena, 2, TAG_TENSOR, u64_t, TAG_U64, 1),
            1
        );
        assert_eq!(
            __faber_clif_v1_tensor_shaped_compare(arena, 0, TAG_U64, 1, TAG_TENSOR, u64_t),
            1
        );
        assert_eq!(
            __faber_clif_v1_tensor_shaped_compare(arena, 0, TAG_TENSOR, u64_t, TAG_U64, 1),
            0
        );
    }

    // Only the one extra u64_t tensor was created; zero boolean mask tensors were allocated.
    let count_after = unsafe { host(arena) }.entries.len();
    assert_eq!(count_after, count_before + 1);
}

#[test]
fn b16_tensor_create_store_and_load_under_u16_kind() {
    let arena = arena();
    let tag_b16 = crate::values::TAG_BITS + 1;
    // SAFETY: live arena and shape list; kind 12 is `abi::device::TENSOR_KIND_U16`
    // used by CLIF lowering for both `u16` and `b16` tensors.
    let handle =
        unsafe { __faber_clif_v1_tensor_create(arena, tag_b16, 0, shape_list(arena, &[4]), 12) };
    unsafe {
        __faber_clif_v1_tensor_set(arena, handle, shape_list(arena, &[0]), tag_b16, 1024);
        __faber_clif_v1_tensor_set(arena, handle, shape_list(arena, &[3]), tag_b16, 0xffff);
        assert_eq!(
            __faber_clif_v1_tensor_get(arena, handle, shape_list(arena, &[0])),
            1024
        );
        assert_eq!(
            __faber_clif_v1_tensor_get(arena, handle, shape_list(arena, &[1])),
            0
        );
        assert_eq!(
            __faber_clif_v1_tensor_get(arena, handle, shape_list(arena, &[3])),
            0xffff
        );
    }
}

/// Checked narrowing reads a packed source in logical order, checks each exact cell against
/// the packed destination width, and publishes fresh packed backing only after every cell fits.
#[test]
fn packed_checked_narrowing_checks_every_cell_before_publishing() {
    let arena = arena();
    // u5 is `PACKED_KIND_BASE + 2 * 5 + 0`.
    const U5: i64 = 18 + 2 * 5;
    let fitting = unsafe {
        __faber_clif_v1_packed_tensor_from_flat(
            arena,
            list_new_from(arena, &[(TAG_INT, 0), (TAG_INT, 31)]),
            shape_list(arena, &[2]),
            6,
            0,
        )
    };
    // SAFETY: live arena; both handles name registered tensors.
    let narrowed = unsafe { __faber_clif_v1_tensor_narrow_checked(arena, fitting, U5) };
    assert_ne!(narrowed, 0);
    // SAFETY: live arena; packed linear reads of live handles.
    unsafe {
        assert_eq!(__faber_clif_v1_packed_tensor_index(arena, narrowed, 0), 0);
        assert_eq!(__faber_clif_v1_packed_tensor_index(arena, narrowed, 1), 31);
        // The source keeps its own backing and width.
        assert_eq!(__faber_clif_v1_packed_tensor_index(arena, fitting, 1), 31);
    }

    let overflow = unsafe {
        __faber_clif_v1_packed_tensor_from_flat(
            arena,
            list_new_from(arena, &[(TAG_INT, 31), (TAG_INT, 63)]),
            shape_list(arena, &[2]),
            6,
            0,
        )
    };
    // SAFETY: live arena; the handle names a registered tensor.
    assert_eq!(
        unsafe { __faber_clif_v1_tensor_narrow_checked(arena, overflow, U5) },
        0
    );
    // The recoverable message is the integer conversion failure.
    let message = unsafe { __faber_clif_v1_tensor_narrow_failure(arena) };
    assert_ne!(message, 0);
}

#[test]
fn packed_checked_narrowing_to_dense_checks_and_preserves_source() {
    let arena = arena();
    let make = |values: &[(i32, i64)], bits, signed| unsafe {
        __faber_clif_v1_packed_tensor_from_flat(
            arena,
            list_new_from(arena, values),
            shape_list(arena, &[values.len() as i64]),
            bits,
            signed,
        )
    };
    let source = make(&[(TAG_INT, 0), (TAG_INT, 63)], 6, 0);
    let result = unsafe { __faber_clif_v1_tensor_narrow_checked(arena, source, 4) };
    assert_ne!(result, 0);
    let tensor = unsafe { host(arena) }.get(result);
    assert_eq!(tensor.kind(), DenseKind::U8);
    assert_eq!(tensor.load_cell(1), 63);
    assert_eq!(
        unsafe { __faber_clif_v1_packed_tensor_index(arena, source, 1) },
        63
    );

    let signed = make(&[(TAG_INT, 15), (TAG_INT, -16)], 6, 1);
    let result = unsafe { __faber_clif_v1_tensor_narrow_checked(arena, signed, 2) };
    assert_ne!(result, 0);
    let tensor = unsafe { host(arena) }.get(result);
    assert_eq!(tensor.kind(), DenseKind::I32);
    assert_eq!(tensor.load_cell(1), -16);
    let count = unsafe { host(arena) }.entries.len();
    assert_eq!(
        unsafe { __faber_clif_v1_tensor_narrow_checked(arena, signed, 4) },
        0
    );
    assert_eq!(unsafe { host(arena) }.entries.len(), count);
    assert_ne!(unsafe { __faber_clif_v1_tensor_narrow_failure(arena) }, 0);
    assert_eq!(
        unsafe { __faber_clif_v1_packed_tensor_index(arena, signed, 1) },
        -16
    );
    let empty = make(&[], 6, 0);
    let result = unsafe { __faber_clif_v1_tensor_narrow_checked(arena, empty, 4) };
    assert_ne!(result, 0);
    assert_eq!(unsafe { host(arena) }.get(result).logical_len(), 0);
}

#[test]
fn unchecked_tensor_index_reads_and_writes_contiguous_and_transposed_views() {
    let mut arena_box = Box::new(Arena::new());
    let arena = std::ptr::from_mut(&mut *arena_box);

    // Contiguous round-trip across all eight dense kinds.
    let cases = [
        (
            0_i64,
            TAG_FLOAT,
            0.0_f64.to_bits() as i64,
            3.25_f64.to_bits() as i64,
            3.25_f64.to_bits() as i64,
        ),
        (
            1_i64,
            TAG_FLOAT,
            0.0_f64.to_bits() as i64,
            (-7.5_f64).to_bits() as i64,
            (-7.5_f64).to_bits() as i64,
        ),
        (2_i64, TAG_INT, 0, -42, -42),
        (3_i64, TAG_INT, 0, 123_456_789, 123_456_789),
        (4_i64, TAG_INT, 0, 200, 200),
        (5_i64, TAG_INT, 0, 90_000, 90_000),
        (6_i64, super::TAG_U64, 0, u64::MAX as i64, u64::MAX as i64),
        (7_i64, super::TAG_BOOL, 0, 1, 1),
    ];
    for (kind, fill_tag, fill_bits, write_bits, expected_bits) in cases {
        let shape = shape_list(arena, &[4]);
        let handle =
            unsafe { __faber_clif_v1_tensor_create(arena, fill_tag, fill_bits, shape, kind) };
        unsafe { super::__faber_clif_v1_tensor_set_index_unchecked(arena, handle, 2, write_bits) };
        let got = unsafe { super::__faber_clif_v1_tensor_index_unchecked(arena, handle, 2) };
        assert_eq!(got, expected_bits, "dense kind {kind}");
        let untouched = unsafe { super::__faber_clif_v1_tensor_index_unchecked(arena, handle, 1) };
        assert_eq!(untouched, fill_bits, "neighbor cell for dense kind {kind}");
    }

    // Transposed 2x3 -> 3x2 view preserves strided logical-to-physical addressing.
    let shape = shape_list(arena, &[2, 3]);
    let base = unsafe { __faber_clif_v1_tensor_create(arena, TAG_INT, 0, shape, 3) };
    for i in 0..6_i64 {
        unsafe { super::__faber_clif_v1_tensor_set_index_unchecked(arena, base, i, (i + 1) * 10) };
    }
    let transposed = unsafe { super::__faber_clif_v1_tensor_transpose(arena, base) };
    // Transposed shape is [3, 2]: logical row-major order is [10, 40, 20, 50, 30, 60].
    let observed: Vec<i64> = (0..6)
        .map(|i| unsafe { super::__faber_clif_v1_tensor_index_unchecked(arena, transposed, i) })
        .collect();
    assert_eq!(observed, vec![10, 40, 20, 50, 30, 60]);
    // Writing logical index 1 in the transposed view updates base (row 1, col 0) == flat index 3.
    unsafe { super::__faber_clif_v1_tensor_set_index_unchecked(arena, transposed, 1, 999) };
    assert_eq!(
        unsafe { super::__faber_clif_v1_tensor_index_unchecked(arena, base, 3) },
        999
    );
}

/// Parity check for the standalone `runtime/clif/src/tensor.rs` byte-decode path
/// (`__faber_clif_v1_tensor_from_bytes`), which reads cells through `cells_of`
/// and checks `count > image_len / width` (unlike the device bridge, which uses
/// `faber_rt_clif::list_bytes` and requires exact byte-length equality).
#[test]
fn standalone_tensor_from_bytes_parity_and_length_contract() {
    let arena = arena();
    let tag_b8 = crate::TAG_BITS;

    // Empty tensor decodes from empty bytes.
    let empty_handle = unsafe {
        __faber_clif_v1_tensor_from_bytes(
            arena,
            cell_list(arena, &[]),
            shape_list(arena, &[0, 4]),
            5, // U32
            0,
        )
    };
    assert_ne!(empty_handle, 0);
    assert_eq!(
        unsafe { __faber_clif_v1_tensor_length(arena, empty_handle) },
        0
    );

    // U32 LE & BE with nontrivial bit patterns (including high bit set).
    let u32_words: [u32; 3] = [0x0102_0304, 0xdead_beef, 0x8000_0001];
    let u32_le: Vec<(i32, i64)> = u32_words
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .map(|b| (tag_b8, i64::from(b)))
        .collect();
    let u32_be: Vec<(i32, i64)> = u32_words
        .iter()
        .flat_map(|w| w.to_be_bytes())
        .map(|b| (tag_b8, i64::from(b)))
        .collect();
    for (cells, flags) in [(u32_le, 0), (u32_be, 1)] {
        let handle = unsafe {
            __faber_clif_v1_tensor_from_bytes(
                arena,
                cell_list(arena, &cells),
                shape_list(arena, &[3]),
                5, // U32
                flags,
            )
        };
        assert_ne!(handle, 0);
        for (i, &expected) in u32_words.iter().enumerate() {
            let got = unsafe {
                __faber_clif_v1_tensor_get(arena, handle, shape_list(arena, &[i as i64]))
            };
            assert_eq!(got as u32, expected, "u32 flags={flags} index={i}");
        }
    }

    // F32 LE & BE with nontrivial bit patterns (-0.0, 1.5, -42.25, subnormal).
    let f32_vals: [f32; 4] = [-0.0, 1.5, -42.25, f32::from_bits(0x0000_0001)];
    let f32_le: Vec<(i32, i64)> = f32_vals
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .map(|b| (tag_b8, i64::from(b)))
        .collect();
    let f32_be: Vec<(i32, i64)> = f32_vals
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .map(|b| (tag_b8, i64::from(b)))
        .collect();
    for (cells, flags) in [(f32_le.clone(), 0), (f32_be, 1)] {
        let handle = unsafe {
            __faber_clif_v1_tensor_from_bytes(
                arena,
                cell_list(arena, &cells),
                shape_list(arena, &[4]),
                0, // F32
                flags,
            )
        };
        assert_ne!(handle, 0);
        for (i, &expected) in f32_vals.iter().enumerate() {
            let got_bits = unsafe {
                __faber_clif_v1_tensor_get(arena, handle, shape_list(arena, &[i as i64]))
            };
            let got_f32 = f64::from_bits(got_bits as u64) as f32;
            assert_eq!(
                got_f32.to_bits(),
                expected.to_bits(),
                "f32 flags={flags} index={i}"
            );
        }
    }

    // Short input returns zero handle (recoverable length failure).
    assert_eq!(
        unsafe {
            __faber_clif_v1_tensor_from_bytes(
                arena,
                cell_list(arena, &f32_le[..15]),
                shape_list(arena, &[4]),
                0, // F32
                0,
            )
        },
        0
    );

    // Distinct from the device bridge: standalone `tensor.rs` checks `count > image_len / width`,
    // so trailing bytes do not return 0 here.
    let mut long_bytes = f32_le;
    long_bytes.push((tag_b8, 0xaa));
    assert_ne!(
        unsafe {
            __faber_clif_v1_tensor_from_bytes(
                arena,
                cell_list(arena, &long_bytes),
                shape_list(arena, &[4]),
                0, // F32
                0,
            )
        },
        0
    );
}

#[test]
fn dense_tensor_to_bytes_matches_legacy_route_and_preserves_patterns() {
    let arena = arena();
    let tag_b8 = crate::TAG_BITS;
    let bytes_of = |list: *mut List| -> Vec<(i32, i64)> {
        unsafe { crate::list_ref(list) }.items.as_slice().to_vec()
    };

    // U32 nontrivial patterns in both byte orders.
    let u32_values = [0_u32, 1, 0x0102_0304, 0x8000_0000, 0xdead_beef, u32::MAX];
    let shape = shape_list(arena, &[2, 3]);
    let u32_tensor = unsafe { __faber_clif_v1_tensor_create(arena, TAG_INT, 0, shape, 5) };
    for (i, &value) in u32_values.iter().enumerate() {
        unsafe {
            super::__faber_clif_v1_tensor_set_index_unchecked(
                arena,
                u32_tensor,
                i as i64,
                i64::from(value),
            );
        }
    }
    for (big, flag) in [(false, 0), (true, 1)] {
        let direct = unsafe {
            crate::tensor_bytes::__faber_clif_v1_tensor_to_bytes(arena, u32_tensor, 4, flag)
        };
        let legacy_flat =
            unsafe { super::__faber_clif_v1_tensor_flatten(arena, u32_tensor, TAG_INT) };
        let legacy =
            unsafe { crate::__faber_clif_v1_list_encode_bytes(arena, legacy_flat, 4, flag) };
        assert_eq!(bytes_of(direct), bytes_of(legacy), "u32 big={big}");
        let expected: Vec<(i32, i64)> = u32_values
            .iter()
            .flat_map(|&v| {
                if big {
                    v.to_be_bytes()
                } else {
                    v.to_le_bytes()
                }
            })
            .map(|b| (tag_b8, i64::from(b)))
            .collect();
        assert_eq!(bytes_of(direct), expected, "u32 exact bytes big={big}");
    }

    // F32 signed zero, subnormal, infinities, quiet/negative/signaling NaN.
    let f32_values = [
        0.0_f32,
        -0.0_f32,
        1.5_f32,
        f32::from_bits(1),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_1234),
        f32::from_bits(0xffc0_0001),
        f32::from_bits(0x7f80_0001),
    ];
    let f32_shape = shape_list(arena, &[3, 3]);
    let f32_tensor = unsafe { __faber_clif_v1_tensor_create(arena, TAG_FLOAT, 0, f32_shape, 0) };
    for (i, &value) in f32_values.iter().enumerate() {
        let bits = f64::from(value).to_bits() as i64;
        unsafe {
            super::__faber_clif_v1_tensor_set_index_unchecked(arena, f32_tensor, i as i64, bits)
        };
    }
    for (big, flag) in [(false, 4), (true, 5)] {
        let direct = unsafe {
            crate::tensor_bytes::__faber_clif_v1_tensor_to_bytes(arena, f32_tensor, 4, flag)
        };
        let legacy_flat =
            unsafe { super::__faber_clif_v1_tensor_flatten(arena, f32_tensor, super::TAG_FLOAT32) };
        let legacy =
            unsafe { crate::__faber_clif_v1_list_encode_bytes(arena, legacy_flat, 4, flag) };
        assert_eq!(bytes_of(direct), bytes_of(legacy), "f32 big={big}");
    }

    // Empty shape and transposed non-contiguous view.
    let empty =
        unsafe { __faber_clif_v1_tensor_create(arena, TAG_INT, 0, shape_list(arena, &[0, 3]), 5) };
    assert!(
        bytes_of(unsafe {
            crate::tensor_bytes::__faber_clif_v1_tensor_to_bytes(arena, empty, 4, 0)
        })
        .is_empty()
    );

    let transposed = unsafe { super::__faber_clif_v1_tensor_transpose(arena, u32_tensor) };
    let direct_t =
        unsafe { crate::tensor_bytes::__faber_clif_v1_tensor_to_bytes(arena, transposed, 4, 0) };
    let legacy_t_flat =
        unsafe { super::__faber_clif_v1_tensor_flatten(arena, transposed, TAG_INT) };
    let legacy_t = unsafe { crate::__faber_clif_v1_list_encode_bytes(arena, legacy_t_flat, 4, 0) };
    assert_eq!(bytes_of(direct_t), bytes_of(legacy_t), "transposed u32");

    // Allocation budget: one exact-sized cell buffer plus the List header (2 allocations total).
    let before = unsafe { &*arena }.allocations();
    let encoded =
        unsafe { crate::tensor_bytes::__faber_clif_v1_tensor_to_bytes(arena, u32_tensor, 4, 0) };
    let after = unsafe { &*arena }.allocations();
    assert_eq!(bytes_of(encoded).len(), u32_values.len() * 4);
    assert_eq!(
        after - before,
        2,
        "only the exact cell buffer and list header allocate"
    );
}

#[test]
fn dense_tensor_to_packed_bytes_matches_legacy_and_allocates_exact() {
    let arena = arena();
    let bytes_of = |packed: *mut crate::PackedByteList| -> Vec<u8> {
        unsafe { crate::packed_byte_list::packed_bytes(packed) }.to_vec()
    };
    let cap_of =
        |packed: *mut crate::PackedByteList| -> usize { unsafe { (*packed).items.capacity } };
    let legacy_bytes = |list: *mut List| -> Vec<u8> {
        unsafe { crate::list_ref(list) }
            .items
            .as_slice()
            .iter()
            .map(|&(_, bits)| bits as u8)
            .collect()
    };

    // U32 nontrivial patterns in both byte orders.
    let u32_values = [0_u32, 1, 0x0102_0304, 0x8000_0000, 0xdead_beef, u32::MAX];
    let shape = shape_list(arena, &[2, 3]);
    let u32_tensor = unsafe { __faber_clif_v1_tensor_create(arena, TAG_INT, 0, shape, 5) };
    for (i, &value) in u32_values.iter().enumerate() {
        unsafe {
            super::__faber_clif_v1_tensor_set_index_unchecked(
                arena,
                u32_tensor,
                i as i64,
                i64::from(value),
            );
        }
    }
    for (big, flag) in [(false, 0), (true, 1)] {
        let packed = unsafe {
            crate::tensor_bytes::__faber_clif_v1_tensor_to_packed_bytes(arena, u32_tensor, 4, flag)
        };
        let legacy = unsafe {
            crate::tensor_bytes::__faber_clif_v1_tensor_to_bytes(arena, u32_tensor, 4, flag)
        };
        let expected: Vec<u8> = u32_values
            .iter()
            .flat_map(|&v| {
                if big {
                    v.to_be_bytes()
                } else {
                    v.to_le_bytes()
                }
            })
            .collect();
        assert_eq!(bytes_of(packed), expected, "u32 packed exact big={big}");
        assert_eq!(
            bytes_of(packed),
            legacy_bytes(legacy),
            "u32 packed parity big={big}"
        );
        assert_eq!(cap_of(packed), expected.len(), "u32 exact capacity");
    }

    // I32 including MIN, negatives, zero, and MAX in both byte orders.
    let i32_values = [i32::MIN, -0x0102_0304, -1, 0, 1, i32::MAX];
    let i32_tensor =
        unsafe { __faber_clif_v1_tensor_create(arena, TAG_INT, 0, shape_list(arena, &[2, 3]), 2) };
    for (i, &value) in i32_values.iter().enumerate() {
        unsafe {
            super::__faber_clif_v1_tensor_set_index_unchecked(
                arena,
                i32_tensor,
                i as i64,
                i64::from(value),
            );
        }
    }
    for (big, flag) in [(false, 0), (true, 1)] {
        let packed = unsafe {
            crate::tensor_bytes::__faber_clif_v1_tensor_to_packed_bytes(arena, i32_tensor, 4, flag)
        };
        let legacy = unsafe {
            crate::tensor_bytes::__faber_clif_v1_tensor_to_bytes(arena, i32_tensor, 4, flag)
        };
        let expected: Vec<u8> = i32_values
            .iter()
            .flat_map(|&v| {
                if big {
                    v.to_be_bytes()
                } else {
                    v.to_le_bytes()
                }
            })
            .collect();
        assert_eq!(bytes_of(packed), expected, "i32 packed exact big={big}");
        assert_eq!(
            bytes_of(packed),
            legacy_bytes(legacy),
            "i32 packed parity big={big}"
        );
        assert_eq!(cap_of(packed), expected.len(), "i32 exact capacity");
    }

    // F32 signed zero, subnormal, infinities, quiet/negative/signaling NaN.
    let f32_values = [
        0.0_f32,
        -0.0_f32,
        1.5_f32,
        f32::from_bits(1),
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::from_bits(0x7fc0_1234),
        f32::from_bits(0xffc0_0001),
        f32::from_bits(0x7f80_0001),
    ];
    let f32_tensor = unsafe {
        __faber_clif_v1_tensor_create(arena, TAG_FLOAT, 0, shape_list(arena, &[3, 3]), 0)
    };
    for (i, &value) in f32_values.iter().enumerate() {
        let bits = f64::from(value).to_bits() as i64;
        unsafe {
            super::__faber_clif_v1_tensor_set_index_unchecked(arena, f32_tensor, i as i64, bits)
        };
    }
    for (big, flag) in [(false, 4), (true, 5)] {
        let packed = unsafe {
            crate::tensor_bytes::__faber_clif_v1_tensor_to_packed_bytes(arena, f32_tensor, 4, flag)
        };
        let legacy = unsafe {
            crate::tensor_bytes::__faber_clif_v1_tensor_to_bytes(arena, f32_tensor, 4, flag)
        };
        assert_eq!(
            bytes_of(packed),
            legacy_bytes(legacy),
            "f32 packed parity big={big}"
        );
        assert_eq!(cap_of(packed), f32_values.len() * 4, "f32 exact capacity");
    }

    // Empty shape and transposed non-contiguous view.
    let empty =
        unsafe { __faber_clif_v1_tensor_create(arena, TAG_INT, 0, shape_list(arena, &[0, 3]), 5) };
    let empty_packed =
        unsafe { crate::tensor_bytes::__faber_clif_v1_tensor_to_packed_bytes(arena, empty, 4, 0) };
    assert!(bytes_of(empty_packed).is_empty());
    assert_eq!(cap_of(empty_packed), 0);

    let transposed = unsafe { super::__faber_clif_v1_tensor_transpose(arena, u32_tensor) };
    let packed_t = unsafe {
        crate::tensor_bytes::__faber_clif_v1_tensor_to_packed_bytes(arena, transposed, 4, 0)
    };
    let legacy_t =
        unsafe { crate::tensor_bytes::__faber_clif_v1_tensor_to_bytes(arena, transposed, 4, 0) };
    assert_eq!(
        bytes_of(packed_t),
        legacy_bytes(legacy_t),
        "transposed u32 packed parity"
    );

    // Allocation budget: one exact-sized 1 B/byte buffer plus the PackedByteList header.
    let before = unsafe { &*arena }.allocations();
    let encoded = unsafe {
        crate::tensor_bytes::__faber_clif_v1_tensor_to_packed_bytes(arena, u32_tensor, 4, 0)
    };
    let after = unsafe { &*arena }.allocations();
    assert_eq!(bytes_of(encoded).len(), u32_values.len() * 4);
    assert_eq!(cap_of(encoded), u32_values.len() * 4);
    assert_eq!(
        after - before,
        2,
        "only the exact packed byte buffer and header allocate"
    );

    let before_stats = unsafe { &*arena }.alloc_stats();
    let encoded_be = unsafe {
        crate::tensor_bytes::__faber_clif_v1_tensor_to_packed_bytes(arena, u32_tensor, 4, 1)
    };
    let delta = unsafe { &*arena }.alloc_stats().delta_since(before_stats);
    assert_eq!(bytes_of(encoded_be).len(), u32_values.len() * 4);
    assert_eq!(delta.buf_initial_bytes, u32_values.len() * 4);
    assert_eq!(delta.buf_growth_bytes, 0);
}
