//! Behavior proofs for the host-tensor registry, collector and arithmetic.

use super::{
    __faber_clif_v1_tensor_create, __faber_clif_v1_tensor_duplicate, __faber_clif_v1_tensor_get,
    __faber_clif_v1_tensor_lift, __faber_clif_v1_tensor_matmul, __faber_clif_v1_tensor_mean,
    __faber_clif_v1_tensor_set, __faber_clif_v1_tensor_sum, DenseKind, TAG_FLOAT, TAG_INT,
    TAG_LIST, Tensor, TensorHost, host,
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
    let first = host.register(
        Tensor::filled(
            allocator(),
            DenseKind::F64,
            (TAG_FLOAT, f64::to_bits(0.0) as i64),
            collect(allocator(), [1]),
        )
        .unwrap(),
    );
    force_collection(&mut host);
    host.collect_if_due(&[]);
    assert!(host.live(first).is_none());
    let second = host.register(
        Tensor::filled(
            allocator(),
            DenseKind::F64,
            (TAG_FLOAT, f64::to_bits(0.0) as i64),
            collect(allocator(), [1]),
        )
        .unwrap(),
    );
    assert_ne!(first, second);
    assert!(host.live(second).is_some());
}

/// A root frame keeps its tensors across a collection; closing it lets the next
/// collection free them.
#[test]
fn root_frames_keep_tensors_across_collections() {
    let arena = arena();
    // SAFETY: the test arena is live for the whole test.
    let handle = unsafe { host(arena) }.register(
        Tensor::filled(
            allocator(),
            DenseKind::F64,
            (TAG_FLOAT, f64::to_bits(1.0) as i64),
            collect(allocator(), [1]),
        )
        .unwrap(),
    );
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
    let handle = unsafe { host(arena) }.register(
        Tensor::filled(
            allocator(),
            DenseKind::F64,
            (TAG_FLOAT, f64::to_bits(2.0) as i64),
            collect(allocator(), [1]),
        )
        .unwrap(),
    );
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

    let empty = f64_tensor(arena, 0.0, &[0]);
    // SAFETY: the empty tensor handle is live in this test's arena.
    assert!(unsafe { __faber_clif_v1_tensor_mean(arena, empty) }.is_nan());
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
    let pinned = host.register(make());
    assert!(host.pin(pinned));
    let mut plateau = 0;
    for round in 0..100 {
        let mut last = 0;
        for _ in 0..64 {
            last = host.register(make());
        }
        force_collection(host);
        host.collect_if_due(&[]);
        assert!(host.live(last).is_none());
        assert!(host.get(pinned).cells.iter().all(|&cell| cell == 7));
        if round == 2 {
            plateau = arena.allocations();
        } else if round > 2 {
            assert_eq!(arena.allocations(), plateau);
        }
    }
}

#[test]
fn decoded_tensor_series_borrow_existing_operand_storage() {
    let floats = super::Operand::Tensor {
        shape: collect(allocator(), [2]),
        floats: Some(vec![1.0, 2.0]),
        ints: None,
    };
    assert!(matches!(
        super::float_series(&floats, 2),
        std::borrow::Cow::Borrowed(_)
    ));
    let ints = super::Operand::Tensor {
        shape: collect(allocator(), [2]),
        floats: None,
        ints: Some(vec![1, 2]),
    };
    assert!(matches!(
        super::int_series(&ints, 2),
        std::borrow::Cow::Borrowed(_)
    ));
    let widened = super::float_series(&ints, 2);
    assert_eq!(widened[0].to_bits(), 1.0_f64.to_bits());
    assert_eq!(widened[1].to_bits(), 2.0_f64.to_bits());
}

#[test]
fn nested_lane_copies_keep_independent_collectible_buffers() {
    let arena = Arena::new();
    // SAFETY: the stationary arena outlives both handles and owns their host.
    let alloc = unsafe { RegionAllocator::new(&raw const arena) };
    let lanes = crate::arena_region::repeated(alloc, collect(alloc, [(TAG_INT, 7)]), 2);
    let tensor = Tensor {
        kind: DenseKind::F64,
        shape: collect(alloc, [2]),
        cells: crate::arena_region::RegionVec::new_in(alloc),
        lanes: Some(lanes),
    };
    let source = unsafe { host(&raw const arena) }.register(tensor);
    let copy = unsafe { __faber_clif_v1_tensor_duplicate(&raw const arena, source) };
    let host = unsafe { host(&raw const arena) };
    host.get_mut(copy).lanes.as_mut().unwrap()[0][0].1 = 99;
    assert_eq!(host.get(source).lanes.as_ref().unwrap()[0][0].1, 7);
    assert_eq!(host.get(copy).lanes.as_ref().unwrap()[0][0].1, 99);
    assert_eq!(host.get(copy).lanes.as_ref().unwrap()[1][0].1, 7);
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
        ("get", "error: tensor accipe invalid index\n"),
        ("set", "error: tensor ponde invalid index\n"),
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
    assert_eq!(cells.words[1] & !1, 0);
    assert_eq!(cells.words[3] & !1, 0);
    assert_eq!(cells.words[0] & 0x3f, 0b101_100);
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
                assert_eq!(cells.words[cells.layout.row_words - 1] & mask, 0);
                assert_eq!(cells.words[2 * cells.layout.row_words - 1] & mask, 0);
            }
        }
    }
}
