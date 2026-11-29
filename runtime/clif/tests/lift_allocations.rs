//! The lift ABI allocates its result only: the operand cells are read in place,
//! so the heap allocation count does not follow the element count.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

use faber_rt_clif::{
    __faber_clif_v1_list_new, __faber_clif_v1_list_push, __faber_clif_v1_tensor_create,
    __faber_clif_v1_tensor_lift, Arena, List, run_program,
};

/// Cell tag of an integer carrier, as the tensor ABI declares it.
const TAG_INT: i32 = 0;
/// Cell tag of a binary64 carrier.
const TAG_FLOAT: i32 = 1;
/// Tensor tag the lift path reads a handle under.
const TAG_TENSOR: i32 = 19;
/// Kind code of a binary64 tensor.
const KIND_F64: i64 = 1;
/// The bound one lift call stays inside, whatever the element count.
const LIFT_ALLOCATION_BOUND: usize = 4;

/// A counting global allocator. The counter is a const-initialized thread-local
/// cell, so counting an allocation allocates nothing itself.
struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        // SAFETY: the caller upholds `System`'s contract for the same layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` came from this allocator's `alloc` with `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The allocations each measured lift call made.
static SMALL_ALLOCATIONS: AtomicUsize = AtomicUsize::new(usize::MAX);
static LARGE_ALLOCATIONS: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Heap allocations made on this thread while `run` executes.
fn allocations(run: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    run();
    ALLOCATIONS.with(Cell::get).saturating_sub(before)
}

/// A live shape list of one extent.
unsafe fn shape(arena: *const Arena, extent: i64) -> *mut List {
    // SAFETY: the arena is live for the callback.
    let list = __faber_clif_v1_list_new(arena);
    // SAFETY: a fresh list handle; the cell is an integer extent.
    unsafe { __faber_clif_v1_list_push(arena, list, TAG_INT, extent) };
    list
}

/// One filled binary64 tensor of `extent` cells.
unsafe fn tensor(arena: *const Arena, extent: i64) -> i64 {
    // SAFETY: the arena is live; the shape list is a fresh live handle.
    unsafe {
        __faber_clif_v1_tensor_create(
            arena,
            TAG_FLOAT,
            1.5_f64.to_bits() as i64,
            shape(arena, extent),
            KIND_F64,
        )
    }
}

/// Lift a small and a large tensor against a scalar, counting each call's heap
/// allocations. Both counts leave through the atomics; a panic must not cross
/// the C entry.
unsafe extern "C" fn measure_lifts(arena: *const c_void) -> i32 {
    let arena = arena.cast::<Arena>();
    // SAFETY: the root arena is live for the callback; both handles stay live.
    let (small, large, scalar) = unsafe {
        (
            tensor(arena, 4),
            tensor(arena, 4096),
            2.0_f64.to_bits() as i64,
        )
    };
    // Warm the registry's first buffers so the measured calls only see their own work.
    // SAFETY: live handles for the call.
    unsafe {
        __faber_clif_v1_tensor_lift(arena, 0, TAG_TENSOR, small, TAG_FLOAT, scalar, KIND_F64)
    };
    // SAFETY: live handles for the call.
    let small_count = allocations(|| unsafe {
        __faber_clif_v1_tensor_lift(arena, 0, TAG_TENSOR, small, TAG_FLOAT, scalar, KIND_F64);
    });
    // SAFETY: live handles for the call.
    let large_count = allocations(|| unsafe {
        __faber_clif_v1_tensor_lift(arena, 0, TAG_TENSOR, large, TAG_FLOAT, scalar, KIND_F64);
    });
    SMALL_ALLOCATIONS.store(small_count, Ordering::Relaxed);
    LARGE_ALLOCATIONS.store(large_count, Ordering::Relaxed);
    0
}

#[test]
fn lift_allocations_do_not_follow_the_element_count() {
    // SAFETY: the callback only uses the root arena during its invocation and
    // has the entry signature the runtime calls.
    let status = unsafe { run_program(Vec::new(), measure_lifts) };
    assert_eq!(status, 0);
    let small = SMALL_ALLOCATIONS.load(Ordering::Relaxed);
    let large = LARGE_ALLOCATIONS.load(Ordering::Relaxed);
    assert!(
        (1..=LIFT_ALLOCATION_BOUND).contains(&small),
        "a small lift made {small} heap allocations"
    );
    assert_eq!(
        small, large,
        "the heap allocation count follows the element count"
    );
}
