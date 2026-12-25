use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

struct CountingAllocator;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AllocationStats {
    pub(crate) count: usize,
    pub(crate) bytes: usize,
}

thread_local! {
    static ALLOCATION_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOCATION_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATION_COUNT.with(|count| count.set(count.get().saturating_add(1)));
        ALLOCATION_BYTES.with(|bytes| bytes.set(bytes.get().saturating_add(layout.size())));
        // SAFETY: forwards the requested layout directly to the system allocator.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: `ptr` was returned by `System.alloc` for `layout`.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

pub(crate) fn measure_allocations<R>(run: impl FnOnce() -> R) -> (R, AllocationStats) {
    let start_count = ALLOCATION_COUNT.with(Cell::get);
    let start_bytes = ALLOCATION_BYTES.with(Cell::get);
    let result = run();
    let end_count = ALLOCATION_COUNT.with(Cell::get);
    let end_bytes = ALLOCATION_BYTES.with(Cell::get);
    (
        result,
        AllocationStats {
            count: end_count.saturating_sub(start_count),
            bytes: end_bytes.saturating_sub(start_bytes),
        },
    )
}
