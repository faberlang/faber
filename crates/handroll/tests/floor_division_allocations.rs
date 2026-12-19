//! Floor division uses caller-consumed stack scratch without heap allocation.

use handroll::wide_limbs::with_floor_division;
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;

struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|count| count.set(count.get() + 1));
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: Counting = Counting;

#[test]
fn floor_division_scratch_does_not_allocate() {
    let numerator = [0xdead_beef_cafe_babe; 1024];
    let denominator = [13, 1];
    for bits in [256, 512, 65535] {
        for remainder in [false, true] {
            let before = ALLOCATIONS.with(Cell::get);
            let result = with_floor_division(
                black_box(&numerator),
                bits,
                false,
                black_box(&denominator),
                128,
                false,
                65,
                remainder,
                |words, negative| {
                    black_box((words, negative));
                },
            );
            let after = ALLOCATIONS.with(Cell::get);
            assert!(result.is_some());
            assert_eq!(after, before);
        }
    }
}
