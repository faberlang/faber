//! Region ownership and reuse proofs, including over-aligned and drop-owning values.

use super::{RegionAllocator, RegionVec};
use crate::Arena;
use allocator_api2::alloc::Allocator;
use std::alloc::Layout;
use std::cell::Cell;

#[test]
fn freed_blocks_are_reused_with_size_class_alignment() {
    let arena = Arena::new();
    // SAFETY: arena remains stationary and outlives allocator and blocks.
    let alloc = unsafe { RegionAllocator::new(&raw const arena) };
    for align in [1, 8, 16, 64, 4096] {
        let layout = Layout::from_size_align(align + 3, align).unwrap();
        let first = alloc.allocate(layout).unwrap().cast::<u8>();
        assert_eq!(first.as_ptr() as usize % align, 0);
        // SAFETY: return exactly this allocator's live allocation and layout.
        unsafe { alloc.deallocate(first, layout) };
        let calls = arena.allocations();
        let second = alloc.allocate(layout).unwrap().cast::<u8>();
        assert_eq!(first, second);
        assert_eq!(arena.allocations(), calls);
        unsafe { alloc.deallocate(second, layout) };
    }
}

#[test]
fn vector_drop_destroys_elements_before_recycling_storage() {
    struct Probe<'a>(&'a Cell<usize>);
    impl Drop for Probe<'_> {
        fn drop(&mut self) {
            self.0.set(self.0.get() + 1);
        }
    }
    let arena = Arena::new();
    let drops = Cell::new(0);
    // SAFETY: arena outlives all vectors in this test.
    let alloc = unsafe { RegionAllocator::new(&raw const arena) };
    let mut values = RegionVec::with_capacity_in(4, alloc);
    for _ in 0..4 {
        values.push(Probe(&drops));
    }
    let address = values.as_ptr();
    drop(values);
    assert_eq!(drops.get(), 4);
    let mut replacement = RegionVec::with_capacity_in(4, alloc);
    replacement.push(Probe(&drops));
    assert_eq!(address, replacement.as_ptr());
    drop(replacement);
    assert_eq!(drops.get(), 5);
}

#[test]
fn live_vectors_never_alias_recycled_blocks() {
    let arena = Arena::new();
    // SAFETY: arena outlives the vectors.
    let alloc = unsafe { RegionAllocator::new(&raw const arena) };
    let mut live = RegionVec::with_capacity_in(32, alloc);
    live.resize(32, 7_u64);
    for _ in 0..100 {
        let mut scratch = RegionVec::with_capacity_in(32, alloc);
        scratch.resize(32, 9_u64);
        assert_ne!(live.as_ptr(), scratch.as_ptr());
        assert!(live.iter().all(|&value| value == 7));
    }
}

#[test]
fn collection_handles_non_exact_size_hints_and_bulk_appends() {
    let arena = Arena::new();
    // SAFETY: arena outlives the vectors.
    let alloc = unsafe { RegionAllocator::new(&raw const arena) };
    let values = super::collect(alloc, (0..100_u64).filter(|value| value % 2 == 0));
    assert_eq!(values.len(), 50);
    assert_eq!(values[49], 98);
    let generated = super::from_fn(alloc, 50, |index| u64::try_from(index * 2).unwrap());
    assert_eq!(generated, values);
    let cloned = super::clone_copy(&values);
    assert_eq!(cloned, values);
    assert_ne!(cloned.as_ptr(), values.as_ptr());
    assert!(super::from_fn(alloc, 0, |_| 1_u64).is_empty());
    let mut appended = RegionVec::new_in(alloc);
    super::append_copy(&mut appended, &values);
    super::append_copy(&mut appended, &[]);
    super::append_copy(&mut appended, &values);
    assert_eq!(appended.len(), 100);
    assert_eq!(&appended[..50], values.as_slice());
    assert_eq!(&appended[50..], values.as_slice());
}
