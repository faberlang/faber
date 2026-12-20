//! Recyclable tensor storage within the root arena.
//!
//! Blocks come from the root bump chunks. Collection drops vectors normally,
//! returning their blocks to size-class free lists instead of retaining dead
//! payloads until exit. No per-object system allocation or ambient selector is
//! involved. Chunk ownership stays with the root; the host is destroyed before
//! those chunks, so allocator capabilities remain valid throughout drop glue.

use allocator_api2::alloc::{AllocError, Allocator};
use allocator_api2::vec::Vec;
use std::alloc::Layout;
use std::cell::UnsafeCell;
use std::ptr::NonNull;

use crate::Arena;

const CLASSES: usize = usize::BITS as usize;

pub(crate) struct Region {
    free: UnsafeCell<[*mut u8; CLASSES]>,
}

impl Region {
    pub(crate) fn new() -> Self {
        Self {
            free: UnsafeCell::new([std::ptr::null_mut(); CLASSES]),
        }
    }
}

/// An explicit capability for a run's recyclable tensor region.
///
/// Like the runtime's other raw arena capabilities, it must not outlive or move
/// its root owner. It is neither Send nor Sync; the host is single-threaded.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RegionAllocator(*const Arena);

impl RegionAllocator {
    /// # Safety
    ///
    /// `arena` must stay at its address until all allocations and capabilities
    /// are destroyed, including vectors owned by the arena's tensor host.
    pub(crate) unsafe fn new(arena: *const Arena) -> Self {
        Self(arena)
    }
}

pub(crate) fn block_size(layout: Layout) -> Result<usize, AllocError> {
    layout
        .size()
        .max(layout.align())
        .max(size_of::<*mut u8>())
        .checked_next_power_of_two()
        .ok_or(AllocError)
}

// SAFETY: blocks are disjoint root bump allocations aligned to their size
// class. A deallocated block is not reused until its owner releases it, and
// every clone reaches the same run-owned free lists. The constructor requires
// the root to remain live and stationary for every capability and allocation.
unsafe impl Allocator for RegionAllocator {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        let size = block_size(layout)?;
        let class = size.trailing_zeros() as usize;
        // SAFETY: the constructor's lifetime contract; runtime is single-threaded.
        let arena = unsafe { &*self.0 };
        let head = unsafe { &mut (*arena.tensor_region.free.get())[class] };
        let block = if head.is_null() {
            // Root-owned recyclable tensor storage must always allocate in root
            // chunks even when a child arena is currently active.
            arena.alloc_raw_root(size, size)
        } else {
            let block = *head;
            // SAFETY: freed blocks hold their next pointer and are pointer-aligned.
            #[allow(clippy::cast_ptr_alignment)]
            // size-class alignment is at least pointer alignment
            let next = unsafe { block.cast::<*mut u8>().read() };
            *head = next;
            block
        };
        Ok(NonNull::slice_from_raw_parts(
            NonNull::new(block).ok_or(AllocError)?,
            layout.size(),
        ))
    }

    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        let size = block_size(layout).expect("previously allocated region layout");
        let class = size.trailing_zeros() as usize;
        // SAFETY: the allocator contract transfers this live block exclusively
        // back to its originating region; all owners have finished dropping it.
        unsafe {
            let head = &mut (*(*self.0).tensor_region.free.get())[class];
            #[allow(clippy::cast_ptr_alignment)] // same aligned block returned by allocate
            ptr.as_ptr().cast::<*mut u8>().write(*head);
            *head = ptr.as_ptr();
        }
    }
}

pub(crate) type RegionVec<T> = Vec<T, RegionAllocator>;

/// Collect copyable cells without a per-cell capacity check. The size hint is
/// only a reservation: short and underestimated iterators remain valid.
pub(crate) fn collect<T: Copy>(
    alloc: RegionAllocator,
    items: impl IntoIterator<Item = T>,
) -> RegionVec<T> {
    let mut iter = items.into_iter();
    let mut out = Vec::with_capacity_in(iter.size_hint().0, alloc);
    let mut initialized = 0;
    for (slot, value) in out.spare_capacity_mut().iter_mut().zip(&mut iter) {
        slot.write(value);
        initialized += 1;
    }
    // SAFETY: exactly this prefix was initialized above. Copy values have no
    // destructor obligation if the iterator panics during construction.
    unsafe { out.set_len(initialized) };
    out.extend(iter);
    out
}

/// Construct a known cell extent directly, without iterator-exhaustion or
/// capacity checks in the hot loop. Copy cells need no partial-drop guard.
pub(crate) fn from_fn<T: Copy>(
    alloc: RegionAllocator,
    count: usize,
    mut element: impl FnMut(usize) -> T,
) -> RegionVec<T> {
    let mut out = Vec::with_capacity_in(count, alloc);
    for (index, slot) in out.spare_capacity_mut()[..count].iter_mut().enumerate() {
        slot.write(element(index));
    }
    // SAFETY: all count cells were initialized by the bounded loop above.
    unsafe { out.set_len(count) };
    out
}

/// Append cells with the same bulk-copy cost as a system Vec's slice extension.
pub(crate) fn append_copy<T: Copy>(out: &mut RegionVec<T>, values: &[T]) {
    out.reserve(values.len());
    let length = out.len();
    // SAFETY: reserve covers the new tail, the live source cannot alias the
    // exclusively borrowed vector, and all newly included cells are initialized.
    unsafe {
        std::ptr::copy_nonoverlapping(values.as_ptr(), out.as_mut_ptr().add(length), values.len());
        out.set_len(length + values.len());
    }
}

/// Clone copyable buffers with a bulk copy, not a generic per-element clone.
pub(crate) fn clone_copy<T: Copy>(values: &RegionVec<T>) -> RegionVec<T> {
    let mut out = Vec::with_capacity_in(values.len(), *values.allocator());
    append_copy(&mut out, values);
    out
}

pub(crate) fn repeated<T: Clone>(alloc: RegionAllocator, value: T, count: usize) -> RegionVec<T> {
    allocator_api2::vec::from_elem_in(value, count, alloc)
}

#[cfg(test)]
#[path = "arena_region_test.rs"]
mod tests;
