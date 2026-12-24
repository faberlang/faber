//! Platform-independent primitives for runtime arena storage.

use core::cell::UnsafeCell;

pub mod chunk;

/// Size-class free lists backed by blocks owned by an enclosing arena.
pub struct Region {
    free: UnsafeCell<[*mut u8; usize::BITS as usize]>,
}

impl Region {
    /// Create an empty region. The region does not own its blocks.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            free: UnsafeCell::new([core::ptr::null_mut(); usize::BITS as usize]),
        }
    }

    /// Pop a block from a size class, or return null if it is empty.
    ///
    /// # Safety
    /// Access must be single-threaded, and all stored blocks must remain live.
    pub unsafe fn take(&self, class: usize) -> *mut u8 {
        let head = unsafe { &mut (*self.free.get())[class] };
        let block = *head;
        if !block.is_null() {
            *head = unsafe { block.cast::<*mut u8>().read() };
        }
        block
    }

    /// Return a block to a size class.
    ///
    /// # Safety
    /// The block must be exclusively owned, pointer-aligned, and large enough
    /// for a pointer; it must remain live until removed or the region is dropped.
    /// Access must be single-threaded and each block returned only once.
    pub unsafe fn put(&self, class: usize, block: *mut u8) {
        let head = unsafe { &mut (*self.free.get())[class] };
        unsafe { block.cast::<*mut u8>().write(*head) };
        *head = block;
    }
}

impl Default for Region {
    fn default() -> Self {
        Self::new()
    }
}

/// Return the aligned address and new used length if the request fits.
pub fn bump_extent(
    base: usize,
    used: usize,
    capacity: usize,
    size: usize,
    align: usize,
) -> Option<(usize, usize)> {
    let aligned = base.checked_add(used)?.checked_next_multiple_of(align)?;
    let end = aligned.checked_add(size)?;
    if end > base.checked_add(capacity)? {
        return None;
    }
    Some((aligned, end.checked_sub(base)?))
}

/// Power-of-two region block large enough for payload, alignment and free-list link.
pub fn region_block_size(size: usize, align: usize, pointer_size: usize) -> Option<usize> {
    size.max(align)
        .max(pointer_size)
        .checked_next_power_of_two()
}

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;
