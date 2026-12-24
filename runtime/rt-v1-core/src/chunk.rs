//! Platform-independent arena chunk lifecycle.

use std::alloc::{Layout, alloc, dealloc};

pub struct Chunk {
    pub previous: *mut Chunk,
    pub next: *mut Chunk,
    pub capacity: usize,
    pub used: usize,
}

/// Chunk alignment.
pub const CHUNK_ALIGN: usize = 16;
/// Initial chunk capacity.
pub const CHUNK_DATA: usize = 1 << 16;
/// Geometric chunk growth ceiling.
pub const CHUNK_DATA_MAX: usize = 4 << 20;
/// Aligned chunk header size.
pub const HEADER: usize = size_of::<Chunk>().next_multiple_of(CHUNK_ALIGN);

/// Allocation layout for a chunk.
pub fn chunk_layout(capacity: usize) -> Option<Layout> {
    Layout::from_size_align(HEADER.checked_add(capacity)?, CHUNK_ALIGN).ok()
}

/// Allocate from a chunk chain.
///
/// # Safety
/// The chain must be exclusively accessed and contain valid chunk allocations.
pub unsafe fn allocate(current: &mut *mut Chunk, size: usize, align: usize) -> Option<*mut u8> {
    let current_chunk = *current;
    if let Some(found) = unsafe { bump(current_chunk, size, align) } {
        return Some(found);
    }
    // Walk any pre-warmed chunks sitting ahead of `current` (all have `used == 0`).
    let mut tail = current_chunk;
    let mut next = unsafe { current_chunk.as_ref() }.map_or(std::ptr::null_mut(), |c| c.next);
    while let Some(candidate) = unsafe { next.as_mut() } {
        if let Some(found) = unsafe { bump(next, size, align) } {
            *current = next;
            return Some(found);
        }
        tail = next;
        next = candidate.next;
    }
    let wanted = size.checked_add(align)?;
    let base_capacity = unsafe { tail.as_ref() }.map_or(CHUNK_DATA, |chunk| {
        chunk
            .capacity
            .saturating_mul(2)
            .clamp(CHUNK_DATA, CHUNK_DATA_MAX)
    });
    let capacity = base_capacity.max(wanted);
    let layout = chunk_layout(capacity)?;
    // SAFETY: `layout` has non-zero size. The cast is aligned: the
    // allocation is `CHUNK_ALIGN`, above `align_of::<Chunk>()`.
    #[allow(clippy::cast_ptr_alignment)]
    let chunk = unsafe { alloc(layout) }.cast::<Chunk>();
    if chunk.is_null() {
        return None;
    }
    // SAFETY: `chunk` addresses one fresh `HEADER + capacity` layout.
    unsafe {
        (*chunk).previous = tail;
        (*chunk).next = std::ptr::null_mut();
        (*chunk).capacity = capacity;
        (*chunk).used = 0;
        if let Some(prev) = tail.as_mut() {
            prev.next = chunk;
        }
        *current = chunk;
    }
    // The fresh chunk always serves the request: its base is chunk
    // aligned and its data capacity covers `size + align` of padding.
    unsafe { bump(chunk, size, align) }
}

/// Rewind the chain and release chunks exceeding the retained capacity.
///
/// # Safety
/// The chain must be exclusively accessed and contain valid chunk allocations.
pub unsafe fn reset_and_trim_chunks(current: &mut *mut Chunk, warm_cap_bytes: usize) -> usize {
    // SAFETY: exclusive ownership during child reset.
    let mut cursor = *current;
    if cursor.is_null() {
        return 0;
    }
    while let Some(found) = unsafe { cursor.as_ref() } {
        if found.previous.is_null() {
            break;
        }
        cursor = found.previous;
    }
    let mut first_kept: *mut Chunk = std::ptr::null_mut();
    let mut last_kept: *mut Chunk = std::ptr::null_mut();
    let mut retained = 0_usize;
    let mut freed = 0_usize;
    let mut keeping = true;
    while let Some(found) = unsafe { cursor.as_mut() } {
        let next = found.next;
        if keeping {
            if let Some(new_total) = retained.checked_add(found.capacity)
                && new_total <= warm_cap_bytes
            {
                found.used = 0;
                retained = new_total;
                if first_kept.is_null() {
                    first_kept = cursor;
                }
                last_kept = cursor;
                cursor = next;
                continue;
            }
            keeping = false;
        }
        let capacity = found.capacity;
        unsafe {
            dealloc(
                cursor.cast(),
                Layout::from_size_align_unchecked(HEADER + capacity, CHUNK_ALIGN),
            );
        }
        freed += 1;
        cursor = next;
    }
    if let Some(last) = unsafe { last_kept.as_mut() } {
        last.next = std::ptr::null_mut();
    }
    *current = first_kept;
    freed
}

/// Release the entire chunk chain.
///
/// # Safety
/// The chain must be exclusively owned and contain valid chunk allocations.
pub unsafe fn release(current: *mut Chunk) {
    if let Some(found) = unsafe { current.as_mut() } {
        let mut next = found.next;
        while let Some(next_chunk) = unsafe { next.as_mut() } {
            let after = next_chunk.next;
            let capacity = next_chunk.capacity;
            unsafe {
                dealloc(
                    next.cast(),
                    Layout::from_size_align_unchecked(HEADER + capacity, CHUNK_ALIGN),
                );
            };
            next = after;
        }
    }
    let mut chunk = current;
    while let Some(found) = unsafe { chunk.as_mut() } {
        let previous = found.previous;
        let capacity = found.capacity;
        unsafe {
            dealloc(
                chunk.cast(),
                Layout::from_size_align_unchecked(HEADER + capacity, CHUNK_ALIGN),
            );
        };
        chunk = previous;
    }
}

unsafe fn bump(chunk: *mut Chunk, size: usize, align: usize) -> Option<*mut u8> {
    let found = (unsafe { chunk.as_mut() })?;
    let base = chunk as usize + HEADER;
    let (aligned, used) = crate::bump_extent(base, found.used, found.capacity, size, align)?;
    found.used = used;
    Some(aligned as *mut u8)
}
