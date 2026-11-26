//! 4 KiB page-aligned buffer (`p1`–`p32` / `paginae<magnitudo N>`) runtime values and conversions.
//!
//! Each live `pN` value is an arena-registered `Pages` handle owning a
//! 4096-byte aligned heap buffer of `4096 * N` bytes (`32 * N` `w32` blocks =
//! `1024 * N` `b32` words). Failable conversions (`list<w32>`, `list<b32>`,
//! `list<b8>`) record status in `PARSE_STATUS` (`0` on success, `1` on
//! length mismatch) and return null on failure so the caller's
//! recovery/trap/handler edge decides the outcome.

use super::{
    List, PARSE_STATUS, TAG_BITS, TAG_WORDS, exit_trap, list_new_from, list_ref,
    words::{alloc_words, words_ref},
};
use crate::arena::Arena;
use radix_runtime_contract::trap::TrapKind;
use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::sync::atomic::Ordering;

const PAGE_BYTES: usize = 4096;
const TAG_B32: i32 = TAG_BITS + 2;
const TAG_B8: i32 = TAG_BITS;

/// Arena-registered handle owning a 4096-byte aligned buffer (`1 <= count <= 32`).
pub(crate) struct Pages {
    pub(crate) count: u8,
    pub(crate) ptr: *mut u8,
    pub(crate) byte_len: usize,
}

impl Drop for Pages {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.byte_len > 0 {
            if let Ok(layout) = Layout::from_size_align(self.byte_len, PAGE_BYTES) {
                // SAFETY: `self.ptr` was allocated with `layout` in `alloc_pages`.
                unsafe { dealloc(self.ptr, layout) };
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

impl Pages {
    fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` is non-null and valid for `self.byte_len` bytes.
        unsafe { std::slice::from_raw_parts(self.ptr, self.byte_len) }
    }

    fn as_u32_slice(&self) -> &[u32] {
        // SAFETY: `self.ptr` is 4096-byte aligned (divisible by 4) and `byte_len` is a multiple of 4.
        unsafe { std::slice::from_raw_parts(self.ptr.cast::<u32>(), self.byte_len / 4) }
    }
}

fn validate_count(count: i64) -> u8 {
    if !(1..=32).contains(&count) {
        exit_trap("pages count out of 1..=32 range", TrapKind::ProgramLogic);
    }
    count as u8
}

fn alloc_pages(arena: *const Arena, count: u8) -> (*mut u8, *mut u32) {
    let byte_len = usize::from(count) * PAGE_BYTES;
    let layout = Layout::from_size_align(byte_len, PAGE_BYTES)
        .unwrap_or_else(|_| exit_trap("invalid pages layout", TrapKind::ProgramLogic));
    // SAFETY: `byte_len` is non-zero (`1 <= count <= 32`) and `PAGE_BYTES` is a power of two.
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        handle_alloc_error(layout);
    }
    let handle = unsafe { &*arena }.put_drop(Pages {
        count,
        ptr,
        byte_len,
    });
    (handle.cast::<u8>(), ptr.cast::<u32>())
}

unsafe fn pages_ref<'a>(ptr: *const u8) -> &'a Pages {
    unsafe { &*ptr.cast::<Pages>() }
}

/// Zero-initialized `pN` buffer (4096-byte aligned).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_zero(arena: *const Arena, count: i64) -> *mut u8 {
    let count = validate_count(count);
    alloc_pages(arena, count).0
}

/// Clone `pN` into a fresh 4096-byte aligned buffer (`pN ↦ pN`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_clone(arena: *const Arena, pages: *const u8) -> *mut u8 {
    let src = unsafe { pages_ref(pages) };
    let (handle, dst_words) = alloc_pages(arena, src.count);
    // SAFETY: `src.ptr` and `dst_words` are disjoint valid buffers of `src.byte_len` bytes.
    unsafe {
        std::ptr::copy_nonoverlapping(src.ptr, dst_words.cast::<u8>(), src.byte_len);
    }
    handle
}

/// Whole-buffer byte equality for `pN`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_eq(
    _arena: *const Arena,
    left: *const u8,
    right: *const u8,
) -> i8 {
    let a = unsafe { pages_ref(left) };
    let b = unsafe { pages_ref(right) };
    i8::from(a.count == b.count && a.as_bytes() == b.as_bytes())
}

/// Word-wise bitwise operation (`0` = and, `1` = or, `2` = xor, `3` = not).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_bitop(
    arena: *const Arena,
    op: i32,
    left: *const u8,
    right: *const u8,
) -> *mut u8 {
    let a = unsafe { pages_ref(left) };
    let a_words = a.as_u32_slice();
    let (handle, dst_ptr) = alloc_pages(arena, a.count);
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, a_words.len()) };
    match op {
        0 => {
            let b_words = unsafe { pages_ref(right) }.as_u32_slice();
            for ((d, &l), &r) in dst.iter_mut().zip(a_words).zip(b_words) {
                *d = l & r;
            }
        }
        1 => {
            let b_words = unsafe { pages_ref(right) }.as_u32_slice();
            for ((d, &l), &r) in dst.iter_mut().zip(a_words).zip(b_words) {
                *d = l | r;
            }
        }
        2 => {
            let b_words = unsafe { pages_ref(right) }.as_u32_slice();
            for ((d, &l), &r) in dst.iter_mut().zip(a_words).zip(b_words) {
                *d = l ^ r;
            }
        }
        3 => {
            for (d, &l) in dst.iter_mut().zip(a_words) {
                *d = !l;
            }
        }
        _ => exit_trap("invalid pages bitop code", TrapKind::ProgramLogic),
    }
    handle
}

/// Read `w32` block `index` (`0 <= index < 32 * N`), trapping if out of bounds.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_get(
    arena: *const Arena,
    pages: *const u8,
    index: i64,
) -> *mut u8 {
    let p = unsafe { pages_ref(pages) };
    let block_count = i64::from(p.count) * 32;
    if index < 0 || index >= block_count {
        exit_trap("pages block index out of bounds", TrapKind::ProgramLogic);
    }
    let start = (index as usize) * 32;
    let words = &p.as_u32_slice()[start..start + 32];
    let mut out = [0u32; 32];
    out.copy_from_slice(words);
    alloc_words(arena, 32, out)
}

/// Convert `pN` to `list<w32>` / `list<w32, size 32 * N>`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_to_w32_list(
    arena: *const Arena,
    pages: *const u8,
) -> *mut List {
    let p = unsafe { pages_ref(pages) };
    let words = p.as_u32_slice();
    let block_count = usize::from(p.count) * 32;
    let mut items = Vec::with_capacity(block_count);
    for &block in words.as_chunks::<32>().0 {
        let handle = alloc_words(arena, 32, block);
        items.push((TAG_WORDS, handle as usize as i64));
    }
    list_new_from(arena, &items)
}

/// Convert `list<w32>` / `list<w32, size 32 * N>` to `pN`; sets `PARSE_STATUS` to 1 on length mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_from_w32_list(
    arena: *const Arena,
    list: *const List,
    count: i64,
) -> *mut u8 {
    let count_u8 = validate_count(count);
    let expected_blocks = usize::from(count_u8) * 32;
    let items = unsafe { list_ref(list) }.items.as_slice();
    if items.len() != expected_blocks {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let (handle, dst_ptr) = alloc_pages(arena, count_u8);
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, expected_blocks * 32) };
    for (dst_chunk, &(_, raw_w)) in dst.as_chunks_mut::<32>().0.iter_mut().zip(items.iter()) {
        let w = unsafe { words_ref(raw_w as usize as *const u8) };
        dst_chunk.copy_from_slice(&w.words);
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    handle
}

/// Convert `pN` to `list<b32>` / `list<b32, size 1024 * N>`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_to_b32_list(
    arena: *const Arena,
    pages: *const u8,
) -> *mut List {
    let p = unsafe { pages_ref(pages) };
    let items: Vec<(i32, i64)> = p
        .as_u32_slice()
        .iter()
        .map(|&word| (TAG_B32, i64::from(word)))
        .collect();
    list_new_from(arena, &items)
}

/// Convert `list<b32>` / `list<b32, size 1024 * N>` to `pN`; sets `PARSE_STATUS` to 1 on length mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_from_b32_list(
    arena: *const Arena,
    list: *const List,
    count: i64,
) -> *mut u8 {
    let count_u8 = validate_count(count);
    let expected_words = usize::from(count_u8) * 1024;
    let items = unsafe { list_ref(list) }.items.as_slice();
    if items.len() != expected_words {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let (handle, dst_ptr) = alloc_pages(arena, count_u8);
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, expected_words) };
    for (dst_word, &(_, bits)) in dst.iter_mut().zip(items.iter()) {
        *dst_word = (bits as u64) as u32;
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    handle
}

/// Convert `pN` to `list<b8>` / `list<b8, size 4096 * N>` in little- or big-endian byte order per word.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_to_b8_list(
    arena: *const Arena,
    pages: *const u8,
    big_endian: i8,
) -> *mut List {
    let p = unsafe { pages_ref(pages) };
    let mut items = Vec::with_capacity(p.byte_len);
    for &word in p.as_u32_slice() {
        let bytes = if big_endian != 0 {
            word.to_be_bytes()
        } else {
            word.to_le_bytes()
        };
        for byte in bytes {
            items.push((TAG_B8, i64::from(byte)));
        }
    }
    list_new_from(arena, &items)
}

/// Convert `list<b8>` / `list<b8, size 4096 * N>` to `pN`; sets `PARSE_STATUS` to 1 on length mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_from_b8_list(
    arena: *const Arena,
    list: *const List,
    count: i64,
    big_endian: i8,
) -> *mut u8 {
    let count_u8 = validate_count(count);
    let expected_bytes = usize::from(count_u8) * PAGE_BYTES;
    let items = unsafe { list_ref(list) }.items.as_slice();
    if items.len() != expected_bytes {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let (handle, dst_ptr) = alloc_pages(arena, count_u8);
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, expected_bytes / 4) };
    for (dst_word, chunk) in dst.iter_mut().zip(items.as_chunks::<4>().0) {
        let bytes = [
            (chunk[0].1 as u64) as u8,
            (chunk[1].1 as u64) as u8,
            (chunk[2].1 as u64) as u8,
            (chunk[3].1 as u64) as u8,
        ];
        *dst_word = if big_endian != 0 {
            u32::from_be_bytes(bytes)
        } else {
            u32::from_le_bytes(bytes)
        };
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    handle
}
