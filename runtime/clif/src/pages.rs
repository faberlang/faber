//! 4 KiB page-aligned buffer (`p1`–`p32` / `pages[N]`) runtime values and conversions.
//!
//! Each live `pages[N]` value is an arena-registered `Pages` handle owning a
//! 4096-byte aligned heap buffer of `4096 * N` bytes (`1 <= N <= 65535`,
//! `32 * N` `w32` = `bits[1024]` blocks = `1024 * N` `b32` words). Failable
//! conversions (`list<w32>`, `list<b32>`, `list<b8>`) record status in
//! `PARSE_STATUS` (`0` on success, `1` on length mismatch) and return null on
//! failure so the caller's recovery/trap/handler edge decides the outcome.

use super::{List, PARSE_STATUS, TAG_BITS, TAG_WIDE_BITS, exit_trap, list_new_from, list_ref};
use crate::arena::Arena;
use crate::list::{__faber_clif_v1_list_new_wide, __faber_clif_v1_list_push_wide};
use crate::wide_limbs::{read_wide_bits_limbs, wide_slot_words, write_wide_bits_slot};
use radix_runtime_contract::trap::TrapKind;
use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::sync::atomic::Ordering;

const PAGE_BYTES: usize = 4096;
const MAX_PAGES_COUNT: i64 = 65535;
const W32_BITS: u16 = 1024;
const TAG_B32: i32 = TAG_BITS + 2;
const TAG_B8: i32 = TAG_BITS;

/// Arena-registered handle owning a 4096-byte aligned buffer (`1 <= count <= 65535`).
pub(crate) struct Pages {
    pub(crate) count: u32,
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

fn validate_count(count: i64) -> u32 {
    if !(1..=MAX_PAGES_COUNT).contains(&count) {
        exit_trap("pages count out of 1..=65535 range", TrapKind::ProgramLogic);
    }
    count as u32
}

fn alloc_pages(arena: *const Arena, count: u32) -> (*mut u8, *mut u32) {
    let byte_len = (count as usize) * PAGE_BYTES;
    let layout = Layout::from_size_align(byte_len, PAGE_BYTES)
        .unwrap_or_else(|_| exit_trap("invalid pages layout", TrapKind::ProgramLogic));
    // SAFETY: `byte_len` is non-zero (`1 <= count <= 65535`) and `PAGE_BYTES` is a power of two.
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

fn pack_w32_block(block: &[u32; 32]) -> [u64; 16] {
    let mut limbs = [0u64; 16];
    for (idx, pair) in block.as_chunks::<2>().0.iter().enumerate() {
        limbs[idx] = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
    }
    limbs
}

fn unpack_w32_block(limbs: &[u64], dst: &mut [u32; 32]) {
    for (idx, pair) in dst.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let limb = limbs.get(idx).copied().unwrap_or(0);
        pair[0] = (limb & 0xffff_ffff) as u32;
        pair[1] = (limb >> 32) as u32;
    }
}

/// Zero-initialized `pages[N]` buffer (4096-byte aligned).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_zero(arena: *const Arena, count: i64) -> *mut u8 {
    let count = validate_count(count);
    alloc_pages(arena, count).0
}

/// Clone `pages[N]` into a fresh 4096-byte aligned buffer (`pages[N] ↦ pages[N]`).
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

/// Whole-buffer byte equality for `pages[N]`.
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

/// Read `w32` (`bits[1024]`) block `index` (`0 <= index < 32 * N`) into caller slot `out`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_get(
    _arena: *const Arena,
    pages: *const u8,
    index: i64,
    out: *mut u8,
) -> *mut u8 {
    let p = unsafe { pages_ref(pages) };
    let block_count = i64::from(p.count) * 32;
    if index < 0 || index >= block_count {
        exit_trap("pages block index out of bounds", TrapKind::ProgramLogic);
    }
    let start = (index as usize) * 32;
    let words = &p.as_u32_slice()[start..start + 32];
    let mut block = [0u32; 32];
    block.copy_from_slice(words);
    let limbs = pack_w32_block(&block);
    unsafe { write_wide_bits_slot(out, W32_BITS, &limbs) };
    out
}

/// Convert `pages[N]` to `list<w32>` / `list<w32, [32 * N]>`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_to_w32_list(
    arena: *const Arena,
    pages: *const u8,
) -> *mut List {
    let p = unsafe { pages_ref(pages) };
    let words = p.as_u32_slice();
    let block_count = (p.count as usize) * 32;
    let slot_words = wide_slot_words(W32_BITS);
    let list =
        __faber_clif_v1_list_new_wide(arena, block_count as i64, (block_count * slot_words) as i64);
    let mut slot = [0u64; 17];
    debug_assert_eq!(slot.len(), slot_words);
    for block in words.as_chunks::<32>().0 {
        let limbs = pack_w32_block(block);
        unsafe {
            write_wide_bits_slot(slot.as_mut_ptr().cast::<u8>(), W32_BITS, &limbs);
            __faber_clif_v1_list_push_wide(
                arena,
                list,
                TAG_WIDE_BITS,
                slot.as_ptr().cast::<u8>(),
                i32::from(W32_BITS),
            );
        }
    }
    list
}

/// Convert `list<w32>` / `list<w32, [32 * N]>` to `pages[N]`; sets `PARSE_STATUS` on mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_from_w32_list(
    arena: *const Arena,
    list: *const List,
    count: i64,
) -> *mut u8 {
    let count_u32 = validate_count(count);
    let expected_blocks = (count_u32 as usize) * 32;
    let items = unsafe { list_ref(list) }.items.as_slice();
    if items.len() != expected_blocks {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let (handle, dst_ptr) = alloc_pages(arena, count_u32);
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, expected_blocks * 32) };
    for (dst_chunk, &(_, raw_w)) in dst.as_chunks_mut::<32>().0.iter_mut().zip(items.iter()) {
        let (_, limbs) = unsafe { read_wide_bits_limbs(raw_w as usize as *const u8) };
        unpack_w32_block(limbs, dst_chunk);
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    handle
}

/// Convert `pages[N]` to `list<b32>` / `list<b32, [1024 * N]>`.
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

/// Convert `list<b32>` / `list<b32, [1024 * N]>` to `pages[N]`; sets `PARSE_STATUS` on mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_from_b32_list(
    arena: *const Arena,
    list: *const List,
    count: i64,
) -> *mut u8 {
    let count_u32 = validate_count(count);
    let expected_words = (count_u32 as usize) * 1024;
    let items = unsafe { list_ref(list) }.items.as_slice();
    if items.len() != expected_words {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let (handle, dst_ptr) = alloc_pages(arena, count_u32);
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, expected_words) };
    for (dst_word, &(_, bits)) in dst.iter_mut().zip(items.iter()) {
        *dst_word = (bits as u64) as u32;
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    handle
}

/// Convert `pages[N]` to `list<b8>` / `list<b8, [4096 * N]>` in little- or big-endian byte order per word.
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

/// Convert `list<b8>` / `list<b8, [4096 * N]>` to `pages[N]`; sets `PARSE_STATUS` on mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_from_b8_list(
    arena: *const Arena,
    list: *const List,
    count: i64,
    big_endian: i8,
) -> *mut u8 {
    let count_u32 = validate_count(count);
    let expected_bytes = (count_u32 as usize) * PAGE_BYTES;
    let items = unsafe { list_ref(list) }.items.as_slice();
    if items.len() != expected_bytes {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let (handle, dst_ptr) = alloc_pages(arena, count_u32);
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

/// Convert `pages[N]` to a packed `b8` list in little- or big-endian byte order per word.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_to_packed_b8(
    arena: *const Arena,
    pages: *const u8,
    big_endian: i8,
) -> *mut crate::packed_byte_list::PackedByteList {
    let p = unsafe { pages_ref(pages) };
    let mut out = Vec::with_capacity(p.byte_len);
    for &word in p.as_u32_slice() {
        let bytes = if big_endian != 0 {
            word.to_be_bytes()
        } else {
            word.to_le_bytes()
        };
        out.extend_from_slice(&bytes);
    }
    crate::packed_byte_list::packed_new_from(arena, &out)
}

/// Convert a packed `b8` list to `pages[N]`; sets `PARSE_STATUS` on mismatch.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_pages_from_packed_b8(
    arena: *const Arena,
    list: *const crate::packed_byte_list::PackedByteList,
    count: i64,
    big_endian: i8,
) -> *mut u8 {
    let count_u32 = validate_count(count);
    let expected_bytes = (count_u32 as usize) * PAGE_BYTES;
    let src = unsafe { crate::packed_byte_list::packed_ref(list) }
        .items
        .as_slice();
    if src.len() != expected_bytes {
        PARSE_STATUS.store(1, Ordering::Relaxed);
        return std::ptr::null_mut();
    }
    let (handle, dst_ptr) = alloc_pages(arena, count_u32);
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, expected_bytes / 4) };
    for (dst_word, chunk) in dst.iter_mut().zip(src.as_chunks::<4>().0) {
        *dst_word = if big_endian != 0 {
            u32::from_be_bytes(*chunk)
        } else {
            u32::from_le_bytes(*chunk)
        };
    }
    PARSE_STATUS.store(0, Ordering::Relaxed);
    handle
}
