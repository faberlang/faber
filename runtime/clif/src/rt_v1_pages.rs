//! 4 KiB page-aligned buffer (`pages[N]`) and row-major register matrix
//! (`Matrix`) `faber-rt-v1` facade exports over `runtime/clif`.
//!
//! List-shaped conversions bridge `*mut List` and [`RtArray`] handles, byte
//! conversions use the canonical 8-byte-aligned `[len: i64 LE, bytes...]`
//! handle (`HandleKind::Bytes`), and `pages_get` returns an arena-allocated
//! self-describing `WideLimbsHeader` (`bits = 1024`, `is_bits = 1`, 16 limbs)
//! slot compatible with `rt_v1_wide`.

use crate::arena::{Arena, ArenaPointer, arena_ref};
use crate::list::{List, list_new_from};
use crate::packed_byte_list::{packed_bytes, packed_new_from};
use crate::pages::{
    __faber_clif_v1_pages_bitop, __faber_clif_v1_pages_clone, __faber_clif_v1_pages_eq,
    __faber_clif_v1_pages_from_b8_list, __faber_clif_v1_pages_from_b32_list,
    __faber_clif_v1_pages_from_packed_b8, __faber_clif_v1_pages_from_w32_list,
    __faber_clif_v1_pages_get, __faber_clif_v1_pages_to_b8_list, __faber_clif_v1_pages_to_b32_list,
    __faber_clif_v1_pages_to_packed_b8, __faber_clif_v1_pages_to_w32_list,
    __faber_clif_v1_pages_zero,
};
use crate::rt_v1::{RtArray, length_prefixed_bytes};
use crate::text::{empty_text_handle, text_new};
use crate::values::{
    __faber_clif_v1_duplicate, __faber_clif_v1_matrix_compare, __faber_clif_v1_matrix_eq,
    __faber_clif_v1_matrix_new, Matrix, TAG_BITS, TAG_MATRIX, TAG_PAGES, TAG_WIDE_BITS,
    element_text_with,
};
use crate::wide_limbs::wide_slot_words;
use crate::{index_out_of_bounds, with_tokens};

const W32_BITS: u16 = 1024;
const TAG_B8: i32 = TAG_BITS;
const TAG_B32: i32 = TAG_BITS + 2;

#[inline]
unsafe fn unwrap_list(arena: *const Arena, array: *const RtArray) -> *mut List {
    match unsafe { array.as_ref() } {
        Some(rt) if !rt.list.is_null() => rt.list,
        _ => list_new_from(arena, &[]),
    }
}

#[inline]
fn wrap_array(arena: *const Arena, elem_tag: i32, list: *mut List) -> *mut RtArray {
    arena.put(RtArray { elem_tag, list })
}

fn alloc_bytes_handle(arena: *const Arena, raw: &[u8]) -> *const u8 {
    let total = size_of::<i64>().saturating_add(raw.len());
    let ptr = arena_ref(arena).alloc_raw(total, align_of::<i64>());
    let len_i64 = i64::try_from(raw.len()).unwrap_or(i64::MAX);
    unsafe {
        std::ptr::write_unaligned(ptr.cast::<i64>(), len_i64);
        if !raw.is_empty() {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), ptr.add(size_of::<i64>()), raw.len());
        }
    }
    ptr.cast_const()
}

// ---------------------------------------------------------------------------
// Pages (`pages[N]`)
// ---------------------------------------------------------------------------

/// Allocate a zero-initialized 4096-byte aligned `pages[count]` buffer (`1 <= count <= 65535`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_pages_zero(arena: *const Arena, count: i64) -> *mut u8 {
    __faber_clif_v1_pages_zero(arena, count)
}

/// Clone `pages` into a fresh 4096-byte aligned `pages[N]` buffer, returning null if `pages` is null.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_pages_clone(arena: *const Arena, pages: *const u8) -> *mut u8 {
    if pages.is_null() {
        return std::ptr::null_mut();
    }
    __faber_clif_v1_pages_clone(arena, pages)
}

/// Whole-buffer byte equality for two `pages[N]` handles.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_pages_eq(
    arena: *const Arena,
    left: *const u8,
    right: *const u8,
) -> i8 {
    match (left.is_null(), right.is_null()) {
        (true, true) => 1,
        (true, false) | (false, true) => 0,
        (false, false) => __faber_clif_v1_pages_eq(arena, left, right),
    }
}

/// Word-wise bitwise operation (`0` = and, `1` = or, `2` = xor, `3` = not) on `pages[N]`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_pages_bitop(
    arena: *const Arena,
    op: i32,
    left: *const u8,
    right: *const u8,
) -> *mut u8 {
    __faber_clif_v1_pages_bitop(arena, op, left, right)
}

/// Read `w32` (`bits[1024]`) block `index` (`0 <= index < 32 * N`) into an arena-allocated
/// self-describing wide-bits slot (`WideLimbsHeader` + 16 `u64` limbs).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_pages_get(
    arena: *const Arena,
    pages: *const u8,
    index: i64,
) -> *mut u8 {
    let slot_bytes = wide_slot_words(W32_BITS) * size_of::<u64>();
    let out = arena_ref(arena).alloc_raw(slot_bytes, align_of::<u64>());
    __faber_clif_v1_pages_get(arena, pages, index, out)
}

/// Convert `pages[N]` to an [`RtArray`] of `w32` (`TAG_WIDE_BITS`) blocks.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_pages_to_w32_list(
    arena: *const Arena,
    pages: *const u8,
) -> *mut RtArray {
    let list = __faber_clif_v1_pages_to_w32_list(arena, pages);
    wrap_array(arena, TAG_WIDE_BITS, list)
}

/// Convert an [`RtArray`] of `w32` blocks to `pages[count]`; records `PARSE_STATUS = 1`
/// and returns null on length mismatch.
///
/// # Safety
///
/// `arena` is live and `array` is null or addresses a live [`RtArray`] of `w32` handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_pages_from_w32_list(
    arena: *const Arena,
    array: *const RtArray,
    count: i64,
) -> *mut u8 {
    let list = unsafe { unwrap_list(arena, array) };
    __faber_clif_v1_pages_from_w32_list(arena, list, count)
}

/// Convert `pages[N]` to an [`RtArray`] of `b32` words.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_pages_to_b32_list(
    arena: *const Arena,
    pages: *const u8,
) -> *mut RtArray {
    let list = __faber_clif_v1_pages_to_b32_list(arena, pages);
    wrap_array(arena, TAG_B32, list)
}

/// Convert an [`RtArray`] of `b32` words to `pages[count]`; records `PARSE_STATUS = 1`
/// and returns null on length mismatch.
///
/// # Safety
///
/// `arena` is live and `array` is null or addresses a live [`RtArray`] of `b32` words.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_pages_from_b32_list(
    arena: *const Arena,
    array: *const RtArray,
    count: i64,
) -> *mut u8 {
    let list = unsafe { unwrap_list(arena, array) };
    __faber_clif_v1_pages_from_b32_list(arena, list, count)
}

/// Convert `pages[N]` to an [`RtArray`] of `b8` bytes in little- or big-endian word order.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_pages_to_b8_list(
    arena: *const Arena,
    pages: *const u8,
    big_endian: i8,
) -> *mut RtArray {
    let list = __faber_clif_v1_pages_to_b8_list(arena, pages, big_endian);
    wrap_array(arena, TAG_B8, list)
}

/// Convert an [`RtArray`] of `b8` bytes to `pages[count]`; records `PARSE_STATUS = 1`
/// and returns null on length mismatch.
///
/// # Safety
///
/// `arena` is live and `array` is null or addresses a live [`RtArray`] of `b8` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_pages_from_b8_list(
    arena: *const Arena,
    array: *const RtArray,
    count: i64,
    big_endian: i8,
) -> *mut u8 {
    let list = unsafe { unwrap_list(arena, array) };
    __faber_clif_v1_pages_from_b8_list(arena, list, count, big_endian)
}

/// Convert `pages[N]` to a length-prefixed `[len: i64 LE, bytes...]` handle
/// (`HandleKind::Bytes`) in little- or big-endian word order.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_pages_to_bytes(
    arena: *const Arena,
    pages: *const u8,
    big_endian: i8,
) -> *const u8 {
    if pages.is_null() {
        return alloc_bytes_handle(arena, &[]);
    }
    let packed = __faber_clif_v1_pages_to_packed_b8(arena, pages, big_endian);
    let raw = unsafe { packed_bytes(packed) };
    alloc_bytes_handle(arena, raw)
}

/// Convert a length-prefixed `[len: i64 LE, bytes...]` handle (`HandleKind::Bytes`)
/// to `pages[count]`; records `PARSE_STATUS = 1` and returns null on length mismatch.
///
/// # Safety
///
/// `arena` is live and `bytes` is null or addresses a valid `[len: i64 LE, bytes...]` buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_pages_from_bytes(
    arena: *const Arena,
    bytes: *const u8,
    count: i64,
    big_endian: i8,
) -> *mut u8 {
    let raw = unsafe { length_prefixed_bytes(bytes) };
    let packed = packed_new_from(arena, raw);
    __faber_clif_v1_pages_from_packed_b8(arena, packed, count, big_endian)
}

/// Format a `pages[N]` handle as text using `values.rs`'s `TAG_PAGES` display path.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_pages_format(arena: *const Arena, pages: *const u8) -> *const u8 {
    if pages.is_null() {
        return empty_text_handle();
    }
    with_tokens(arena, |tokens| {
        let rendered = element_text_with(TAG_PAGES, pages as i64, false, tokens);
        text_new(arena, rendered.as_bytes())
    })
}

// ---------------------------------------------------------------------------
// Register matrices (`Matrix`)
// ---------------------------------------------------------------------------

/// Allocate a row-major zero-filled register matrix `(rows, cols, elem_tag)`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_matrix_new(
    arena: *const Arena,
    rows: i64,
    cols: i64,
    elem_tag: i32,
) -> *mut u8 {
    __faber_clif_v1_matrix_new(arena, rows, cols, elem_tag).cast::<u8>()
}

/// Read row-major cell `index` from `mat`, trapping on null or out-of-bounds index.
///
/// # Safety
///
/// `mat` is null or addresses a live [`Matrix`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_matrix_get(
    _arena: *const Arena,
    mat: *const u8,
    index: i64,
) -> i64 {
    let Some(matrix) = (unsafe { mat.cast::<Matrix>().as_ref() }) else {
        index_out_of_bounds(index);
    };
    let Ok(idx) = usize::try_from(index) else {
        index_out_of_bounds(index);
    };
    if idx >= matrix.cells.len() {
        index_out_of_bounds(index);
    }
    matrix.cells[idx]
}

/// Write `bits` into row-major cell `index` of `mat`, trapping on null or out-of-bounds index.
///
/// # Safety
///
/// `mat` is null or addresses a live mutable [`Matrix`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_matrix_set(
    _arena: *const Arena,
    mat: *mut u8,
    index: i64,
    bits: i64,
) {
    let Some(matrix) = (unsafe { mat.cast::<Matrix>().as_mut() }) else {
        index_out_of_bounds(index);
    };
    let Ok(idx) = usize::try_from(index) else {
        index_out_of_bounds(index);
    };
    if idx >= matrix.cells.len() {
        index_out_of_bounds(index);
    }
    matrix.cells[idx] = bits;
}

/// Structural row-major equality of two register matrices.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_matrix_eq(arena: *const Arena, a: *const u8, b: *const u8) -> i8 {
    match (a.is_null(), b.is_null()) {
        (true, true) => 1,
        (true, false) | (false, true) => 0,
        (false, false) => __faber_clif_v1_matrix_eq(arena, a.cast::<Matrix>(), b.cast::<Matrix>()),
    }
}

/// Three-way lexicographic order of two register matrices (shape, element tag, then cells).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_matrix_compare(
    arena: *const Arena,
    a: *const u8,
    b: *const u8,
) -> i64 {
    match (a.is_null(), b.is_null()) {
        (true, true) => 0,
        (true, false) => -1,
        (false, true) => 1,
        (false, false) => {
            __faber_clif_v1_matrix_compare(arena, a.cast::<Matrix>(), b.cast::<Matrix>())
        }
    }
}

/// Format a register matrix using CLIF's `matrix_flat_text_with` display path.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_matrix_format(arena: *const Arena, mat: *const u8) -> *const u8 {
    if mat.is_null() {
        return text_new(arena, b"[]");
    }
    with_tokens(arena, |tokens| {
        let rendered = element_text_with(TAG_MATRIX, mat as i64, false, tokens);
        text_new(arena, rendered.as_bytes())
    })
}

/// Deep-copy a register matrix via `__faber_clif_v1_duplicate(arena, TAG_MATRIX, mat)`.
///
/// # Safety
///
/// `arena` is live and `mat` is null or addresses a live [`Matrix`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_matrix_duplicate(
    arena: *const Arena,
    mat: *const u8,
) -> *mut u8 {
    if mat.is_null() {
        return std::ptr::null_mut();
    }
    let dup = unsafe { __faber_clif_v1_duplicate(arena, TAG_MATRIX, mat as i64) };
    std::ptr::with_exposed_provenance_mut(usize::try_from(dup).unwrap_or(0))
}

#[cfg(test)]
#[path = "rt_v1_pages_test.rs"]
mod tests;
