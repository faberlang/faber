//! Collection, text, format-spec, character-classification, and arena-box
//! `faber-rt-v1` facade exports over `runtime/clif`.
//!
//! Kept in a dedicated module beside `rt_v1.rs` so core lifecycle/value facade
//! changes stay small and conflict-free.

use crate::arena::{Arena, ArenaPointer, arena_ref};
use crate::format_rt::{
    __faber_clif_v1_format_float, __faber_clif_v1_format_int, __faber_clif_v1_format_text,
};
use crate::list::{
    __faber_clif_v1_list_appended, __faber_clif_v1_list_arg_extremum,
    __faber_clif_v1_list_contains, __faber_clif_v1_list_eq, __faber_clif_v1_list_extend,
    __faber_clif_v1_list_len, __faber_clif_v1_list_range, __faber_clif_v1_list_reverse_in_place,
    __faber_clif_v1_list_reversed, __faber_clif_v1_list_slice, __faber_clif_v1_list_sorted,
    __faber_clif_v1_list_sorted_by_keys, __faber_clif_v1_list_sum_f64,
    __faber_clif_v1_list_sum_i64, __faber_clif_v1_list_sum_u64, __faber_clif_v1_list_sum_wide,
    __faber_clif_v1_list_window, List, list_mut, list_new_from, list_ref,
};
use crate::map::{
    __faber_clif_v1_map_has, __faber_clif_v1_map_keys, __faber_clif_v1_map_len,
    __faber_clif_v1_map_new, __faber_clif_v1_map_remove, __faber_clif_v1_map_set,
    __faber_clif_v1_map_values,
};
use crate::numeric::{
    __faber_clif_v1_parse_f64, __faber_clif_v1_parse_int, __faber_clif_v1_parse_status,
    __faber_clif_v1_parse_u64, __faber_clif_v1_text_from_wide,
};
use crate::rt_v1::{RtArray, RtMap, ascii_bytes, length_prefixed_bytes};
use crate::text::{
    __faber_clif_v1_char_is_ascii, __faber_clif_v1_char_is_control, __faber_clif_v1_char_is_digit,
    __faber_clif_v1_char_is_letter, __faber_clif_v1_char_is_lower, __faber_clif_v1_char_is_space,
    __faber_clif_v1_char_is_upper, __faber_clif_v1_text_byte_len, __faber_clif_v1_text_chars,
    __faber_clif_v1_text_cmp, __faber_clif_v1_text_find, __faber_clif_v1_text_index,
    __faber_clif_v1_text_index_opt, __faber_clif_v1_text_join_list, __faber_clif_v1_text_len,
    __faber_clif_v1_text_map, __faber_clif_v1_text_range, __faber_clif_v1_text_replace,
    __faber_clif_v1_text_slice, __faber_clif_v1_text_slice_bytes, __faber_clif_v1_text_slice_from,
    __faber_clif_v1_text_split, __faber_clif_v1_text_test, text_bytes, text_new, text_str,
};
use crate::values::{Present, TAG_BITS, TAG_TEXT};
use crate::{__faber_clif_v1_read_all, exit_contract_trap};
use radix_runtime_contract::trap::{ConversionTrap, Trap, TrapKind};

// Mirrors `radix_abi::ARRAY_RANGE_*`.
const ARRAY_RANGE_SLICE: i32 = 1;
const ARRAY_RANGE_TAKE: i32 = 2;
const ARRAY_RANGE_TAKE_LAST: i32 = 3;

// Mirrors `radix_abi::ARRAY_OPTION_*`.
const ARRAY_OPTION_INDEX: i32 = 1;
const ARRAY_OPTION_FIRST: i32 = 2;
const ARRAY_OPTION_LAST: i32 = 3;
const ARRAY_OPTION_REMOVE_FIRST: i32 = 4;
const ARRAY_OPTION_REMOVE_LAST: i32 = 5;
const ARRAY_OPTION_ARG_MAX: i32 = 0x100;
const ARRAY_OPTION_ARG_MIN: i32 = 0x101;

// ---------------------------------------------------------------------------
// Arena allocation & duplication helpers
// ---------------------------------------------------------------------------

/// Allocate `size` bytes aligned to `align` (power of two, >= 1) in `arena`.
///
/// Used by `radix-lir-lower` to box non-scalar `RuntimeArray` elements
/// (structs, enums, options, records, tuples, bounded arrays, and `i128`/`u128`)
/// into arena-owned pointer slots without altering `List`'s cell layout.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_arena_alloc(arena: *const Arena, size: i64, align: i64) -> *mut u8 {
    let sz = usize::try_from(size).unwrap_or(0).max(1);
    let raw_align = usize::try_from(align).unwrap_or(1).max(1);
    let al = if raw_align.is_power_of_two() {
        raw_align
    } else {
        raw_align.next_power_of_two()
    };
    let ptr = arena_ref(arena).alloc_raw(sz, al);
    // Zero-initialize so padding/tag bytes stay deterministic.
    unsafe { std::ptr::write_bytes(ptr, 0, sz) };
    ptr
}

/// Deep-duplicate a text handle inside `arena`.
///
/// # Safety
///
/// `arena` is live and `handle` is null or addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_duplicate(
    arena: *const Arena,
    handle: *const u8,
) -> *const u8 {
    if handle.is_null() {
        return text_new(arena, &[]);
    }
    text_new(arena, unsafe { text_bytes(handle) })
}

/// Shallow-duplicate an [`RtArray`]'s backing list storage (independent slots).
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_duplicate(
    arena: *const Arena,
    handle: *const RtArray,
) -> *mut RtArray {
    unsafe { __faber_rt_v1_array_clone(arena, handle) }
}

/// Shallow-duplicate an [`RtMap`]'s backing entry storage.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtMap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_map_duplicate(
    arena: *const Arena,
    handle: *const RtMap,
) -> *mut RtMap {
    let src = unsafe { &*handle };
    let src_map = unsafe { &*src.map };
    let kind = if src_map.ledger {
        2
    } else {
        i32::from(src_map.set)
    };
    let cloned = __faber_clif_v1_map_new(arena, kind);
    for &(kt, kv, vt, vv) in src_map.entries.iter() {
        unsafe { __faber_clif_v1_map_set(arena, cloned, kt, kv, vt, vv) };
    }
    arena.put(RtMap {
        key_tag: src.key_tag,
        val_tag: src.val_tag,
        map: cloned,
        key_desc: src.key_desc,
        key_desc_required: src.key_desc_required,
    })
}

// ---------------------------------------------------------------------------
// Arrays (`RtArray`)
// ---------------------------------------------------------------------------

/// Append one element word to a fresh copy of `handle`, leaving `handle` unchanged.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_append_imm(
    arena: *const Arena,
    handle: *const RtArray,
    val: i64,
) -> *mut RtArray {
    let arr = unsafe { &*handle };
    let list = unsafe { __faber_clif_v1_list_appended(arena, arr.list, arr.elem_tag, val) };
    arena.put(RtArray {
        elem_tag: arr.elem_tag,
        list,
    })
}

/// Append every element of `source` onto `handle`, returning `handle`.
///
/// # Safety
///
/// `arena` is live and both handles address live [`RtArray`] values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_extend(
    arena: *const Arena,
    handle: *mut RtArray,
    source: *const RtArray,
) -> *mut RtArray {
    let dst = unsafe { &*handle };
    let src = unsafe { &*source };
    unsafe { __faber_clif_v1_list_extend(arena, dst.list, src.list) };
    handle
}

/// Return a shallow clone of `handle` with independent backing list storage.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_clone(
    arena: *const Arena,
    handle: *const RtArray,
) -> *mut RtArray {
    let arr = unsafe { &*handle };
    let items = unsafe { list_ref(arr.list) }.items.as_slice().to_vec();
    let list = list_new_from(arena, &items);
    arena.put(RtArray {
        elem_tag: arr.elem_tag,
        list,
    })
}

/// Return `1` if `handle` contains `val` (using its stored element tag), else `0`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_contains(
    arena: *const Arena,
    handle: *const RtArray,
    val: i64,
) -> i8 {
    let arr = unsafe { &*handle };
    unsafe { __faber_clif_v1_list_contains(arena, arr.list, arr.elem_tag, val) }
}

/// Return `1` if `handle` has zero elements, else `0`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_is_empty(
    arena: *const Arena,
    handle: *const RtArray,
) -> i8 {
    let arr = unsafe { &*handle };
    i8::from(unsafe { __faber_clif_v1_list_len(arena, arr.list) } == 0)
}

/// Return a reversed copy of `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_reverse(
    arena: *const Arena,
    handle: *const RtArray,
) -> *mut RtArray {
    let arr = unsafe { &*handle };
    let list = unsafe { __faber_clif_v1_list_reversed(arena, arr.list) };
    arena.put(RtArray {
        elem_tag: arr.elem_tag,
        list,
    })
}

/// Reverse `handle` in place.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_reverse_in_place(
    arena: *const Arena,
    handle: *mut RtArray,
) {
    let arr = unsafe { &*handle };
    unsafe { __faber_clif_v1_list_reverse_in_place(arena, arr.list) };
}

/// Return a copied sub-range of `handle` selected by `radix_abi::ARRAY_RANGE_*`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_range(
    arena: *const Arena,
    handle: *const RtArray,
    mode: i32,
    first: i64,
    second: i64,
) -> *mut RtArray {
    let arr = unsafe { &*handle };
    let list = match mode {
        ARRAY_RANGE_SLICE => unsafe { __faber_clif_v1_list_slice(arena, arr.list, first, second) },
        ARRAY_RANGE_TAKE => unsafe { __faber_clif_v1_list_window(arena, arr.list, 0, first) },
        ARRAY_RANGE_TAKE_LAST => unsafe { __faber_clif_v1_list_window(arena, arr.list, 1, first) },
        _ => unsafe { __faber_clif_v1_list_window(arena, arr.list, 2, first) },
    };
    arena.put(RtArray {
        elem_tag: arr.elem_tag,
        list,
    })
}

/// Return an ascending sorted copy of `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_sort(
    arena: *const Arena,
    handle: *const RtArray,
) -> *mut RtArray {
    let arr = unsafe { &*handle };
    let list = unsafe { __faber_clif_v1_list_sorted(arena, arr.list) };
    arena.put(RtArray {
        elem_tag: arr.elem_tag,
        list,
    })
}

/// Return a copy of `handle` stably sorted by parallel key array `keys`.
///
/// # Safety
///
/// `arena` is live and both handles address live [`RtArray`] values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_sort_by_keys(
    arena: *const Arena,
    handle: *const RtArray,
    keys: *const RtArray,
) -> *mut RtArray {
    let arr = unsafe { &*handle };
    let key_arr = unsafe { &*keys };
    let list = unsafe { __faber_clif_v1_list_sorted_by_keys(arena, arr.list, key_arr.list) };
    arena.put(RtArray {
        elem_tag: arr.elem_tag,
        list,
    })
}

/// Return the copied interval-selected window of `handle` as a new [`RtArray`].
/// Returns null if `handle` or `interval` is null.
///
/// # Safety
///
/// `arena` is live, `handle` is null or addresses a live [`RtArray`], and `interval`
/// is null or addresses a live interval [`List`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_window(
    arena: *const Arena,
    handle: *const RtArray,
    interval: *const List,
) -> *mut RtArray {
    if handle.is_null() || interval.is_null() {
        return std::ptr::null_mut();
    }
    let arr = unsafe { &*handle };
    let list = unsafe { __faber_clif_v1_list_range(arena, arr.list, interval) };
    arena.put(RtArray {
        elem_tag: arr.elem_tag,
        list,
    })
}

/// Return the checked `u64` sum of `handle`, trapping on overflow.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live unsigned 64-bit integer [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_sum_u64(
    arena: *const Arena,
    handle: *const RtArray,
) -> i64 {
    let arr = unsafe { &*handle };
    unsafe { __faber_clif_v1_list_sum_u64(arena, arr.list) }
}

/// Return the checked `i64` sum of `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live integer [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_sum(
    arena: *const Arena,
    handle: *const RtArray,
) -> i64 {
    let arr = unsafe { &*handle };
    unsafe { __faber_clif_v1_list_sum_i64(arena, arr.list) }
}

/// Return the `f64` sum of `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live float [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_sum_f64(
    arena: *const Arena,
    handle: *const RtArray,
) -> f64 {
    let arr = unsafe { &*handle };
    unsafe { __faber_clif_v1_list_sum_f64(arena, arr.list) }
}

/// Return the low 64 bits of the exact integer sum of `handle`, storing the high 64 bits
/// in the wide-result TLS slot read by `__faber_rt_v1_wide_hi`.
///
/// `mode == 1` interprets each element as an unsigned 64-bit integer; other modes are signed.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live integer [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_sum_wide(
    arena: *const Arena,
    handle: *const RtArray,
    mode: i32,
) -> i64 {
    let arr = unsafe { &*handle };
    unsafe { __faber_clif_v1_list_sum_wide(arena, arr.list, mode) }
}

/// Optional array access/removal selected by `radix_abi::ARRAY_OPTION_*`.
/// Writes the raw element word (or winning index for `ARG_MAX`/`ARG_MIN`) into `*out_val`
/// and returns `1` when present, or `0` when absent.
///
/// # Safety
///
/// `arena` is live, `handle` addresses a live [`RtArray`], and `out_val` is valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_opt_out(
    arena: *const Arena,
    handle: *mut RtArray,
    mode: i32,
    idx: i64,
    out_val: *mut i64,
) -> i8 {
    let arr = unsafe { &*handle };
    let found: Option<i64> = match mode {
        ARRAY_OPTION_INDEX => {
            let list = unsafe { list_ref(arr.list) };
            usize::try_from(idx)
                .ok()
                .and_then(|i| list.items.as_slice().get(i).map(|&(_, v)| v))
        }
        ARRAY_OPTION_FIRST => {
            let list = unsafe { list_ref(arr.list) };
            list.items.first().map(|&(_, v)| v)
        }
        ARRAY_OPTION_LAST => {
            let list = unsafe { list_ref(arr.list) };
            list.items.last().map(|&(_, v)| v)
        }
        ARRAY_OPTION_REMOVE_FIRST => {
            let items = &mut unsafe { list_mut(arr.list) }.items;
            if items.is_empty() {
                None
            } else {
                Some(items.remove(0).1)
            }
        }
        ARRAY_OPTION_REMOVE_LAST => unsafe { list_mut(arr.list) }.items.pop().map(|(_, v)| v),
        ARRAY_OPTION_ARG_MAX | ARRAY_OPTION_ARG_MIN => {
            let want_max = i32::from(mode == ARRAY_OPTION_ARG_MAX);
            let present = unsafe { __faber_clif_v1_list_arg_extremum(arena, arr.list, want_max) };
            unsafe { present.as_ref() }.map(|p| p.bits)
        }
        _ => None,
    };
    if let Some(word) = found {
        unsafe { *out_val = word };
        1
    } else {
        0
    }
}

/// Three-way compare of two [`RtArray`] values: `-1`, `0`, or `1`.
///
/// # Safety
///
/// `arena` is live and both handles address live [`RtArray`] values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_compare(
    arena: *const Arena,
    left: *const RtArray,
    right: *const RtArray,
) -> i64 {
    let l = unsafe { &*left };
    let r = unsafe { &*right };
    unsafe { crate::list::__faber_clif_v1_list_compare(arena, l.list, r.list) }
}

/// Elementwise equality of two [`RtArray`] values.
///
/// # Safety
///
/// `arena` is live and both handles address live [`RtArray`] values.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_array_eq(
    arena: *const Arena,
    left: *const RtArray,
    right: *const RtArray,
) -> i8 {
    let l = unsafe { &*left };
    let r = unsafe { &*right };
    unsafe { __faber_clif_v1_list_eq(arena, l.list, r.list) }
}

// ---------------------------------------------------------------------------
// Maps (`RtMap`)
// ---------------------------------------------------------------------------

/// Return `1` if `handle` contains `key`, else `0`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtMap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_map_contains(
    arena: *const Arena,
    handle: *const RtMap,
    key: i64,
) -> i8 {
    let map = unsafe { &*handle };
    if map.key_desc_required {
        let inner = unsafe { &*map.map };
        return i8::from(
            unsafe { crate::rt_v1::rt_map_find_desc(inner, map.key_desc, key) }.is_some(),
        );
    }
    unsafe { __faber_clif_v1_map_has(arena, map.map, map.key_tag, key) }
}

/// Remove `key` from `handle`, returning `1` if it was present.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtMap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_map_delete(
    arena: *const Arena,
    handle: *mut RtMap,
    key: i64,
) -> i8 {
    let map = unsafe { &*handle };
    if map.key_desc_required {
        return unsafe { crate::rt_v1::rt_map_remove_desc(map, key) };
    }
    unsafe { __faber_clif_v1_map_remove(arena, map.map, map.key_tag, key) }
}

/// Return the number of entries in `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtMap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_map_length(
    arena: *const Arena,
    handle: *const RtMap,
) -> i64 {
    let map = unsafe { &*handle };
    unsafe { __faber_clif_v1_map_len(arena, map.map) }
}

/// Return `1` if `handle` has zero entries, else `0`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtMap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_map_is_empty(
    arena: *const Arena,
    handle: *const RtMap,
) -> i8 {
    let map = unsafe { &*handle };
    i8::from(unsafe { __faber_clif_v1_map_len(arena, map.map) } == 0)
}

/// Return a snapshot [`RtArray`] of all keys in `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtMap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_map_keys(
    arena: *const Arena,
    handle: *const RtMap,
) -> *mut RtArray {
    let map = unsafe { &*handle };
    let list = unsafe { __faber_clif_v1_map_keys(arena, map.map) };
    arena.put(RtArray {
        elem_tag: map.key_tag,
        list,
    })
}

/// Return a snapshot [`RtArray`] of all values in `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtMap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_map_values(
    arena: *const Arena,
    handle: *const RtMap,
) -> *mut RtArray {
    let map = unsafe { &*handle };
    let list = unsafe { __faber_clif_v1_map_values(arena, map.map) };
    arena.put(RtArray {
        elem_tag: map.val_tag,
        list,
    })
}

/// Optional map lookup writing the raw value word to `*out_val`.
/// Returns `1` when found, `0` when absent.
///
/// # Safety
///
/// `arena` is live, `handle` addresses a live [`RtMap`], and `out_val` is valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_map_get_opt_out(
    arena: *const Arena,
    handle: *const RtMap,
    key: i64,
    out_val: *mut i64,
) -> i8 {
    let map = unsafe { &*handle };
    if map.key_desc_required {
        let inner = unsafe { &*map.map };
        return if let Some(at) = unsafe { crate::rt_v1::rt_map_find_desc(inner, map.key_desc, key) }
        {
            unsafe { *out_val = inner.entries[at].3 };
            1
        } else {
            0
        };
    }
    let present =
        unsafe { crate::map::__faber_clif_v1_map_get_opt(arena, map.map, map.key_tag, key) };
    if let Some(p) = unsafe { present.as_ref() } {
        unsafe { *out_val = p.bits };
        1
    } else {
        0
    }
}

// ---------------------------------------------------------------------------
// Text, characters, and bytes conversions
// ---------------------------------------------------------------------------

/// Character length of `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_length(arena: *const Arena, handle: *const u8) -> i64 {
    unsafe { __faber_clif_v1_text_len(arena, handle) }
}

/// Byte length of `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_byte_len(
    arena: *const Arena,
    handle: *const u8,
) -> i64 {
    unsafe { __faber_clif_v1_text_byte_len(arena, handle) }
}

/// Return `1` if `handle` has zero bytes, else `0`.
///
/// # Safety
///
/// `handle` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_is_empty(
    _arena: *const Arena,
    handle: *const u8,
) -> i8 {
    i8::from(unsafe { text_bytes(handle) }.is_empty())
}

/// Return `1` if `haystack` contains `needle`.
///
/// # Safety
///
/// Both handles address well-formed text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_contains(
    arena: *const Arena,
    haystack: *const u8,
    needle: *const u8,
) -> i8 {
    unsafe { __faber_clif_v1_text_test(arena, haystack, needle, 2) }
}

/// Return `1` if `haystack` starts with `prefix`.
///
/// # Safety
///
/// Both handles address well-formed text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_starts_with(
    arena: *const Arena,
    haystack: *const u8,
    prefix: *const u8,
) -> i8 {
    unsafe { __faber_clif_v1_text_test(arena, haystack, prefix, 0) }
}

/// Return `1` if `haystack` ends with `suffix`.
///
/// # Safety
///
/// Both handles address well-formed text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_ends_with(
    arena: *const Arena,
    haystack: *const u8,
    suffix: *const u8,
) -> i8 {
    unsafe { __faber_clif_v1_text_test(arena, haystack, suffix, 1) }
}

/// Uppercase mapping of `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_uppercase(
    arena: *const Arena,
    handle: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_text_map(arena, handle, 0) }
}

/// Lowercase mapping of `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_lowercase(
    arena: *const Arena,
    handle: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_text_map(arena, handle, 1) }
}

/// Trim leading and trailing whitespace from `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_trim(
    arena: *const Arena,
    handle: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_text_map(arena, handle, 2) }
}

/// Return the interval-selected character window of `handle` (supporting inclusive,
/// half-open, and stepped intervals). Returns null if `handle` or `interval` is null.
///
/// # Safety
///
/// `arena` is live, `handle` is null or addresses a well-formed text handle, and
/// `interval` is null or addresses a live interval [`List`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_range(
    arena: *const Arena,
    handle: *const u8,
    interval: *const List,
) -> *const u8 {
    if handle.is_null() || interval.is_null() {
        return std::ptr::null();
    }
    unsafe { __faber_clif_v1_text_range(arena, handle, interval) }
}

/// Character-indexed slice `start..end` of `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_slice(
    arena: *const Arena,
    handle: *const u8,
    start: i64,
    end: i64,
) -> *const u8 {
    unsafe { __faber_clif_v1_text_slice(arena, handle, start, end) }
}

/// Character-indexed suffix slice `start..` of `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_slice_from(
    arena: *const Arena,
    handle: *const u8,
    start: i64,
) -> *const u8 {
    unsafe { __faber_clif_v1_text_slice_from(arena, handle, start) }
}

/// Byte-indexed slice `start..end` of an ASCII text handle.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a well-formed ASCII text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_slice_bytes(
    arena: *const Arena,
    handle: *const u8,
    start: i64,
    end: i64,
) -> *const u8 {
    unsafe { __faber_clif_v1_text_slice_bytes(arena, handle, start, end) }
}

/// Split `handle` by literal `delimiter` into an [`RtArray`] of text handles.
///
/// # Safety
///
/// `arena` is live and both handles address well-formed text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_split(
    arena: *const Arena,
    handle: *const u8,
    delimiter: *const u8,
) -> *mut RtArray {
    let list = unsafe { __faber_clif_v1_text_split(arena, handle, delimiter) };
    arena.put(RtArray {
        elem_tag: TAG_TEXT,
        list,
    })
}

/// Join an [`RtArray`] of text handles with `separator`.
///
/// # Safety
///
/// `arena` is live, `parts` addresses a text [`RtArray`], and `separator` is a text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_join_list(
    arena: *const Arena,
    parts: *const RtArray,
    separator: *const u8,
) -> *const u8 {
    let arr = unsafe { &*parts };
    unsafe { __faber_clif_v1_text_join_list(arena, arr.list, separator) }
}

/// Replace every literal occurrence of `from` in `handle` with `to`.
///
/// # Safety
///
/// `arena` is live and all handles address well-formed text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_replace(
    arena: *const Arena,
    handle: *const u8,
    from: *const u8,
    to: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_text_replace(arena, handle, from, to) }
}

/// Return the character at `index`, trapping on out-of-bounds access.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_index(
    arena: *const Arena,
    handle: *const u8,
    index: i64,
) -> *const u8 {
    unsafe { __faber_clif_v1_text_index(arena, handle, index) }
}

/// Return the character at `index` as a text handle, or null when out of range.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_index_opt(
    arena: *const Arena,
    handle: *const u8,
    index: i64,
) -> *const u8 {
    let present = unsafe { __faber_clif_v1_text_index_opt(arena, handle, index) };
    match unsafe { present.as_ref() } {
        Some(p) => std::ptr::with_exposed_provenance(usize::try_from(p.bits).unwrap_or(0)),
        None => std::ptr::null(),
    }
}

/// Find `needle` at or after character `offset`, writing the index to `*out_idx`.
/// Returns `1` if found, `0` otherwise.
///
/// # Safety
///
/// `arena` is live, both handles are text handles, and `out_idx` is valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_find(
    arena: *const Arena,
    handle: *const u8,
    needle: *const u8,
    offset: i64,
    out_idx: *mut i64,
) -> i8 {
    let present = unsafe { __faber_clif_v1_text_find(arena, handle, needle, offset) };
    if let Some(p) = unsafe { present.as_ref() } {
        unsafe { *out_idx = p.bits };
        1
    } else {
        0
    }
}

/// Three-way compare of two text handles: `-1`, `0`, or `1`.
///
/// # Safety
///
/// Both handles address well-formed text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_cmp(
    arena: *const Arena,
    left: *const u8,
    right: *const u8,
) -> i64 {
    unsafe { __faber_clif_v1_text_cmp(arena, left, right) }
}

/// Split `handle` into an [`RtArray`] of single-scalar text handles.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_chars(
    arena: *const Arena,
    handle: *const u8,
) -> *mut RtArray {
    let list = unsafe { __faber_clif_v1_text_chars(arena, handle) };
    arena.put(RtArray {
        elem_tag: TAG_TEXT,
        list,
    })
}

/// Materialize the UTF-8 bytes of `handle` as an [`RtArray`] of `b8` byte cells.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_bytes_list(
    arena: *const Arena,
    handle: *const u8,
) -> *mut RtArray {
    let bytes = unsafe { text_bytes(handle) };
    let cells: Vec<(i32, i64)> = bytes.iter().map(|&b| (TAG_BITS, i64::from(b))).collect();
    let list = list_new_from(arena, &cells);
    arena.put(RtArray {
        elem_tag: TAG_BITS,
        list,
    })
}

/// Format a 128-bit signed or unsigned integer `(low, high)` as decimal text.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_text_wide(
    arena: *const Arena,
    low: i64,
    high: i64,
    unsigned: i8,
) -> *const u8 {
    if unsigned != 0 {
        let val = (u128::from(high.cast_unsigned()) << 64) | u128::from(low.cast_unsigned());
        text_new(arena, val.to_string().as_bytes())
    } else {
        __faber_clif_v1_text_from_wide(arena, low, high)
    }
}

/// Parse `text` as a signed `i64` with `radix`, writing to `*out_val` and returning `1` on success.
///
/// # Safety
///
/// `arena` is live, `text` is a text handle, and `out_val` is valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_parse_i64_status(
    arena: *const Arena,
    text: *const u8,
    radix: i32,
    out_val: *mut i64,
) -> i8 {
    let val = unsafe { __faber_clif_v1_parse_int(arena, text, radix, i64::MIN, i64::MAX) };
    let status = __faber_clif_v1_parse_status(arena);
    if status == 0 {
        unsafe { *out_val = val };
        1
    } else {
        0
    }
}

/// Parse `text` as an unsigned `u64` with `radix`, writing to `*out_val` and returning `1` on success.
///
/// # Safety
///
/// `arena` is live, `text` is a text handle, and `out_val` is valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_parse_u64_status(
    arena: *const Arena,
    text: *const u8,
    radix: i32,
    out_val: *mut i64,
) -> i8 {
    let val = unsafe { __faber_clif_v1_parse_u64(arena, text, radix) };
    let status = __faber_clif_v1_parse_status(arena);
    if status == 0 {
        unsafe { *out_val = val };
        1
    } else {
        0
    }
}

/// Parse `text` as an `f64`, writing to `*out_val` and returning `1` on success.
///
/// # Safety
///
/// `arena` is live, `text` is a text handle, and `out_val` is valid for writes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_parse_f64_status(
    arena: *const Arena,
    text: *const u8,
    out_val: *mut f64,
) -> i8 {
    let val = unsafe { __faber_clif_v1_parse_f64(arena, text) };
    let status = __faber_clif_v1_parse_status(arena);
    if status == 0 {
        unsafe { *out_val = val };
        1
    } else {
        0
    }
}

/// Convert a length-prefixed byte handle into a UTF-8 text handle (trapping on invalid UTF-8).
///
/// # Safety
///
/// `arena` is live and `handle` is null or addresses a valid `[len: i64, bytes...]` buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_from_bytes(
    arena: *const Arena,
    handle: *const u8,
) -> *const u8 {
    let raw = unsafe { length_prefixed_bytes(handle) };
    if std::str::from_utf8(raw).is_err() {
        exit_contract_trap(
            Trap::Conversion(ConversionTrap::failed("list<b8>", "textus")),
            TrapKind::Conversion,
        );
    }
    text_new(arena, raw)
}

/// Copy a text handle's UTF-8 bytes into an arena-allocated `[len: i64, bytes...]` handle.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_bytes_from_text(
    arena: *const Arena,
    handle: *const u8,
) -> *mut u8 {
    let raw = unsafe { text_bytes(handle) };
    let total = 8usize.saturating_add(raw.len());
    let ptr = arena_ref(arena).alloc_raw(total, 8);
    let len_i64 = i64::try_from(raw.len()).unwrap_or(i64::MAX);
    unsafe {
        std::ptr::write_unaligned(ptr.cast::<i64>(), len_i64);
        if !raw.is_empty() {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), ptr.add(8), raw.len());
        }
    }
    ptr
}

/// Convert a NUL-terminated ASCII pointer into a text handle.
///
/// # Safety
///
/// `arena` is live and `ptr` is null or references a NUL-terminated byte sequence.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_from_ascii(
    arena: *const Arena,
    ptr: *const u8,
) -> *const u8 {
    text_new(arena, unsafe { ascii_bytes(ptr) })
}

/// Convert a text handle into a NUL-terminated ASCII pointer in `arena`.
/// Traps if the text is non-ASCII or contains an embedded NUL byte.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_ascii_from_text(
    arena: *const Arena,
    handle: *const u8,
) -> *mut u8 {
    let raw = unsafe { text_bytes(handle) };
    if raw.iter().any(|&b| b == 0 || b >= 128) {
        exit_contract_trap(
            Trap::Conversion(ConversionTrap::failed("textus", "ascii")),
            TrapKind::Conversion,
        );
    }
    let ptr = arena_ref(arena).alloc_raw(raw.len() + 1, 1);
    unsafe {
        if !raw.is_empty() {
            std::ptr::copy_nonoverlapping(raw.as_ptr(), ptr, raw.len());
        }
        *ptr.add(raw.len()) = 0;
    }
    ptr
}

// ---------------------------------------------------------------------------
// Format specs (`¶ "spec"`), char classification, stdin read-all, and pow
// ---------------------------------------------------------------------------

/// Format a signed/unsigned 128-bit integer `(low, high)` using a validated `¶` spec.
///
/// # Safety
///
/// `arena` is live and `spec` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_format_int_spec(
    arena: *const Arena,
    low: i64,
    high: i64,
    unsigned: i8,
    spec: *const u8,
) -> *const u8 {
    if unsigned != 0 && high < 0 {
        // Unsigned values >= 2^127 need Magnus formatting via `format_spec`.
        let val = (u128::from(high.cast_unsigned()) << 64) | u128::from(low.cast_unsigned());
        let spec_str = text_str(unsafe { text_bytes(spec) });
        if let Ok(crate::format_spec::FormatSpec::Layout(layout)) =
            crate::format_spec::parse_format_spec(&spec_str)
        {
            let big = crate::magnus::Magnus::from_u128(val);
            return text_new(
                arena,
                crate::format_spec::render_magnus(&big, &layout).as_bytes(),
            );
        }
    }
    unsafe { __faber_clif_v1_format_int(arena, low, high, spec) }
}

/// Format an `f64` (or narrowed `f32` when `narrow != 0`) using a validated `¶` spec.
///
/// # Safety
///
/// `arena` is live and `spec` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_format_float_spec(
    arena: *const Arena,
    value: f64,
    narrow: i32,
    spec: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_format_float(arena, value, narrow, spec) }
}

/// Format a text handle using a validated `¶` spec.
///
/// # Safety
///
/// `arena` is live and both handles address well-formed text handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_format_text_spec(
    arena: *const Arena,
    value: *const u8,
    spec: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_format_text(arena, value, spec) }
}

/// Classify a single-scalar text handle.
/// Codes: 0=Digit, 1=Letter, 2=Space, 3=Upper, 4=Lower, 5=Control, 6=Ascii.
///
/// # Safety
///
/// `arena` is live and `ch` addresses a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_char_class(
    arena: *const Arena,
    ch: *const u8,
    kind: i32,
) -> i8 {
    match kind {
        0 => unsafe { __faber_clif_v1_char_is_digit(arena, ch) },
        1 => unsafe { __faber_clif_v1_char_is_letter(arena, ch) },
        2 => unsafe { __faber_clif_v1_char_is_space(arena, ch) },
        3 => unsafe { __faber_clif_v1_char_is_upper(arena, ch) },
        4 => unsafe { __faber_clif_v1_char_is_lower(arena, ch) },
        5 => unsafe { __faber_clif_v1_char_is_control(arena, ch) },
        6 => unsafe { __faber_clif_v1_char_is_ascii(arena, ch) },
        _ => 0,
    }
}

/// Read all of standard input to EOF, returning a text handle or null on empty input.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_read_all(arena: *const Arena) -> *const u8 {
    let present: *const Present = __faber_clif_v1_read_all(arena);
    match unsafe { present.as_ref() } {
        Some(p) => std::ptr::with_exposed_provenance(usize::try_from(p.bits).unwrap_or(0)),
        None => std::ptr::null(),
    }
}

/// IEEE 754 floating-point power (`base.powf(exp)`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_pow_f64(_arena: *const Arena, base: f64, exp: f64) -> f64 {
    base.powf(exp)
}

#[cfg(test)]
#[path = "rt_v1_collections_test.rs"]
mod tests;
