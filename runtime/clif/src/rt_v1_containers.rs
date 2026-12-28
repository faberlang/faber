//! Regex, match, `Set`, `Ledger`, and container parity `faber-rt-v1` facade exports
//! over `runtime/clif`.
//!
//! Kept in a dedicated module beside `rt_v1.rs` and `rt_v1_collections.rs` so core
//! lifecycle/value facade edits stay minimal and conflict-free.

use crate::arena::{Arena, ArenaPointer};
use crate::list::list_ref;
use crate::map::{
    __faber_clif_v1_ledger_eq, __faber_clif_v1_map_eq, __faber_clif_v1_map_has,
    __faber_clif_v1_map_new, __faber_clif_v1_map_remove, __faber_clif_v1_map_set,
    __faber_clif_v1_set_algebra, __faber_clif_v1_set_subset, __faber_clif_v1_text_from_map,
    map_find,
};
use crate::regex_program::{MatchValue, RegexProgram};
use crate::regex_rt::{
    __faber_clif_v1_match_end, __faber_clif_v1_match_group, __faber_clif_v1_match_named,
    __faber_clif_v1_match_start, __faber_clif_v1_match_text, __faber_clif_v1_regex_compile,
    __faber_clif_v1_regex_error, __faber_clif_v1_regex_find, __faber_clif_v1_regex_find_all,
    __faber_clif_v1_regex_literal, __faber_clif_v1_regex_matches, __faber_clif_v1_regex_replace,
    __faber_clif_v1_regex_replace_each, __faber_clif_v1_regex_split, __faber_clif_v1_regex_text,
    __faber_clif_v1_text_escape,
};
use crate::rt_v1::{RtArray, RtMap, value_kind_to_tag};
use crate::text::text_bytes;
use crate::values::{TAG_MATCH, TAG_TEXT};
use radix_runtime_contract::trap::{TrapKind, exit_status, trap_line};
use std::io::Write;

// ---------------------------------------------------------------------------
// Regex and Match (`RegexProgram`, `MatchValue`)
// ---------------------------------------------------------------------------

/// Compile a regex literal pattern; exits with a conversion trap on invalid syntax.
///
/// # Safety
///
/// `arena` is live and `pattern` addresses a live runtime text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_regex_literal_1_ptr_to_ptr(
    arena: *const Arena,
    pattern: *const u8,
) -> *const RegexProgram {
    unsafe { __faber_clif_v1_regex_literal(arena, pattern) }
}

/// Compile a dynamic regex pattern; returns null on failure (details via [`__faber_rt_v1_last_regex_error`]).
///
/// # Safety
///
/// `arena` is live and `pattern` addresses a live runtime text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_regex_from_text(
    arena: *const Arena,
    pattern: *const u8,
) -> *const RegexProgram {
    unsafe { __faber_clif_v1_regex_compile(arena, pattern) }
}

/// Return the error text from the most recent failed [`__faber_rt_v1_regex_from_text`].
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_last_regex_error(arena: *const Arena) -> *const u8 {
    __faber_clif_v1_regex_error(arena)
}

/// Return `1` if `regex` matches anywhere in `text`, else `0`.
///
/// # Safety
///
/// `arena`, `regex`, and `text` are live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_regex_matches(
    arena: *const Arena,
    regex: *const RegexProgram,
    text: *const u8,
) -> i8 {
    unsafe { __faber_clif_v1_regex_matches(arena, regex, text) }
}

/// Find the leftmost-first match, returning its [`MatchValue`] pointer or null.
///
/// # Safety
///
/// `arena`, `regex`, and `text` are live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_regex_find(
    arena: *const Arena,
    regex: *const RegexProgram,
    text: *const u8,
) -> *const MatchValue {
    let present = unsafe { __faber_clif_v1_regex_find(arena, regex, text) };
    let Some(p) = (unsafe { present.as_ref() }) else {
        return std::ptr::null();
    };
    std::ptr::without_provenance(usize::try_from(p.bits).unwrap_or(0))
}

/// Find all non-overlapping matches as an [`RtArray`] of [`MatchValue`] pointers.
///
/// # Safety
///
/// `arena`, `regex`, and `text` are live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_regex_find_all(
    arena: *const Arena,
    regex: *const RegexProgram,
    text: *const u8,
) -> *mut RtArray {
    let list = unsafe { __faber_clif_v1_regex_find_all(arena, regex, text) };
    arena.put(RtArray {
        elem_tag: TAG_MATCH,
        list,
    })
}

/// Split `text` on every match of `regex`, returning an [`RtArray`] of text handles.
///
/// # Safety
///
/// `arena`, `regex`, and `text` are live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_regex_split(
    arena: *const Arena,
    regex: *const RegexProgram,
    text: *const u8,
) -> *mut RtArray {
    let list = unsafe { __faber_clif_v1_regex_split(arena, regex, text) };
    arena.put(RtArray {
        elem_tag: TAG_TEXT,
        list,
    })
}

/// Replace every match of `regex` in `text` with literal `replacement`.
///
/// # Safety
///
/// `arena`, `regex`, `text`, and `replacement` are live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_regex_replace(
    arena: *const Arena,
    regex: *const RegexProgram,
    text: *const u8,
    replacement: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_regex_replace(arena, regex, text, replacement) }
}

/// Replace the `i`-th match of `regex` in `text` with the `i`-th text in `replacements`.
///
/// # Safety
///
/// `arena`, `regex`, `text`, and `replacements` are live, and `replacements` holds texts.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_regex_replace_each(
    arena: *const Arena,
    regex: *const RegexProgram,
    text: *const u8,
    replacements: *const RtArray,
) -> *const u8 {
    let list = unsafe { &*replacements }.list;
    unsafe { __faber_clif_v1_regex_replace_each(arena, regex, text, list) }
}

/// Return the source pattern text of `regex`.
///
/// # Safety
///
/// `arena` and `regex` are live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_regex_get_text(
    arena: *const Arena,
    regex: *const RegexProgram,
) -> *const u8 {
    unsafe { __faber_clif_v1_regex_text(arena, regex) }
}

/// Escape `text` so it matches literally in a regex pattern.
///
/// # Safety
///
/// `arena` and `text` are live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_text_escape(
    arena: *const Arena,
    text: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_text_escape(arena, text) }
}

/// Return the matched slice text of `value`.
///
/// # Safety
///
/// `arena` and `value` are live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_match_text(
    arena: *const Arena,
    value: *const MatchValue,
) -> *const u8 {
    unsafe { __faber_clif_v1_match_text(arena, value) }
}

/// Return the code-point start offset of `value`.
///
/// # Safety
///
/// `arena` and `value` are live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_match_start(
    arena: *const Arena,
    value: *const MatchValue,
) -> i64 {
    unsafe { __faber_clif_v1_match_start(arena, value) }
}

/// Return the code-point end offset of `value`.
///
/// # Safety
///
/// `arena` and `value` are live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_match_end(
    arena: *const Arena,
    value: *const MatchValue,
) -> i64 {
    unsafe { __faber_clif_v1_match_end(arena, value) }
}

/// Read capture group `index` from `value`, returning a text handle or null.
///
/// # Safety
///
/// `arena` and `value` are live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_match_group(
    arena: *const Arena,
    value: *const MatchValue,
    index: i64,
) -> *const u8 {
    let present = unsafe { __faber_clif_v1_match_group(arena, value, index) };
    let Some(p) = (unsafe { present.as_ref() }) else {
        return std::ptr::null();
    };
    std::ptr::without_provenance(usize::try_from(p.bits).unwrap_or(0))
}

/// Read named capture group `name` from `value`, returning a text handle or null.
///
/// # Safety
///
/// `arena`, `value`, and `name` are live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_match_named(
    arena: *const Arena,
    value: *const MatchValue,
    name: *const u8,
) -> *const u8 {
    let present = unsafe { __faber_clif_v1_match_named(arena, value, name) };
    let Some(p) = (unsafe { present.as_ref() }) else {
        return std::ptr::null();
    };
    std::ptr::without_provenance(usize::try_from(p.bits).unwrap_or(0))
}

// ---------------------------------------------------------------------------
// Set, Ledger, and Map parity (`RtMap`)
// ---------------------------------------------------------------------------

/// Create a new empty `Set` wrapped in [`RtMap`] with element kind `elem_kind`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_set_new(arena: *const Arena, elem_kind: i32) -> *mut RtMap {
    let map = __faber_clif_v1_map_new(arena, 1);
    arena.put(RtMap {
        key_tag: value_kind_to_tag(elem_kind),
        val_tag: 0,
        map,
        key_desc: std::ptr::null(),
        key_desc_required: false,
    })
}

/// Insert `elem` into `handle` (no-op if already present) and return `handle`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live set [`RtMap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_set_add(
    arena: *const Arena,
    handle: *mut RtMap,
    elem: i64,
) -> *mut RtMap {
    let set = unsafe { &*handle };
    if set.key_desc_required {
        unsafe { crate::rt_v1::rt_map_set_desc(arena, set, elem, 0, 0) };
    } else {
        unsafe { __faber_clif_v1_map_set(arena, set.map, set.key_tag, elem, 0, 0) };
    }
    handle
}

/// Return `1` if `elem` is in set `handle`, else `0`.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live set [`RtMap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_set_contains(
    arena: *const Arena,
    handle: *const RtMap,
    elem: i64,
) -> i8 {
    let set = unsafe { &*handle };
    if set.key_desc_required {
        let inner = unsafe { &*set.map };
        return i8::from(
            unsafe { crate::rt_v1::rt_map_find_desc(inner, set.key_desc, elem) }.is_some(),
        );
    }
    unsafe { __faber_clif_v1_map_has(arena, set.map, set.key_tag, elem) }
}

/// Remove `elem` from set `handle`, returning `1` if it was present.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live set [`RtMap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_set_delete(
    arena: *const Arena,
    handle: *mut RtMap,
    elem: i64,
) -> i8 {
    let set = unsafe { &*handle };
    if set.key_desc_required {
        return unsafe { crate::rt_v1::rt_map_remove_desc(set, elem) };
    }
    unsafe { __faber_clif_v1_map_remove(arena, set.map, set.key_tag, elem) }
}

/// Set algebra returning a fresh set [`RtMap`]:
/// `0` union, `1` intersection, `2` difference, `3` symmetric difference.
///
/// # Safety
///
/// `arena`, `left`, and `right` are live set [`RtMap`] handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_set_algebra(
    arena: *const Arena,
    left: *const RtMap,
    right: *const RtMap,
    op: i32,
) -> *mut RtMap {
    let l = unsafe { &*left };
    let r = unsafe { &*right };
    let map = unsafe { __faber_clif_v1_set_algebra(arena, l.map, r.map, op) };
    arena.put(RtMap {
        key_tag: l.key_tag,
        val_tag: 0,
        map,
        key_desc: l.key_desc,
        key_desc_required: l.key_desc_required,
    })
}

/// Set relation check: `0` subset, `1` superset, `2` strict subset, `3` strict superset.
///
/// # Safety
///
/// `arena`, `left`, and `right` are live set [`RtMap`] handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_set_subset(
    arena: *const Arena,
    left: *const RtMap,
    right: *const RtMap,
    mode: i32,
) -> i8 {
    let l = unsafe { &*left };
    let r = unsafe { &*right };
    unsafe { __faber_clif_v1_set_subset(arena, l.map, r.map, mode) }
}

/// Return `1` if sets `left` and `right` share no elements, else `0`.
///
/// # Safety
///
/// `arena`, `left`, and `right` are live set [`RtMap`] handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_set_disjoint(
    _arena: *const Arena,
    left: *const RtMap,
    right: *const RtMap,
) -> i8 {
    let l = unsafe { &*(*left).map };
    let r = unsafe { &*(*right).map };
    i8::from(
        !l.entries
            .iter()
            .any(|&(kt, kv, _, _)| map_find(r, kt, kv).is_some()),
    )
}

/// Duplicate a set [`RtMap`] preserving element tag and set semantics.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live set [`RtMap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_set_duplicate(
    arena: *const Arena,
    handle: *const RtMap,
) -> *mut RtMap {
    let src = unsafe { &*handle };
    let src_map = unsafe { &*src.map };
    let cloned = __faber_clif_v1_map_new(arena, 1);
    for &(kt, kv, vt, vv) in src_map.entries.iter() {
        unsafe { __faber_clif_v1_map_set(arena, cloned, kt, kv, vt, vv) };
    }
    arena.put(RtMap {
        key_tag: src.key_tag,
        val_tag: 0,
        map: cloned,
        key_desc: src.key_desc,
        key_desc_required: src.key_desc_required,
    })
}

/// Create a new empty insertion-ordered `Ledger` wrapped in [`RtMap`].
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_ledger_new(
    arena: *const Arena,
    key_kind: i32,
    val_kind: i32,
) -> *mut RtMap {
    let map = __faber_clif_v1_map_new(arena, 2);
    arena.put(RtMap {
        key_tag: value_kind_to_tag(key_kind),
        val_tag: value_kind_to_tag(val_kind),
        map,
        key_desc: std::ptr::null(),
        key_desc_required: false,
    })
}

/// Order-insensitive equality for two maps or sets wrapped in [`RtMap`].
///
/// # Safety
///
/// `arena`, `left`, and `right` are live [`RtMap`] handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_map_eq(
    arena: *const Arena,
    left: *const RtMap,
    right: *const RtMap,
) -> i8 {
    let l = unsafe { &*left };
    let r = unsafe { &*right };
    unsafe { __faber_clif_v1_map_eq(arena, l.map, r.map) }
}

/// Insertion-order-sensitive equality for two ledgers wrapped in [`RtMap`].
///
/// # Safety
///
/// `arena`, `left`, and `right` are live ledger [`RtMap`] handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_ledger_eq(
    arena: *const Arena,
    left: *const RtMap,
    right: *const RtMap,
) -> i8 {
    let l = unsafe { &*left };
    let r = unsafe { &*right };
    unsafe { __faber_clif_v1_ledger_eq(arena, l.map, r.map) }
}

/// Format a map, ledger, or set [`RtMap`] as a text handle.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtMap`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_map_text(
    arena: *const Arena,
    handle: *const RtMap,
    dynamic: i32,
) -> *const u8 {
    let m = unsafe { &*handle };
    unsafe { __faber_clif_v1_text_from_map(arena, m.map, dynamic) }
}

/// Convert an [`RtArray`] into a fresh set [`RtMap`], deduplicating elements.
///
/// # Safety
///
/// `arena` is live and `handle` addresses a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_list_to_set(
    arena: *const Arena,
    handle: *const RtArray,
) -> *mut RtMap {
    let arr = unsafe { &*handle };
    let list = unsafe { list_ref(arr.list) };
    let map = __faber_clif_v1_map_new(arena, 1);
    for &(tag, bits) in list.items.iter() {
        unsafe { __faber_clif_v1_map_set(arena, map, tag, bits, 0, 0) };
    }
    arena.put(RtMap {
        key_tag: arr.elem_tag,
        val_tag: 0,
        map,
        key_desc: std::ptr::null(),
        key_desc_required: false,
    })
}

/// Report a ranged/bounded container bound violation and exit with a conversion trap.
///
/// # Safety
///
/// `message` is null or addresses a live runtime text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_bounded_range_trap(
    _arena: *const Arena,
    message: *const u8,
) -> ! {
    let text = if message.is_null() {
        "bounded container length out of range".to_owned()
    } else {
        String::from_utf8_lossy(unsafe { text_bytes(message) }).into_owned()
    };
    let line = trap_line(&text);
    crate::flush();
    let mut stderr = std::io::stderr().lock();
    if writeln!(stderr, "{line}").is_ok() {
        drop(stderr.flush());
    }
    std::process::exit(exit_status(TrapKind::Conversion));
}

#[cfg(test)]
#[path = "rt_v1_containers_test.rs"]
mod rt_v1_containers_test;
