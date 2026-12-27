//! Lifecycle, child-arena, recursion-depth, eligibility-scope, and resumable
//! producer `faber-rt-v1` facade exports over `runtime/clif`.
//!
//! Kept in a dedicated module beside `rt_v1.rs`, `rt_v1_collections.rs`, and
//! `rt_v1_containers.rs` so core facade edits stay minimal and conflict-free.

use std::cell::Cell;
use std::ffi::c_void;

use crate::arena::{Arena, ArenaPointer};
use crate::list::List;
use crate::map::Map;
use crate::producer::{
    __faber_clif_v1_producer_fail, __faber_clif_v1_producer_finish, __faber_clif_v1_producer_next,
    __faber_clif_v1_producer_start, __faber_clif_v1_producer_yield, ProducerFn,
};
use crate::promote::promote_to_arena;
use crate::regex_program::{MatchValue, RegexProgram};
use crate::rt_v1::{RtArray, RtMap};
use crate::values::{Present, TAG_INS, TAG_LEDGER, TAG_LIST, TAG_MAP, TAG_TEXT};
use crate::{
    __faber_clif_v1_arena_detach, __faber_clif_v1_arena_enter, __faber_clif_v1_arena_promote,
    __faber_clif_v1_arena_release, __faber_clif_v1_call_enter, __faber_clif_v1_call_leave,
};

// Mirrors `radix_abi::PROMOTE_KIND_*` (runtime crates cannot depend on `radix-abi`).
pub(crate) const PROMOTE_KIND_PASSTHROUGH: i32 = 0;
pub(crate) const PROMOTE_KIND_TEXT: i32 = 1;
pub(crate) const PROMOTE_KIND_BYTES: i32 = 2;
pub(crate) const PROMOTE_KIND_ARRAY: i32 = 3;
pub(crate) const PROMOTE_KIND_MAP: i32 = 4;
pub(crate) const PROMOTE_KIND_LEDGER: i32 = 5;
pub(crate) const PROMOTE_KIND_SET: i32 = 6;
pub(crate) const PROMOTE_KIND_REGEX: i32 = 7;
pub(crate) const PROMOTE_KIND_MATCH: i32 = 8;
pub(crate) const PROMOTE_KIND_VALUE: i32 = 9;
pub(crate) const PROMOTE_KIND_INSTANS: i32 = 10;

thread_local! {
    /// Active nesting depth of `do eligible` (`fac idonea`) scopes on this thread.
    static ELIGIBILITY_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Current active `do eligible` nesting depth on this thread.
#[must_use]
pub fn eligibility_depth() -> usize {
    ELIGIBILITY_DEPTH.with(Cell::get)
}

// ---------------------------------------------------------------------------
// Recursion-depth guards
// ---------------------------------------------------------------------------

/// Enter a Faber frame, enforcing the run-local recursion depth limit.
///
/// # Safety
///
/// `arena` is the current run's live root arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_call_enter(arena: *const Arena) {
    unsafe { __faber_clif_v1_call_enter(arena) };
}

/// Leave a Faber frame, decrementing the run-local recursion depth counter.
///
/// # Safety
///
/// `arena` is live and this frame has a matching [`__faber_rt_v1_call_enter`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_call_leave(arena: *const Arena) {
    unsafe { __faber_clif_v1_call_leave(arena) };
}

// ---------------------------------------------------------------------------
// Child arena lifecycle
// ---------------------------------------------------------------------------

/// Enter a pooled child arena scope on `arena`, returning the previous active pointer.
///
/// # Safety
///
/// `arena` is the current run's live root arena.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_arena_enter(arena: *const Arena) -> *const Arena {
    unsafe { __faber_clif_v1_arena_enter(arena) }
}

/// Restore `arena.active` to `prev` and return the detached child arena pointer.
///
/// # Safety
///
/// `arena` is the current run's live root arena and `prev` came from the matching
/// [`__faber_rt_v1_arena_enter`] call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_arena_detach(
    arena: *const Arena,
    prev: *const Arena,
) -> *const Arena {
    unsafe { __faber_clif_v1_arena_detach(arena, prev) }
}

/// Promote a handle encoded as `bits` out of detached `child` into `arena`'s active parent.
///
/// Handles `faber-rt-v1` wrapper types (`RtArray`, `RtMap`, length-prefixed bytes,
/// `Present` values) cleanly without confusing them with raw `runtime/clif` layouts.
/// Static/parent-owned pointers are returned untouched in O(1).
///
/// # Safety
///
/// `arena` and detached `child` are live single-threaded arenas from the matching
/// enter/detach sequence.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_arena_promote(
    arena: *const Arena,
    child: *const Arena,
    kind: i32,
    bits: i64,
) -> i64 {
    if kind == PROMOTE_KIND_PASSTHROUGH || child.is_null() || bits == 0 {
        return bits;
    }
    let child_arena = unsafe { &*child };
    let ptr = bits as *const u8;
    if !child_arena.owns_ptr(ptr) {
        return bits;
    }
    match kind {
        PROMOTE_KIND_TEXT => unsafe { __faber_clif_v1_arena_promote(arena, child, TAG_TEXT, bits) },
        PROMOTE_KIND_BYTES => {
            let len = unsafe { std::ptr::read_unaligned(ptr.cast::<i64>()) };
            let payload_len = usize::try_from(len.max(0)).unwrap_or(0);
            let total = size_of::<i64>().saturating_add(payload_len);
            let dst = crate::arena::arena_ref(arena).alloc_raw(total, align_of::<i64>());
            unsafe { std::ptr::copy_nonoverlapping(ptr, dst, total) };
            dst.addr() as i64
        }
        PROMOTE_KIND_ARRAY => {
            let src = unsafe { &*(ptr.cast::<RtArray>()) };
            let list_bits = if src.list.is_null() {
                0
            } else {
                unsafe {
                    __faber_clif_v1_arena_promote(arena, child, TAG_LIST, src.list.addr() as i64)
                }
            };
            let new_list =
                std::ptr::without_provenance_mut::<List>(usize::try_from(list_bits).unwrap_or(0));
            let promoted = arena.put(RtArray {
                elem_tag: src.elem_tag,
                list: new_list,
            });
            promoted.addr() as i64
        }
        PROMOTE_KIND_MAP | PROMOTE_KIND_SET => {
            let src = unsafe { &*(ptr.cast::<RtMap>()) };
            let map_bits = if src.map.is_null() {
                0
            } else {
                unsafe {
                    __faber_clif_v1_arena_promote(arena, child, TAG_MAP, src.map.addr() as i64)
                }
            };
            let new_map =
                std::ptr::without_provenance_mut::<Map>(usize::try_from(map_bits).unwrap_or(0));
            let promoted = arena.put(RtMap {
                key_tag: src.key_tag,
                val_tag: src.val_tag,
                map: new_map,
                key_desc: src.key_desc,
                key_desc_required: src.key_desc_required,
            });
            promoted.addr() as i64
        }
        PROMOTE_KIND_LEDGER => {
            let src = unsafe { &*(ptr.cast::<RtMap>()) };
            let map_bits = if src.map.is_null() {
                0
            } else {
                unsafe {
                    __faber_clif_v1_arena_promote(arena, child, TAG_LEDGER, src.map.addr() as i64)
                }
            };
            let new_map =
                std::ptr::without_provenance_mut::<Map>(usize::try_from(map_bits).unwrap_or(0));
            let promoted = arena.put(RtMap {
                key_tag: src.key_tag,
                val_tag: src.val_tag,
                map: new_map,
                key_desc: src.key_desc,
                key_desc_required: src.key_desc_required,
            });
            promoted.addr() as i64
        }
        PROMOTE_KIND_REGEX => {
            let src = unsafe { &*(ptr.cast::<RegexProgram>()) };
            match RegexProgram::compile(src.pattern()) {
                Ok(rebuilt) => arena.put_drop(rebuilt).addr() as i64,
                Err(_) => bits,
            }
        }
        PROMOTE_KIND_MATCH => {
            let src = unsafe { &*(ptr.cast::<MatchValue>()) };
            arena.put_drop(src.clone()).addr() as i64
        }
        PROMOTE_KIND_VALUE => {
            let src = unsafe { &*(ptr.cast::<Present>()) };
            let promoted_bits = promote_to_arena(arena, child, src.tag, src.bits);
            let out = arena.put(Present {
                tag: src.tag,
                bits: promoted_bits,
            });
            out.addr() as i64
        }
        PROMOTE_KIND_INSTANS => unsafe {
            __faber_clif_v1_arena_promote(arena, child, TAG_INS, bits)
        },
        _ => unsafe { __faber_clif_v1_arena_promote(arena, child, kind, bits) },
    }
}

/// Reset detached `child` and return it to `arena`'s child pool.
///
/// # Safety
///
/// `arena` is live and `child` came from the matching [`__faber_rt_v1_arena_detach`] call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_arena_release(arena: *const Arena, child: *const Arena) {
    unsafe { __faber_clif_v1_arena_release(arena, child) };
}

// ---------------------------------------------------------------------------
// Resumable producers (lazy generators)
// ---------------------------------------------------------------------------

/// Start a resumable producer running `body(env)` on its own thread.
///
/// # Safety
///
/// `body` is null or a valid [`ProducerFn`] code pointer that stays live for the
/// producer's lifetime, and `env` remains valid until the producer finishes or errors.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_producer_start(
    arena: *const Arena,
    body: *const u8,
    env: *mut u8,
) -> i64 {
    if body.is_null() {
        return 0;
    }
    let producer: ProducerFn = unsafe { std::mem::transmute::<*const u8, ProducerFn>(body) };
    unsafe { __faber_clif_v1_producer_start(arena, Some(producer), env.cast::<c_void>()) }
}

/// Resume a producer one step, writing the yielded value or error payload to `value`.
///
/// Returns `1` on yield, `0` on normal completion or invalid handle, and `-1` on error.
///
/// # Safety
///
/// `value` is null or addresses a writable `i64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_producer_next(
    arena: *const Arena,
    handle: i64,
    value: *mut i64,
) -> i8 {
    unsafe { __faber_clif_v1_producer_next(arena, handle, value) }
}

/// Hand one yielded value from inside a producer body and wait for resume or cancel.
///
/// Returns `1` when resumed, `-1` when cancelled, or `0` when called outside a producer.
///
/// # Safety
///
/// Safe to call from any thread; returns `0` if no producer context is active.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_producer_yield(arena: *const Arena, value: i64) -> i8 {
    unsafe { __faber_clif_v1_producer_yield(arena, value) }
}

/// Record an explicit error payload on the current producer thread before returning.
///
/// # Safety
///
/// Safe to call from any thread; no-op outside a producer context.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_producer_fail(arena: *const Arena, payload: i64) {
    unsafe { __faber_clif_v1_producer_fail(arena, payload) };
}

/// Cancel an abandoned producer, release its handle, and join its OS thread.
///
/// # Safety
///
/// Safe to call with any handle; unknown or already finished handles are no-ops.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_producer_finish(arena: *const Arena, handle: i64) {
    unsafe { __faber_clif_v1_producer_finish(arena, handle) };
}

// ---------------------------------------------------------------------------
// Eligibility scopes (`do eligible` / `fac idonea`)
// ---------------------------------------------------------------------------

/// Push one active `do eligible` execution permission scope on this thread.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_eligibility_enter(_arena: *const Arena) {
    ELIGIBILITY_DEPTH.with(|depth| {
        depth.set(depth.get().saturating_add(1));
    });
}

/// Pop the innermost active `do eligible` execution permission scope on this thread.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_eligibility_exit(_arena: *const Arena) {
    ELIGIBILITY_DEPTH.with(|depth| {
        depth.set(depth.get().saturating_sub(1));
    });
}

#[cfg(test)]
#[path = "rt_v1_lifecycle_test.rs"]
mod rt_v1_lifecycle_test;
