//! Process-global dispatch table for compiled `answer` route trampolines.
//!
//! Each compiled module containing eligible `answer` declarations emits a
//! lightweight C-ABI trampoline and registers it during entry startup via
//! [`__faber_clif_v1_sermo_register_static_route`]. Registration populates the
//! in-process lookup table only; routes are never advertised onto a network
//! socket or mesh unless user code explicitly opts in with `register(route)`.

use std::collections::HashMap;
use std::sync::Mutex;

use crate::arena::ArenaPointer;
use crate::{Arena, List, Map, Present, TAG_BOOL, TAG_LIST, TAG_OPT, TAG_TEXT};

/// C-ABI trampoline signature emitted for each compiled `answer` handler.
///
/// Arguments:
/// - `arena`: active run arena for allocating replies and error strings
/// - `raw_opener`: `*const Present` payload, or null for `none`
/// - `out_reply`: output word receiving either `*const Present` (or `0` for
///   unit/`none`) when returning `0`, or `*const u8` text handle when returning
///   nonzero
///
/// Returns `0` on single-reply success, `2` on generator-stream success (with
/// `out_reply` carrying a boxed `TAG_LIST` of yielded items), and `1` on error.
pub type StaticRouteTrampoline =
    unsafe extern "C" fn(*const Arena, *const Present, *mut i64) -> i32;

static STATIC_ROUTES: Mutex<Option<HashMap<String, StaticRouteTrampoline>>> = Mutex::new(None);

/// Register a compiled `answer` route trampoline for the active execution run.
///
/// # Safety
///
/// `route` addresses `route_len` readable UTF-8 bytes when non-null, and
/// `handler` points to a compiled [`StaticRouteTrampoline`] valid for the run.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_sermo_register_static_route(
    _arena: *const Arena,
    route: *const u8,
    route_len: i64,
    handler: Option<StaticRouteTrampoline>,
) {
    let Ok(length) = usize::try_from(route_len) else {
        return;
    };
    let Some(trampoline) = handler else {
        return;
    };
    if route.is_null() || length == 0 {
        return;
    }
    // SAFETY: caller supplies `route_len` readable bytes.
    let bytes = unsafe { std::slice::from_raw_parts(route, length) };
    let Ok(route_str) = std::str::from_utf8(bytes) else {
        return;
    };
    let mut guard = STATIC_ROUTES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .get_or_insert_with(HashMap::new)
        .insert(route_str.to_owned(), trampoline);
}

/// Clear all registered static route trampolines at run boundaries.
pub(crate) fn reset_static_routes() {
    let mut guard = STATIC_ROUTES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(table) = guard.as_mut() {
        table.clear();
    }
}

/// Whether a compiled `answer` trampoline is registered for `route`.
#[must_use]
pub(crate) fn has_static_route(route: &str) -> bool {
    let guard = STATIC_ROUTES
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard
        .as_ref()
        .is_some_and(|table| table.contains_key(route))
}

/// Unpack `[route, payload]` from the `runtime:invoke_static_route` opener box.
pub(crate) fn unpack_invoke_args(
    arena: *const Arena,
    boxed: *const Present,
) -> Option<(String, *const Present)> {
    // SAFETY: `boxed` is null or a live `Present` from the opener call.
    let present = unsafe { boxed.as_ref() }?;
    if present.tag != TAG_LIST {
        return None;
    }
    // SAFETY: `TAG_LIST` bits point to null or a live runtime `List`.
    let items = unsafe { (present.bits as *const List).as_ref() }?
        .items
        .as_slice();
    let &(mut route_tag, mut route_bits) = items.first()?;
    while route_tag == TAG_OPT {
        if route_bits == 0 {
            return None;
        }
        // SAFETY: non-null `TAG_OPT` carries a live `Present`.
        let inner = unsafe { &*(route_bits as *const Present) };
        route_tag = inner.tag;
        route_bits = inner.bits;
    }
    if route_tag != TAG_TEXT {
        return None;
    }
    // SAFETY: `TAG_TEXT` bits point to a live runtime text handle.
    let route = unsafe { crate::text_str(crate::text_bytes(route_bits as *const u8)).into_owned() };
    let payload = if let Some(&(mut tag, mut bits)) = items.get(1) {
        while tag == TAG_OPT {
            if bits == 0 {
                return Some((route, std::ptr::null()));
            }
            // SAFETY: non-null `TAG_OPT` carries a live `Present`.
            let inner = unsafe { &*(bits as *const Present) };
            tag = inner.tag;
            bits = inner.bits;
        }
        arena.put(Present { tag, bits }) as *const Present
    } else {
        std::ptr::null()
    };
    Some((route, payload))
}

fn set_map_entry(arena: *const Arena, map: *mut Map, key: &str, tag: i32, bits: i64) {
    let key_ptr = crate::text_new(arena, key.as_bytes());
    // SAFETY: `map` is a newly allocated live map in `arena`.
    unsafe {
        crate::__faber_clif_v1_map_set(arena, map, TAG_TEXT, key_ptr as i64, tag, bits);
    }
}

/// Invoke the compiled `answer` trampoline for `route` without holding any runtime locks.
///
/// Returns an arena-allocated `map<string, value>` carrying either:
/// - `{"ok": true, "data": <reply>}` on success, or
/// - `{"ok": false, "error": <message>}` when the route is unregistered or the
///   trampoline returned an error status.
pub(crate) fn invoke_static_route_map(
    arena: *const Arena,
    route: &str,
    raw_payload: *const Present,
) -> *mut Map {
    let trampoline = {
        let guard = STATIC_ROUTES
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.as_ref().and_then(|table| table.get(route).copied())
    };
    let map = crate::__faber_clif_v1_map_new(arena, 0);
    let Some(trampoline) = trampoline else {
        set_map_entry(arena, map, "ok", TAG_BOOL, 0);
        let msg = crate::text_new(arena, b"no_route");
        set_map_entry(arena, map, "error", TAG_TEXT, msg as i64);
        return map;
    };
    let mut out_reply: i64 = 0;
    // SAFETY: trampoline was registered by the compiler for this run's ABI.
    let status = unsafe { trampoline(arena, raw_payload, &raw mut out_reply) };
    if status == 0 || status == 2 {
        set_map_entry(arena, map, "ok", TAG_BOOL, 1);
        set_map_entry(arena, map, "stream", TAG_BOOL, i64::from(status == 2));
        let (mut tag, mut bits) = if out_reply == 0 {
            (TAG_OPT, 0)
        } else {
            // SAFETY: status 0/2 with non-zero `out_reply` yields a live `Present`.
            let present = unsafe { &*(out_reply as *const Present) };
            (present.tag, present.bits)
        };
        while tag == TAG_OPT && bits != 0 {
            // SAFETY: non-null `TAG_OPT` carries a live `Present`.
            let inner = unsafe { &*(bits as *const Present) };
            tag = inner.tag;
            bits = inner.bits;
        }
        set_map_entry(arena, map, "data", tag, bits);
    } else {
        set_map_entry(arena, map, "ok", TAG_BOOL, 0);
        set_map_entry(arena, map, "stream", TAG_BOOL, 0);
        let err_ptr = if out_reply == 0 {
            crate::text_new(arena, b"handler_error")
        } else {
            out_reply as *const u8
        };
        set_map_entry(arena, map, "error", TAG_TEXT, err_ptr as i64);
    }
    map
}
