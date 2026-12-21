//! Versioned `faber-rt-v1` provider dispatch, argv capture, and checked CLI entry adapters.
//!
//! These exports sit beside [`crate::rt_v1`] so `radix-lir-lower`'s `provider` lowering can
//! invoke `faber-leaf` routes via `sermo`, capture process arguments as an [`RtArray`] of text
//! handles, and unpack checked CLI entry records produced by [`crate::cli_entry`] into inline
//! physical LIR stack layouts without duplicating runtime logic or global state.

use crate::arena::{Arena, ArenaPointer};
use crate::cli_entry::{
    __faber_clif_v1_cli_dispatch, __faber_clif_v1_cli_entry_record,
    __faber_clif_v1_cli_subcommand_record,
};
use crate::list::{__faber_clif_v1_list_new, List, list_new_from, list_ref};
use crate::rt_v1::{RtArray, value_kind_to_tag};
use crate::sermo::{
    __faber_clif_v1_sermo_close, __faber_clif_v1_sermo_close_error, __faber_clif_v1_sermo_failed,
    __faber_clif_v1_sermo_materialize_f64, __faber_clif_v1_sermo_materialize_i8,
    __faber_clif_v1_sermo_materialize_i64, __faber_clif_v1_sermo_materialize_text,
    __faber_clif_v1_sermo_materialize_valor, __faber_clif_v1_sermo_open,
    __faber_clif_v1_sermo_set_opener_valor,
};
use crate::text::{text_bytes, text_str};
use crate::values::{Present, Record, TAG_BITS, TAG_INT, TAG_LIST, TAG_OPT, TAG_TEXT};
use crate::{__faber_clif_v1_cli_help, __faber_clif_v1_entry_args};

/// Read `(tag, bits)` from a CLIF [`Record`]'s lexically sorted field slot.
unsafe fn record_cell(record: *const Record, slot: i64) -> Option<(i32, i64)> {
    let record = unsafe { record.as_ref()? };
    let index = usize::try_from(slot).ok()?;
    let field = record.fields.get(index)?;
    Some((field.tag, field.bits))
}

/// Unwrap a `TAG_OPT` record slot into its present `(tag, bits)` cell.
unsafe fn record_opt_cell(record: *const Record, slot: i64) -> Option<(i32, i64)> {
    let (tag, bits) = unsafe { record_cell(record, slot)? };
    if tag != TAG_OPT {
        return None;
    }
    let present = unsafe { (bits as *const Present).as_ref()? };
    Some((present.tag, present.bits))
}

/// Open a `sermo` conversation for `route_text`, attach `args` (when non-null) as a positional
/// opener list, run `materialize`, fail-closed trap on any unknown route or leaf fault, and close
/// the conversation slot before returning.
unsafe fn with_provider_channel<R>(
    arena: *const Arena,
    route_text: *const u8,
    args: *const RtArray,
    materialize: impl FnOnce(*const Arena, i64) -> R,
) -> R {
    if route_text.is_null() {
        crate::exact_trap("provider call missing route");
    }
    let bytes = unsafe { text_bytes(route_text) };
    let route_label = String::from_utf8_lossy(bytes).into_owned();
    let Ok(len) = i64::try_from(bytes.len()) else {
        crate::exact_trap("provider route length overflow");
    };
    let handle = unsafe { __faber_clif_v1_sermo_open(arena, bytes.as_ptr(), len) };
    if handle == 0 {
        crate::exact_trap(&format!("unknown provider route {route_label:?}"));
    }
    if let Some(arr) = unsafe { args.as_ref() } {
        let list = unsafe { list_ref(arr.list) };
        let len = list.items.len();
        if len == 1
            && let Some((TAG_OPT, bits)) = list.items.get(0)
            && bits != 0
        {
            // Match CLIF's single-argument opener shape so `faber:echo` and unary leaves do not
            // observe a synthetic 1-element list wrapper (`echo_list`).
            unsafe {
                __faber_clif_v1_sermo_set_opener_valor(arena, handle, bits as *const Present)
            };
        } else if len > 0 {
            let opener = Present {
                tag: TAG_LIST,
                bits: arr.list as i64,
            };
            unsafe {
                __faber_clif_v1_sermo_set_opener_valor(arena, handle, std::ptr::from_ref(&opener))
            };
        }
    }
    let result = materialize(arena, handle);
    let failed = __faber_clif_v1_sermo_failed(arena, handle) != 0;
    let _closed = __faber_clif_v1_sermo_close(arena, handle);
    if failed {
        let err_ptr = __faber_clif_v1_sermo_close_error(arena, handle);
        let msg = if err_ptr.is_null() {
            String::new()
        } else {
            unsafe { text_str(text_bytes(err_ptr)).into_owned() }
        };
        if msg.is_empty() {
            crate::exact_trap(&format!("provider route {route_label:?} failed"));
        } else {
            crate::exact_trap(&msg);
        }
    }
    result
}

// ---------------------------------------------------------------------------
// Process arguments & CLI entry helpers
// ---------------------------------------------------------------------------

/// Return captured process arguments as an arena-owned [`RtArray`] of text handles.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_arguments(arena: *const Arena) -> *mut RtArray {
    let list = __faber_clif_v1_entry_args(arena);
    arena.put(RtArray {
        elem_tag: TAG_TEXT,
        list,
    })
}

/// Emit generated `--help` text and return `1` when captured arguments ask for `-h` or `--help`
/// before `--`; otherwise return `0`.
///
/// # Safety
///
/// `text_pointer` addresses `text_length` readable UTF-8 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_cli_help(
    arena: *const Arena,
    text_pointer: *const u8,
    text_length: i64,
) -> i32 {
    unsafe { __faber_clif_v1_cli_help(arena, text_pointer, text_length) }
}

/// Select the zero-based subcommand index from the compiler's native CLI dispatch descriptor.
///
/// # Safety
///
/// `descriptor` addresses `length` readable bytes of the compiler-owned route descriptor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_cli_dispatch(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
) -> i64 {
    unsafe { __faber_clif_v1_cli_dispatch(arena, descriptor, length) }
}

/// Parse captured process arguments into an arena-owned CLIF [`Record`].
///
/// # Safety
///
/// `arena` is live and `descriptor` addresses `length` readable bytes of the CLI descriptor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_cli_entry_record(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
) -> *mut Record {
    unsafe { __faber_clif_v1_cli_entry_record(arena, descriptor, length) }
}

/// Parse captured process arguments after consuming the selected subcommand token.
///
/// # Safety
///
/// `arena` is live and `descriptor` addresses `length` readable bytes of the CLI descriptor.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_cli_subcommand_record(
    arena: *const Arena,
    descriptor: *const u8,
    length: i64,
) -> *mut Record {
    unsafe { __faber_clif_v1_cli_subcommand_record(arena, descriptor, length) }
}

/// Return the CLIF cell tag of sorted field `slot` in `record` (or `-1` if null/out-of-bounds).
///
/// # Safety
///
/// `record` is null or addresses a live [`Record`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_cli_record_field_tag(
    _arena: *const Arena,
    record: *const Record,
    slot: i64,
) -> i32 {
    unsafe { record_cell(record, slot) }.map_or(-1, |(tag, _)| tag)
}

/// Return the raw cell bits of sorted field `slot` in `record` (or `0` if null/out-of-bounds).
///
/// # Safety
///
/// `record` is null or addresses a live [`Record`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_cli_record_field_bits(
    _arena: *const Arena,
    record: *const Record,
    slot: i64,
) -> i64 {
    unsafe { record_cell(record, slot) }.map_or(0, |(_, bits)| bits)
}

/// Return the inner cell tag of a present `TAG_OPT` field at `slot` (or `-1` when absent/invalid).
///
/// # Safety
///
/// `record` is null or addresses a live [`Record`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_cli_record_field_opt_tag(
    _arena: *const Arena,
    record: *const Record,
    slot: i64,
) -> i32 {
    unsafe { record_opt_cell(record, slot) }.map_or(-1, |(tag, _)| tag)
}

/// Return the inner cell bits of a present `TAG_OPT` field at `slot` (or `0` when absent/invalid).
///
/// # Safety
///
/// `record` is null or addresses a live [`Record`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_cli_record_field_opt_bits(
    _arena: *const Arena,
    record: *const Record,
    slot: i64,
) -> i64 {
    unsafe { record_opt_cell(record, slot) }.map_or(0, |(_, bits)| bits)
}

/// Materialize a `TAG_LIST` (or present `TAG_OPT` containing a `TAG_LIST`) of byte cells into an
/// arena-owned 8-byte-aligned `[len: i64 (LE), raw_bytes...]` handle matching `HandleKind::Bytes`.
///
/// # Safety
///
/// `arena` is live and `record` is null or addresses a live [`Record`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_cli_record_field_bytes(
    arena: *const Arena,
    record: *const Record,
    slot: i64,
) -> *const u8 {
    let cell = unsafe { record_opt_cell(record, slot).or_else(|| record_cell(record, slot)) };
    let mut payload = Vec::new();
    if let Some((TAG_LIST, bits)) = cell
        && bits != 0
    {
        let list = unsafe { list_ref(bits as *const List) };
        for i in 0..list.items.len() {
            if let Some((item_tag, item_bits)) = list.items.get(i)
                && (item_tag == TAG_BITS || item_tag == TAG_INT)
                && let Ok(byte) = u8::try_from(item_bits)
            {
                payload.push(byte);
            }
        }
    }
    let len = i64::try_from(payload.len()).unwrap_or(i64::MAX);
    let total = 8 + payload.len();
    let Some(arena_ref) = (unsafe { arena.as_ref() }) else {
        return std::ptr::null();
    };
    let dst = arena_ref.alloc_raw(total, 8);
    unsafe {
        std::ptr::copy_nonoverlapping(len.to_le_bytes().as_ptr(), dst, 8);
        if !payload.is_empty() {
            std::ptr::copy_nonoverlapping(payload.as_ptr(), dst.add(8), payload.len());
        }
    }
    dst.cast_const()
}

/// Wrap a `TAG_LIST` (or present `TAG_OPT` containing a `TAG_LIST`) cell at `slot` into an
/// arena-owned [`RtArray`] tagged with `elem_kind` (`VALUE_KIND_*`). Nested `TAG_LIST` elements
/// under `VALUE_KIND_PTR` (7) are wrapped into arena-owned byte [`RtArray`] handles so
/// `list<list<b8>>` rest operands expose inner arrays directly. Returns an empty [`RtArray`] when
/// absent or not a list.
///
/// # Safety
///
/// `arena` is live and `record` is null or addresses a live [`Record`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_cli_record_field_array(
    arena: *const Arena,
    record: *const Record,
    slot: i64,
    elem_kind: i32,
) -> *mut RtArray {
    const VALUE_KIND_PTR: i32 = 7;

    let cell = unsafe { record_opt_cell(record, slot).or_else(|| record_cell(record, slot)) };
    let list = match cell {
        Some((TAG_LIST, bits)) if bits != 0 => {
            let src_list = unsafe { list_ref(bits as *const List) };
            let has_nested_list = elem_kind == VALUE_KIND_PTR
                && (0..src_list.items.len())
                    .any(|i| matches!(src_list.items.get(i), Some((TAG_LIST, _))));
            if has_nested_list {
                let mut wrapped = Vec::with_capacity(src_list.items.len());
                for i in 0..src_list.items.len() {
                    if let Some((item_tag, item_bits)) = src_list.items.get(i) {
                        if item_tag == TAG_LIST {
                            let inner_list = if item_bits == 0 {
                                __faber_clif_v1_list_new(arena)
                            } else {
                                item_bits as *mut List
                            };
                            let inner = arena.put(RtArray {
                                elem_tag: TAG_BITS,
                                list: inner_list,
                            });
                            wrapped.push((TAG_INT, inner as i64));
                        } else {
                            wrapped.push((item_tag, item_bits));
                        }
                    }
                }
                list_new_from(arena, &wrapped)
            } else {
                bits as *mut List
            }
        }
        _ => __faber_clif_v1_list_new(arena),
    };
    arena.put(RtArray {
        elem_tag: value_kind_to_tag(elem_kind),
        list,
    })
}

// ---------------------------------------------------------------------------
// Direct Norma / `faber-leaf` provider dispatch
// ---------------------------------------------------------------------------

/// Dispatch a `faber-leaf` route through `sermo` with optional positional `args`, returning the
/// materialized boxed [`Present`] (null on nihil, unknown route, or fault).
///
/// # Safety
///
/// `arena` is live, `route_text` is null or a valid text handle, and `args` is null or a live
/// [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_provider_call(
    arena: *const Arena,
    route_text: *const u8,
    args: *const RtArray,
) -> *mut Present {
    unsafe {
        with_provider_channel(arena, route_text, args, |a, h| {
            __faber_clif_v1_sermo_materialize_valor(a, h, std::ptr::null_mut())
        })
    }
}

/// Dispatch a `faber-leaf` route through `sermo` and materialize its reply as a text handle.
///
/// # Safety
///
/// `arena` is live, `route_text` and `fallback` are null or valid text handles, and `args` is
/// null or a live [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_provider_call_text_or(
    arena: *const Arena,
    route_text: *const u8,
    args: *const RtArray,
    fallback: *const u8,
) -> *const u8 {
    unsafe {
        with_provider_channel(arena, route_text, args, |a, h| {
            __faber_clif_v1_sermo_materialize_text(a, h, fallback)
        })
    }
}

/// Dispatch a `faber-leaf` route through `sermo` and materialize its reply as `i64`.
///
/// # Safety
///
/// `arena` is live, `route_text` is null or a valid text handle, and `args` is null or a live
/// [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_provider_call_i64_or(
    arena: *const Arena,
    route_text: *const u8,
    args: *const RtArray,
    fallback: i64,
) -> i64 {
    unsafe {
        with_provider_channel(arena, route_text, args, |a, h| {
            __faber_clif_v1_sermo_materialize_i64(a, h, fallback)
        })
    }
}

/// Dispatch a `faber-leaf` route through `sermo` and materialize its reply as `f64`.
///
/// # Safety
///
/// `arena` is live, `route_text` is null or a valid text handle, and `args` is null or a live
/// [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_provider_call_f64_or(
    arena: *const Arena,
    route_text: *const u8,
    args: *const RtArray,
    fallback: f64,
) -> f64 {
    unsafe {
        with_provider_channel(arena, route_text, args, |a, h| {
            __faber_clif_v1_sermo_materialize_f64(a, h, fallback)
        })
    }
}

/// Dispatch a `faber-leaf` route through `sermo` and materialize its reply as `i8` (`0`/`1`).
///
/// # Safety
///
/// `arena` is live, `route_text` is null or a valid text handle, and `args` is null or a live
/// [`RtArray`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_provider_call_i1_or(
    arena: *const Arena,
    route_text: *const u8,
    args: *const RtArray,
    fallback: i8,
) -> i8 {
    unsafe {
        with_provider_channel(arena, route_text, args, |a, h| {
            __faber_clif_v1_sermo_materialize_i8(a, h, fallback)
        })
    }
}

#[cfg(test)]
#[path = "rt_v1_provider_test.rs"]
mod rt_v1_provider_test;
