//! Extended numeric `faber-rt-v1` facade exports over `runtime/clif`.
//!
//! Covers `inf` (`Magnus`), `decimal` (`d64` and `decimal[W, S]`), `rational`
//! (exact fractions), `complex`, `f16`/`bf16`/parameterized floats, and
//! `interval` (`range<T>` / `intervallum<T, S>`). Every export takes an explicit
//! leading `arena: *const Arena` parameter matching `LowerConfig::canonical()`.

use crate::arena::Arena;
use crate::complex::{
    __faber_clif_v1_complex_abs, __faber_clif_v1_complex_binary, __faber_clif_v1_complex_cmp,
    __faber_clif_v1_complex_from_bytes, __faber_clif_v1_complex_im,
    __faber_clif_v1_complex_list_from_bytes, __faber_clif_v1_complex_list_reformat,
    __faber_clif_v1_complex_list_to_bytes, __faber_clif_v1_complex_new, __faber_clif_v1_complex_re,
    __faber_clif_v1_complex_to_bytes, __faber_clif_v1_complex_to_text,
    __faber_clif_v1_complex_unary,
};
use crate::dec::{
    __faber_clif_v1_dec_binary, __faber_clif_v1_dec_cell, __faber_clif_v1_dec_cell_ws,
    __faber_clif_v1_dec_compare, __faber_clif_v1_dec_float_compare,
    __faber_clif_v1_dec_from_bits_ws, __faber_clif_v1_dec_from_float,
    __faber_clif_v1_dec_from_float_ws, __faber_clif_v1_dec_from_int,
    __faber_clif_v1_dec_from_int_ws, __faber_clif_v1_dec_from_text,
    __faber_clif_v1_dec_from_text_ws, __faber_clif_v1_dec_int, __faber_clif_v1_dec_neg,
    __faber_clif_v1_dec_sqrt, __faber_clif_v1_dec_store, __faber_clif_v1_dec_store_ws,
    __faber_clif_v1_dec_stored, __faber_clif_v1_dec_stored_scaled, __faber_clif_v1_dec_text,
    __faber_clif_v1_dec_to_bits_ws, __faber_clif_v1_dec_to_float, __faber_clif_v1_dec_to_int,
    __faber_clif_v1_dec_trap_store, __faber_clif_v1_inf_from_dec,
    __faber_clif_v1_int_float_compare, __faber_clif_v1_list_sum_dec,
};
use crate::inf::{
    __faber_clif_v1_approx_inf, __faber_clif_v1_inf_binary, __faber_clif_v1_inf_box,
    __faber_clif_v1_inf_compare, __faber_clif_v1_inf_dec_compare, __faber_clif_v1_inf_digits,
    __faber_clif_v1_inf_float, __faber_clif_v1_inf_float_compare, __faber_clif_v1_inf_from_bytes,
    __faber_clif_v1_inf_from_float, __faber_clif_v1_inf_int, __faber_clif_v1_inf_neg,
    __faber_clif_v1_inf_negative, __faber_clif_v1_inf_pack, __faber_clif_v1_inf_parse,
    __faber_clif_v1_inf_shift, __faber_clif_v1_inf_text, __faber_clif_v1_inf_to_bytes,
    __faber_clif_v1_inf_to_float, __faber_clif_v1_inf_to_int, __faber_clif_v1_inf_to_u64,
    __faber_clif_v1_inf_unbox, __faber_clif_v1_inf_wide, __faber_clif_v1_list_sum_inf,
    __faber_clif_v1_trap_store_inf,
};
use crate::interval::{
    __faber_clif_v1_interval_combine, __faber_clif_v1_interval_materialize,
    __faber_clif_v1_interval_query, __faber_clif_v1_interval_relation, interval_parts,
    interval_stride,
};
use crate::list::{List, list_new_from, list_ref};
use crate::magnus::Magnus;
use crate::numeric::{
    __faber_clif_v1_approx_int, __faber_clif_v1_f16_from_bits, __faber_clif_v1_f16_to_bits,
    __faber_clif_v1_float_atan2, __faber_clif_v1_float_fma, __faber_clif_v1_float_hypot,
    __faber_clif_v1_float_ldexp, __faber_clif_v1_float_rem, __faber_clif_v1_math_f64,
    __faber_clif_v1_param_float_from_bits, __faber_clif_v1_param_float_round,
    __faber_clif_v1_param_float_saturating_round, __faber_clif_v1_param_float_to_bits,
    __faber_clif_v1_parse_status,
};
use crate::rational::{
    __faber_clif_v1_rational_denominator, __faber_clif_v1_rational_new,
    __faber_clif_v1_rational_numerator,
};
use crate::rational_core::Rational;
use crate::rt_v1::RtArray;
use crate::text::{text_bytes, text_new, text_str};
use crate::values::{Present, TAG_BOOL, TAG_INT};
use crate::{PARSE_STATUS, exact_trap};
use radix_runtime_contract::trap::{Trap, TrapKind, text as trap_text};
use std::cmp::Ordering;
use std::sync::atomic::Ordering as AtomicOrdering;

const VALUE_KIND_I64: i32 = 4;
const VALUE_KIND_PTR: i32 = 7;
const VALUE_KIND_U8: i32 = 10;

fn wrap_rt_array(arena: *const Arena, elem_tag: i32, list: *mut List) -> *mut RtArray {
    if list.is_null() {
        return std::ptr::null_mut();
    }
    let arr = crate::arena::arena_ref(arena).put_drop(RtArray { elem_tag, list });
    arr
}

fn bytes_handle_to_list(arena: *const Arena, bytes_handle: *const u8) -> *mut List {
    let raw = unsafe { crate::rt_v1::length_prefixed_bytes(bytes_handle) };
    let cells: Vec<(i32, i64)> = raw
        .iter()
        .map(|&b| (crate::values::TAG_BITS, i64::from(b)))
        .collect();
    list_new_from(arena, &cells)
}

fn list_to_bytes_handle(arena: *const Arena, list: *const List) -> *const u8 {
    if list.is_null() {
        return std::ptr::null();
    }
    let items = &unsafe { list_ref(list) }.items;
    let raw: Vec<u8> = items
        .iter()
        .map(|&(_, bits)| bits.to_le_bytes()[0])
        .collect();
    text_new(arena, &raw)
}

unsafe fn rational_ref<'a>(handle: *const u8) -> &'a Rational {
    unsafe {
        (&*handle.cast::<Option<Rational>>())
            .as_ref()
            .unwrap_unchecked()
    }
}

fn alloc_rational(arena: *const Arena, value: Rational) -> *const u8 {
    let arena_ref = crate::arena::arena_ref(arena);
    let slot = match arena_ref.rational_free.borrow_mut().pop() {
        Some(slot) => {
            unsafe { slot.write(Some(value)) };
            slot
        }
        None => arena_ref.put_drop(Some(value)),
    };
    arena_ref
        .rational_refs
        .borrow_mut()
        .insert(slot as usize, 1);
    slot.cast()
}

// ---------------------------------------------------------------------------
// Shared parse/conversion status
// ---------------------------------------------------------------------------

/// Return the status word written by the most recent fallible numeric conversion.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_numeric_parse_status(arena: *const Arena) -> i32 {
    __faber_clif_v1_parse_status(arena)
}

// ---------------------------------------------------------------------------
// `inf` (`Magnus` arbitrary-precision integers)
// ---------------------------------------------------------------------------

/// Construct an `inf` handle from a signed 64-bit integer.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_inf_int(arena: *const Arena, value: i64) -> *const u8 {
    __faber_clif_v1_inf_int(arena, value)
}

/// Construct an `inf` handle from a two's-complement 128-bit integer `(low, high)`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_inf_wide(arena: *const Arena, low: i64, high: i64) -> *const u8 {
    __faber_clif_v1_inf_wide(arena, low, high)
}

/// Construct an `inf` handle from canonical base-10 text digits.
///
/// # Safety
///
/// `text` must address a well-formed length-prefixed UTF-8 handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_digits(
    arena: *const Arena,
    text: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_inf_digits(arena, text) }
}

/// Parse an `inf` from UTF-8 text in `radix` (2, 8, 10, or 16).
///
/// Sets parse status to 0 on success or 1 on failure (returning null).
///
/// # Safety
///
/// `text` must address a well-formed length-prefixed UTF-8 handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_parse(
    arena: *const Arena,
    text: *const u8,
    radix: i32,
) -> *const u8 {
    unsafe { __faber_clif_v1_inf_parse(arena, text, radix) }
}

/// Convert an `f64` to `inf` using rounding mode (`0`=floor, `1`=ceil, `2`=half-even, `3`=trunc).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_inf_from_float(
    arena: *const Arena,
    value: f64,
    mode: i32,
) -> *const u8 {
    __faber_clif_v1_inf_from_float(arena, value, mode)
}

/// Convert a decimal handle to `inf` using rounding mode (`0`=floor, `1`=ceil, `2`=half-even, `3`=trunc).
///
/// # Safety
///
/// `decimal` must be a live decimal handle from this runtime.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_from_dec(
    arena: *const Arena,
    decimal: *const u8,
    mode: i32,
) -> *const u8 {
    unsafe { __faber_clif_v1_inf_from_dec(arena, decimal, mode) }
}

/// Perform binary `inf` arithmetic/bitwise op (`0`=`+`, `1`=`-`, `2`=`*`, `3`=`/`, `4`=`%`, `5`=`&`, `6`=`|`, `7`=`^`).
///
/// # Safety
///
/// Both operands must be live `inf` handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_binary(
    arena: *const Arena,
    left: *const u8,
    right: *const u8,
    op: i32,
) -> *const u8 {
    unsafe { __faber_clif_v1_inf_binary(arena, left, right, op) }
}

/// Shift an `inf` handle (`direction`: `0`=left, `1`=arithmetic right).
///
/// # Safety
///
/// Both operands must be live `inf` handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_shift(
    arena: *const Arena,
    value: *const u8,
    count: *const u8,
    direction: i32,
) -> *const u8 {
    unsafe { __faber_clif_v1_inf_shift(arena, value, count, direction) }
}

/// Negate an `inf` handle.
///
/// # Safety
///
/// `value` must be a live `inf` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_neg(arena: *const Arena, value: *const u8) -> *const u8 {
    unsafe { __faber_clif_v1_inf_neg(arena, value) }
}

/// Compare two `inf` handles, returning `-1`, `0`, or `1`.
///
/// # Safety
///
/// Both operands must be live `inf` handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_compare(
    arena: *const Arena,
    left: *const u8,
    right: *const u8,
) -> i32 {
    unsafe { __faber_clif_v1_inf_compare(arena, left, right) }
}

/// Compare an `inf` handle against a decimal handle, returning `-1`, `0`, or `1`.
///
/// # Safety
///
/// `integer` must be a live `inf` handle and `decimal` a live decimal handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_dec_compare(
    arena: *const Arena,
    integer: *const u8,
    decimal: *const u8,
) -> i32 {
    unsafe { __faber_clif_v1_inf_dec_compare(arena, integer, decimal) }
}

/// Compare an `inf` handle against an `f64`, returning `-1`, `0`, `1`, or `2` (unordered).
///
/// # Safety
///
/// `integer` must be a live `inf` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_float_compare(
    arena: *const Arena,
    integer: *const u8,
    float: f64,
) -> i32 {
    unsafe { __faber_clif_v1_inf_float_compare(arena, integer, float) }
}

/// Test approximate equality between two `inf` handles (`1` if equal, `0` otherwise).
///
/// # Safety
///
/// Both operands must be live `inf` handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_approx_eq(
    arena: *const Arena,
    left: *const u8,
    right: *const u8,
) -> i8 {
    unsafe { __faber_clif_v1_approx_inf(arena, left, right) }
}

/// Return `1` when `value` is negative, `0` otherwise.
///
/// # Safety
///
/// `value` must be a live `inf` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_negative(arena: *const Arena, value: *const u8) -> i8 {
    unsafe { __faber_clif_v1_inf_negative(arena, value) }
}

/// Format an `inf` handle as a base-10 text handle.
///
/// # Safety
///
/// `value` must be a live `inf` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_text(
    arena: *const Arena,
    value: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_inf_text(arena, value) }
}

/// Convert an `inf` handle to its nearest `f64`.
///
/// # Safety
///
/// `value` must be a live `inf` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_to_float(arena: *const Arena, value: *const u8) -> f64 {
    unsafe { __faber_clif_v1_inf_to_float(arena, value) }
}

/// Convert an `inf` handle to a float width (`0`=`f64`, `1`=`f32`, `2`=`f16`, `3`=`bf16`).
///
/// # Safety
///
/// `value` must be a live `inf` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_float(
    arena: *const Arena,
    value: *const u8,
    width_code: i32,
) -> f64 {
    unsafe { __faber_clif_v1_inf_float(arena, value, width_code) }
}

/// Convert an `inf` handle to a signed integer inside `[low, high]`; sets parse status.
///
/// # Safety
///
/// `value` must be a live `inf` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_to_int(
    arena: *const Arena,
    value: *const u8,
    low: i64,
    high: i64,
) -> i64 {
    unsafe { __faber_clif_v1_inf_to_int(arena, value, low, high) }
}

/// Convert an `inf` handle to an unsigned 64-bit integer; sets parse status.
///
/// # Safety
///
/// `value` must be a live `inf` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_to_u64(arena: *const Arena, value: *const u8) -> i64 {
    unsafe { __faber_clif_v1_inf_to_u64(arena, value) }
}

/// Pack a nonnegative `inf` into a fixed radix digit buffer of `width` bytes (returning null on overflow/negative).
///
/// # Safety
///
/// `value` must be a live `inf` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_pack(
    arena: *const Arena,
    value: *const u8,
    width: i64,
    radix: i32,
) -> *const u8 {
    unsafe { __faber_clif_v1_inf_pack(arena, value, width, radix) }
}

/// Decode a length-prefixed bytes handle as a two's-complement `inf`.
///
/// # Safety
///
/// `bytes_handle` must address a well-formed length-prefixed bytes handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_from_bytes(
    arena: *const Arena,
    bytes_handle: *const u8,
    big_endian: i32,
) -> *const u8 {
    let list = bytes_handle_to_list(arena, bytes_handle);
    unsafe { __faber_clif_v1_inf_from_bytes(arena, list, big_endian) }
}

/// Encode an `inf` handle into a length-prefixed two's-complement bytes handle.
///
/// # Safety
///
/// `value` must be a live `inf` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_to_bytes(
    arena: *const Arena,
    value: *const u8,
    big_endian: i32,
) -> *const u8 {
    let list = unsafe { __faber_clif_v1_inf_to_bytes(arena, value, big_endian) };
    list_to_bytes_handle(arena, list)
}

/// Box an `inf` handle into a dynamic `Present` value.
///
/// # Safety
///
/// `value` must be a live `inf` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_box(
    arena: *const Arena,
    value: *const u8,
) -> *const Present {
    unsafe { __faber_clif_v1_inf_box(arena, value) }
}

/// Unbox a dynamic `Present` value into an `inf` handle (null on mismatch).
///
/// # Safety
///
/// `value` must be null or address a live `Present`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_unbox(
    arena: *const Arena,
    value: *const Present,
) -> *const u8 {
    unsafe { __faber_clif_v1_inf_unbox(arena, value) }
}

/// Report a failed `inf` store and terminate with the runtime's trap contract.
///
/// # Safety
///
/// `value` must be a live `inf` handle and `suffix` must address `suffix_len` UTF-8 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_trap_store(
    arena: *const Arena,
    value: *const u8,
    suffix: *const u8,
    suffix_len: i64,
    unsigned_slot: i8,
) -> ! {
    unsafe { __faber_clif_v1_trap_store_inf(arena, value, suffix, suffix_len, unsigned_slot) }
}

/// Sum an [`RtArray`] of `inf` handles, returning an `inf` handle.
///
/// # Safety
///
/// `arr` must address a live [`RtArray`] containing `inf` handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_inf_list_sum(
    arena: *const Arena,
    arr: *const RtArray,
) -> *const u8 {
    unsafe { __faber_clif_v1_list_sum_inf(arena, (*arr).list) }
}

// ---------------------------------------------------------------------------
// `decimal` (`d64` and parameterized `decimal[W, S]`)
// ---------------------------------------------------------------------------

/// Construct a decimal handle from an integer at scale 0.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_dec_int(arena: *const Arena, value: i64) -> *const u8 {
    __faber_clif_v1_dec_int(arena, value)
}

/// Construct a `d64` decimal handle from a scale-8 integer carrier.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_dec_stored(arena: *const Arena, carrier: i64) -> *const u8 {
    __faber_clif_v1_dec_stored(arena, carrier)
}

/// Construct a `decimal[W, S]` handle from an integer carrier and explicit `scale`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_dec_stored_scaled(
    arena: *const Arena,
    carrier: i64,
    scale: i32,
) -> *const u8 {
    __faber_clif_v1_dec_stored_scaled(arena, carrier, scale)
}

/// Perform exact decimal binary op (`0`=`+`, `1`=`-`, `2`=`*`, `3`=`/`, `4`=`%`).
///
/// # Safety
///
/// Both operands must be live decimal handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_binary(
    arena: *const Arena,
    left: *const u8,
    right: *const u8,
    op: i32,
) -> *const u8 {
    unsafe { __faber_clif_v1_dec_binary(arena, left, right, op) }
}

/// Negate a decimal handle.
///
/// # Safety
///
/// `value` must be a live decimal handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_neg(arena: *const Arena, value: *const u8) -> *const u8 {
    unsafe { __faber_clif_v1_dec_neg(arena, value) }
}

/// Compute half-even decimal square root at the operand's scale.
///
/// # Safety
///
/// `value` must be a live decimal handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_sqrt(
    arena: *const Arena,
    value: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_dec_sqrt(arena, value) }
}

/// Compare two decimal handles, returning `-1`, `0`, or `1`.
///
/// # Safety
///
/// Both operands must be live decimal handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_compare(
    arena: *const Arena,
    left: *const u8,
    right: *const u8,
) -> i32 {
    unsafe { __faber_clif_v1_dec_compare(arena, left, right) }
}

/// Compare a decimal handle against an `f64`, returning `-1`, `0`, `1`, or `2` (unordered).
///
/// # Safety
///
/// `decimal` must be a live decimal handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_float_compare(
    arena: *const Arena,
    decimal: *const u8,
    float: f64,
) -> i32 {
    unsafe { __faber_clif_v1_dec_float_compare(arena, decimal, float) }
}

/// Compare a signed integer against an `f64`, returning `-1`, `0`, `1`, or `2` (unordered).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_int_float_compare(
    arena: *const Arena,
    integer: i64,
    float: f64,
) -> i32 {
    __faber_clif_v1_int_float_compare(arena, integer, float)
}

/// Format a decimal handle as a UTF-8 text handle.
///
/// # Safety
///
/// `value` must be a live decimal handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_text(
    arena: *const Arena,
    value: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_dec_text(arena, value) }
}

/// Round and check a decimal handle for storage in `d64` (null on overflow).
///
/// # Safety
///
/// `value` must be a live decimal handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_store(
    arena: *const Arena,
    value: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_dec_store(arena, value) }
}

/// Round and check a decimal handle for storage in `decimal[bits, scale]` (null on overflow).
///
/// # Safety
///
/// `value` must be a live decimal handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_store_ws(
    arena: *const Arena,
    value: *const u8,
    bits: i32,
    scale: i32,
) -> *const u8 {
    unsafe { __faber_clif_v1_dec_store_ws(arena, value, bits, scale) }
}

/// Report a failed decimal store and terminate with the runtime's trap contract.
///
/// # Safety
///
/// `value` must be a live decimal handle and `suffix` must address `suffix_len` UTF-8 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_trap_store(
    arena: *const Arena,
    value: *const u8,
    suffix: *const u8,
    suffix_len: i64,
) -> ! {
    unsafe { __faber_clif_v1_dec_trap_store(arena, value, suffix, suffix_len) }
}

/// Check and extract the `d64` stored carrier integer (traps on overflow).
///
/// # Safety
///
/// `value` must be a live decimal handle; `suffix` is null or addresses `suffix_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_cell(
    arena: *const Arena,
    value: *const u8,
    suffix: *const u8,
    suffix_len: i64,
) -> i64 {
    unsafe { __faber_clif_v1_dec_cell(arena, value, suffix, suffix_len) }
}

/// Check and extract the `decimal[bits, scale]` stored carrier integer (traps on overflow).
///
/// # Safety
///
/// `value` must be a live decimal handle; `suffix` is null or addresses `suffix_len` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_cell_ws(
    arena: *const Arena,
    value: *const u8,
    bits: i32,
    scale: i32,
    suffix: *const u8,
    suffix_len: i64,
) -> i64 {
    unsafe { __faber_clif_v1_dec_cell_ws(arena, value, bits, scale, suffix, suffix_len) }
}

/// Convert an integer to a `d64` decimal handle (null with status 2 on overflow).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_dec_from_int(arena: *const Arena, value: i64) -> *const u8 {
    __faber_clif_v1_dec_from_int(arena, value)
}

/// Convert an integer to a `decimal[bits, scale]` handle (null with status 2 on overflow).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_dec_from_int_ws(
    arena: *const Arena,
    value: i64,
    bits: i32,
    scale: i32,
) -> *const u8 {
    __faber_clif_v1_dec_from_int_ws(arena, value, bits, scale)
}

/// Convert an `f64` to a `d64` decimal handle (null on invalid/overflow).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_dec_from_float(arena: *const Arena, value: f64) -> *const u8 {
    __faber_clif_v1_dec_from_float(arena, value)
}

/// Convert an `f64` to a `decimal[bits, scale]` handle (null on invalid/overflow).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_dec_from_float_ws(
    arena: *const Arena,
    value: f64,
    bits: i32,
    scale: i32,
) -> *const u8 {
    __faber_clif_v1_dec_from_float_ws(arena, value, bits, scale)
}

/// Parse UTF-8 text into a `d64` decimal handle (null on invalid/overflow).
///
/// # Safety
///
/// `text` must address a well-formed length-prefixed UTF-8 handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_from_text(
    arena: *const Arena,
    text: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_dec_from_text(arena, text) }
}

/// Parse UTF-8 text into a `decimal[bits, scale]` handle (null on invalid/overflow).
///
/// # Safety
///
/// `text` must address a well-formed length-prefixed UTF-8 handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_from_text_ws(
    arena: *const Arena,
    text: *const u8,
    bits: i32,
    scale: i32,
) -> *const u8 {
    unsafe { __faber_clif_v1_dec_from_text_ws(arena, text, bits, scale) }
}

/// Reinterpret a `decimal[bits, scale]` carrier as raw low `bits` pattern.
///
/// # Safety
///
/// `value` must be a live decimal handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_to_bits_ws(
    arena: *const Arena,
    value: *const u8,
    bits: i32,
    scale: i32,
) -> i64 {
    unsafe { __faber_clif_v1_dec_to_bits_ws(arena, value, bits, scale) }
}

/// Reinterpret a raw `bits`-bit pattern as a signed `decimal[bits, scale]` handle.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_dec_from_bits_ws(
    arena: *const Arena,
    raw: i64,
    bits: i32,
    scale: i32,
) -> *const u8 {
    __faber_clif_v1_dec_from_bits_ws(arena, raw, bits, scale)
}

/// Convert a decimal handle to `f64` (rounding through `f32` when `narrow != 0`).
///
/// # Safety
///
/// `value` must be a live decimal handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_to_float(
    arena: *const Arena,
    value: *const u8,
    narrow: i32,
) -> f64 {
    unsafe { __faber_clif_v1_dec_to_float(arena, value, narrow) }
}

/// Round a decimal handle to a signed integer inside `[low, high]`; sets parse status.
///
/// # Safety
///
/// `value` must be a live decimal handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_to_int(
    arena: *const Arena,
    value: *const u8,
    mode: i32,
    low: i64,
    high: i64,
) -> i64 {
    unsafe { __faber_clif_v1_dec_to_int(arena, value, mode, low, high) }
}

/// Sum an [`RtArray`] of decimal handles, returning a decimal handle.
///
/// # Safety
///
/// `arr` must address a live [`RtArray`] containing decimal handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_dec_list_sum(
    arena: *const Arena,
    arr: *const RtArray,
) -> *const u8 {
    unsafe { __faber_clif_v1_list_sum_dec(arena, (*arr).list) }
}

// ---------------------------------------------------------------------------
// `rational` (exact fractions over `Magnus`)
// ---------------------------------------------------------------------------

/// Construct a reduced rational handle from two live `inf` handles.
///
/// # Safety
///
/// Both operands must be live `inf` handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_rational_new(
    arena: *const Arena,
    numerator: *const u8,
    denominator: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_rational_new(arena, numerator, denominator) }
}

/// Construct a reduced rational handle from two signed decimal UTF-8 text handles.
///
/// # Safety
///
/// Both handles must address well-formed length-prefixed UTF-8 handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_rational_from_texts(
    arena: *const Arena,
    num_text: *const u8,
    den_text: *const u8,
) -> *const u8 {
    let n_src = text_str(unsafe { text_bytes(num_text) });
    let d_src = text_str(unsafe { text_bytes(den_text) });
    let Ok(n) = Magnus::parse_decimal(&n_src) else {
        PARSE_STATUS.store(1, AtomicOrdering::Relaxed);
        return std::ptr::null();
    };
    let Ok(d) = Magnus::parse_decimal(&d_src) else {
        PARSE_STATUS.store(1, AtomicOrdering::Relaxed);
        return std::ptr::null();
    };
    match Rational::new(n, d) {
        Ok(val) => {
            PARSE_STATUS.store(0, AtomicOrdering::Relaxed);
            alloc_rational(arena, val)
        }
        Err(_) => crate::exit_contract_trap(Trap::NumerusDivisionByZero, TrapKind::ProgramLogic),
    }
}

/// Parse a rational handle from UTF-8 text (`a/b`, integer, or decimal).
///
/// # Safety
///
/// `text` must address a well-formed length-prefixed UTF-8 handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_rational_parse(
    arena: *const Arena,
    text: *const u8,
) -> *const u8 {
    let src = text_str(unsafe { text_bytes(text) });
    match Rational::parse(&src) {
        Ok(val) => {
            PARSE_STATUS.store(0, AtomicOrdering::Relaxed);
            alloc_rational(arena, val)
        }
        Err(_) => {
            PARSE_STATUS.store(1, AtomicOrdering::Relaxed);
            std::ptr::null()
        }
    }
}

/// Project a rational's numerator as an independently owned `inf` handle.
///
/// # Safety
///
/// `handle` must be a live rational handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_rational_numerator(
    arena: *const Arena,
    handle: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_rational_numerator(arena, handle) }
}

/// Project a rational's denominator as an independently owned `inf` handle.
///
/// # Safety
///
/// `handle` must be a live rational handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_rational_denominator(
    arena: *const Arena,
    handle: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_rational_denominator(arena, handle) }
}

/// Construct a rational handle `value / 1` from an `inf` handle.
///
/// # Safety
///
/// `value` must be a live `inf` handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_rational_from_inf(
    arena: *const Arena,
    value: *const u8,
) -> *const u8 {
    let num = unsafe { crate::inf::magnus(value) }.clone();
    let val = Rational::new(num, Magnus::one()).unwrap_or_else(|_| {
        crate::exit_contract_trap(Trap::NumerusDivisionByZero, TrapKind::ProgramLogic)
    });
    alloc_rational(arena, val)
}

/// Perform unary rational op (`0`=neg, `1`=abs, `2`=reciprocal, `3`=floor, `4`=ceil, `5`=trunc, `6`=round_ties_even).
///
/// # Safety
///
/// `handle` must be a live rational handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_rational_unary(
    arena: *const Arena,
    op: i32,
    handle: *const u8,
) -> *const u8 {
    let r = unsafe { rational_ref(handle) };
    let out = match op {
        0 => -r.clone(),
        1 => r.abs(),
        2 => r.reciprocal().unwrap_or_else(|_| {
            crate::exit_contract_trap(Trap::NumerusDivisionByZero, TrapKind::ProgramLogic)
        }),
        3 => Rational::new(r.floor(), Magnus::one()).unwrap_or_else(|_| {
            crate::exit_contract_trap(Trap::NumerusDivisionByZero, TrapKind::ProgramLogic)
        }),
        4 => Rational::new(r.ceil(), Magnus::one()).unwrap_or_else(|_| {
            crate::exit_contract_trap(Trap::NumerusDivisionByZero, TrapKind::ProgramLogic)
        }),
        5 => Rational::new(r.trunc(), Magnus::one()).unwrap_or_else(|_| {
            crate::exit_contract_trap(Trap::NumerusDivisionByZero, TrapKind::ProgramLogic)
        }),
        6 => Rational::new(r.round_ties_even(), Magnus::one()).unwrap_or_else(|_| {
            crate::exit_contract_trap(Trap::NumerusDivisionByZero, TrapKind::ProgramLogic)
        }),
        _ => r.clone(),
    };
    alloc_rational(arena, out)
}

/// Perform binary rational op (`0`=`+`, `1`=`-`, `2`=`*`, `3`=`/`).
///
/// # Safety
///
/// Both operands must be live rational handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_rational_binary(
    arena: *const Arena,
    op: i32,
    left: *const u8,
    right: *const u8,
) -> *const u8 {
    let a = unsafe { rational_ref(left) };
    let b = unsafe { rational_ref(right) };
    let out = match op {
        0 => a + b,
        1 => a - b,
        2 => a * b,
        3 => a.div_exact(b).unwrap_or_else(|_| {
            crate::exit_contract_trap(Trap::NumerusDivisionByZero, TrapKind::ProgramLogic)
        }),
        _ => a.clone(),
    };
    alloc_rational(arena, out)
}

/// Compare two rational handles, returning `-1`, `0`, or `1`.
///
/// # Safety
///
/// Both operands must be live rational handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_rational_compare(
    _arena: *const Arena,
    left: *const u8,
    right: *const u8,
) -> i32 {
    let a = unsafe { rational_ref(left) };
    let b = unsafe { rational_ref(right) };
    match a.cmp(b) {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

/// Format a rational handle as UTF-8 text (`n` when `d == 1`, else `n/d`).
///
/// # Safety
///
/// `handle` must be a live rational handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_rational_text(
    arena: *const Arena,
    handle: *const u8,
) -> *const u8 {
    let r = unsafe { rational_ref(handle) };
    let one = Magnus::one();
    let rendered = if *r.denominator() == one {
        r.numerator().to_string()
    } else {
        format!("{}/{}", r.numerator(), r.denominator())
    };
    text_new(arena, rendered.as_bytes())
}

/// Convert a rational handle to its nearest `f64` value.
///
/// # Safety
///
/// `handle` must be a live rational handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_rational_to_float(
    _arena: *const Arena,
    handle: *const u8,
) -> f64 {
    let r = unsafe { rational_ref(handle) };
    let n = r.numerator().to_f64();
    let d = r.denominator().to_f64();
    n / d
}

// ---------------------------------------------------------------------------
// `complex`
// ---------------------------------------------------------------------------

/// Construct a complex pair handle rounded to `packed_fmt`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_complex_new(
    arena: *const Arena,
    re: f64,
    im: f64,
    packed_fmt: i32,
) -> *const u8 {
    __faber_clif_v1_complex_new(arena, re, im, packed_fmt)
}

/// Project the real component of a complex handle.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_complex_re(arena: *const Arena, ptr: *const u8) -> f64 {
    __faber_clif_v1_complex_re(arena, ptr)
}

/// Project the imaginary component of a complex handle.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_complex_im(arena: *const Arena, ptr: *const u8) -> f64 {
    __faber_clif_v1_complex_im(arena, ptr)
}

/// Compute the modulus `|z|` rounded to `packed_fmt`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_complex_abs(
    arena: *const Arena,
    ptr: *const u8,
    packed_fmt: i32,
) -> f64 {
    __faber_clif_v1_complex_abs(arena, ptr, packed_fmt)
}

/// Apply unary complex op (`0`=neg, `1`=conj, `2`=exp, `3`=ln, `4`=sqrt, `5`=sin, `6`=cos).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_complex_unary(
    arena: *const Arena,
    op: i32,
    ptr: *const u8,
    packed_fmt: i32,
) -> *const u8 {
    __faber_clif_v1_complex_unary(arena, op, ptr, packed_fmt)
}

/// Apply binary complex op (`0`=`+`, `1`=`-`, `2`=`*`, `3`=`/`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_complex_binary(
    arena: *const Arena,
    op: i32,
    lhs: *const u8,
    rhs: *const u8,
    packed_fmt: i32,
) -> *const u8 {
    __faber_clif_v1_complex_binary(arena, op, lhs, rhs, packed_fmt)
}

/// Compare two complex handles (`0`=`==`, `1`=`!=`, `2`=`≈`, `3`=`≉`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_complex_cmp(
    arena: *const Arena,
    op: i32,
    lhs: *const u8,
    rhs: *const u8,
) -> i8 {
    __faber_clif_v1_complex_cmp(arena, op, lhs, rhs)
}

/// Format a complex handle as UTF-8 text.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_complex_to_text(arena: *const Arena, ptr: *const u8) -> *const u8 {
    __faber_clif_v1_complex_to_text(arena, ptr)
}

/// Decode a length-prefixed bytes handle into a complex handle.
///
/// # Safety
///
/// `bytes_handle` must address a well-formed length-prefixed bytes handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_complex_from_bytes(
    arena: *const Arena,
    bytes_handle: *const u8,
    packed_fmt: i32,
    big_endian: i32,
) -> *const u8 {
    let list = bytes_handle_to_list(arena, bytes_handle);
    __faber_clif_v1_complex_from_bytes(arena, list, packed_fmt, big_endian)
}

/// Encode a complex handle into a length-prefixed bytes handle.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_complex_to_bytes(
    arena: *const Arena,
    ptr: *const u8,
    packed_fmt: i32,
    big_endian: i32,
) -> *const u8 {
    let list = __faber_clif_v1_complex_to_bytes(arena, ptr, packed_fmt, big_endian);
    list_to_bytes_handle(arena, list)
}

/// Decode a length-prefixed bytes handle into an [`RtArray`] of complex handles.
///
/// # Safety
///
/// `bytes_handle` must address a well-formed length-prefixed bytes handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_complex_list_from_bytes(
    arena: *const Arena,
    bytes_handle: *const u8,
    packed_fmt: i32,
    big_endian: i32,
) -> *mut RtArray {
    let list = bytes_handle_to_list(arena, bytes_handle);
    let out = __faber_clif_v1_complex_list_from_bytes(arena, list, packed_fmt, big_endian);
    wrap_rt_array(arena, VALUE_KIND_PTR, out)
}

/// Encode an [`RtArray`] of complex handles into a length-prefixed bytes handle.
///
/// # Safety
///
/// `arr` must address a live [`RtArray`] containing complex handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_complex_list_to_bytes(
    arena: *const Arena,
    arr: *const RtArray,
    packed_fmt: i32,
    big_endian: i32,
) -> *const u8 {
    let list = __faber_clif_v1_complex_list_to_bytes(
        arena,
        unsafe { (*arr).list },
        packed_fmt,
        big_endian,
    );
    list_to_bytes_handle(arena, list)
}

/// Reformat an [`RtArray`] of complex handles to `packed_fmt`.
///
/// # Safety
///
/// `arr` must address a live [`RtArray`] containing complex handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_complex_list_reformat(
    arena: *const Arena,
    arr: *const RtArray,
    packed_fmt: i32,
) -> *mut RtArray {
    let out = __faber_clif_v1_complex_list_reformat(arena, unsafe { (*arr).list }, packed_fmt);
    wrap_rt_array(arena, VALUE_KIND_PTR, out)
}

// ---------------------------------------------------------------------------
// `f16`, `bf16`, and parameterized binary floats
// ---------------------------------------------------------------------------

/// Round an `f64` to IEEE `f16` and return its 16-bit pattern zero-extended in `i64`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_f16_to_bits(arena: *const Arena, value: f64) -> i64 {
    __faber_clif_v1_f16_to_bits(arena, value)
}

/// Decode a 16-bit IEEE `f16` bit pattern into `f64`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_f16_from_bits(arena: *const Arena, pattern: i64) -> f64 {
    __faber_clif_v1_f16_from_bits(arena, pattern)
}

/// Round an `f64` to the parameterized binary float format `packed_fmt`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_param_float_round(
    arena: *const Arena,
    value: f64,
    packed_fmt: i32,
) -> f64 {
    __faber_clif_v1_param_float_round(arena, value, packed_fmt)
}

/// Saturating-round an `f64` to the parameterized binary float format `packed_fmt`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_param_float_saturating_round(
    arena: *const Arena,
    value: f64,
    packed_fmt: i32,
) -> f64 {
    __faber_clif_v1_param_float_saturating_round(arena, value, packed_fmt)
}

/// Encode an `f64` into the raw bit pattern of parameterized float format `packed_fmt`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_param_float_to_bits(
    arena: *const Arena,
    value: f64,
    packed_fmt: i32,
) -> i64 {
    __faber_clif_v1_param_float_to_bits(arena, value, packed_fmt)
}

/// Decode a raw bit pattern of parameterized float format `packed_fmt` into `f64`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_param_float_from_bits(
    arena: *const Arena,
    pattern: i64,
    packed_fmt: i32,
) -> f64 {
    __faber_clif_v1_param_float_from_bits(arena, pattern, packed_fmt)
}

/// Scale `value` by `2^exp` rounded to `packed_fmt`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_float_ldexp(
    arena: *const Arena,
    value: f64,
    exp: i64,
    unsigned_exp: i8,
    packed_fmt: i32,
) -> f64 {
    __faber_clif_v1_float_ldexp(arena, value, exp, unsigned_exp, packed_fmt)
}

/// Fused multiply-add `a * b + c` rounded once to `packed_fmt`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_float_fma(
    arena: *const Arena,
    a: f64,
    b: f64,
    c: f64,
    packed_fmt: i32,
) -> f64 {
    __faber_clif_v1_float_fma(arena, a, b, c, packed_fmt)
}

/// Unary `f64` math intrinsic selected by `op`:
/// `0..=19` delegate to [`__faber_clif_v1_math_f64`] (`0=exp, 1=ln, 2=log10, 3=sin, 4=cos,
/// 5=tan, 6=cbrt, 7=asin, 8=acos, 9=atan, 10=sinh, 11=cosh, 12=tanh, 13=asinh, 14=acosh,
/// 15=atanh, 16=exp2, 17=log2, 18=expm1, 19=log1p`);
/// `20=sqrt, 21=rsqrt, 22=signum, 23=floor, 24=ceil, 25=round_ties_even, 26=trunc, 27=gelu`.
/// Unknown opcodes return `NaN`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_math_f64(arena: *const Arena, op: i32, x: f64) -> f64 {
    match op {
        0..=19 => __faber_clif_v1_math_f64(arena, op, x),
        20 => x.sqrt(),
        21 => 1.0 / x.sqrt(),
        22 => x.signum(),
        23 => x.floor(),
        24 => x.ceil(),
        25 => x.round_ties_even(),
        26 => x.trunc(),
        27 => {
            let scale = (2.0_f64 / std::f64::consts::PI).sqrt();
            0.5 * x * (1.0 + (scale * (x + 0.044715 * x * x * x)).tanh())
        }
        _ => f64::NAN,
    }
}

/// Quadrant-aware arctangent `atan2(y, x)`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_float_atan2(arena: *const Arena, y: f64, x: f64) -> f64 {
    __faber_clif_v1_float_atan2(arena, y, x)
}

/// Two-operand hypotenuse `hypot(y, x)`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_float_hypot(arena: *const Arena, y: f64, x: f64) -> f64 {
    __faber_clif_v1_float_hypot(arena, y, x)
}

/// Floating-point remainder `a % b` (`fmod`, sign of dividend).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_float_rem(arena: *const Arena, a: f64, b: f64) -> f64 {
    __faber_clif_v1_float_rem(arena, a, b)
}

/// Compute `sin(x)` and `cos(x)` together, returning `sin(x)` and writing `cos(x)` to
/// `*out_cos` when `out_cos` is non-null.
///
/// # Safety
///
/// `out_cos` is null or valid for writing one `f64`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_float_sincos(
    _arena: *const Arena,
    x: f64,
    out_cos: *mut f64,
) -> f64 {
    let (sin, cos) = x.sin_cos();
    if !out_cos.is_null() {
        unsafe { *out_cos = cos };
    }
    sin
}

/// Exact integer approximate equality (`10^9 * |a - b| <= max(|a|, |b|)`).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_approx_int(arena: *const Arena, a: i64, b: i64) -> i8 {
    __faber_clif_v1_approx_int(arena, a, b)
}

// ---------------------------------------------------------------------------
// `interval` (`range<T>` / `intervallum<T, S>`)
// ---------------------------------------------------------------------------

/// Construct a unit-step integer interval handle `(start, end, inclusive)`.
/// Traps if `start > end`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_interval_new(
    arena: *const Arena,
    start: i64,
    end: i64,
    inclusive: i32,
) -> *mut List {
    if start > end {
        exact_trap(trap_text::INTERVAL_BOUNDS_MONOTONIC);
    }
    list_new_from(
        arena,
        &[
            (TAG_INT, start),
            (TAG_INT, end),
            (TAG_BOOL, i64::from(inclusive != 0)),
        ],
    )
}

/// Construct a stepped integer interval handle `(start, end, inclusive, step)`.
/// Traps if `step <= 0`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_interval_new_stepped(
    arena: *const Arena,
    start: i64,
    end: i64,
    inclusive: i32,
    step: i64,
) -> *mut List {
    if step <= 0 {
        exact_trap(trap_text::INTERVAL_STEP);
    }
    list_new_from(
        arena,
        &[
            (TAG_INT, start),
            (TAG_INT, end),
            (TAG_BOOL, i64::from(inclusive != 0)),
            (TAG_INT, step),
        ],
    )
}

/// Intersection (mode 0), union (mode 1), or range-to-range clamp (mode 2) of two intervals.
/// Returns a nullable `*const List` interval handle (null when empty or disjoint).
///
/// # Safety
///
/// Both handles must be live interval handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_interval_combine(
    arena: *const Arena,
    mode: i32,
    left: *const List,
    right: *const List,
) -> *const List {
    let boxed = unsafe { __faber_clif_v1_interval_combine(arena, mode, left, right) };
    if boxed.is_null() {
        return std::ptr::null();
    }
    let bits = unsafe { crate::values::__faber_clif_v1_opt_bits(arena, boxed) };
    match usize::try_from(bits) {
        Ok(addr) => std::ptr::without_provenance(addr),
        Err(_) => std::ptr::null(),
    }
}

/// Point-set inclusion relation (`0..=3` signed, `4..=7` unsigned 64-bit).
///
/// # Safety
///
/// Both handles must be live interval handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_interval_relation(
    arena: *const Arena,
    mode: i32,
    left: *const List,
    right: *const List,
) -> i8 {
    unsafe { __faber_clif_v1_interval_relation(arena, mode, left, right) }
}

/// Interval length (mode 0), membership (mode 1), or scalar clamp (mode 2).
///
/// # Safety
///
/// `interval` must be a live interval handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_interval_query(
    arena: *const Arena,
    mode: i32,
    interval: *const List,
    value: i64,
) -> i64 {
    unsafe { __faber_clif_v1_interval_query(arena, mode, interval, value) }
}

/// Materialize an interval's elements in order into an [`RtArray`] of `i64`.
///
/// # Safety
///
/// `interval` must be a live interval handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_interval_materialize_array(
    arena: *const Arena,
    interval: *const List,
) -> *mut RtArray {
    let list = unsafe { __faber_clif_v1_interval_materialize(arena, interval) };
    wrap_rt_array(arena, VALUE_KIND_I64, list)
}

/// Project the start bound of an interval handle.
///
/// # Safety
///
/// `interval` must be a live interval handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_interval_start(
    _arena: *const Arena,
    interval: *const List,
) -> i64 {
    unsafe { interval_parts(interval) }.0
}

/// Project the end bound of an interval handle.
///
/// # Safety
///
/// `interval` must be a live interval handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_interval_end(
    _arena: *const Arena,
    interval: *const List,
) -> i64 {
    unsafe { interval_parts(interval) }.1
}

/// Project the positive stride of an interval handle (defaulting to 1).
///
/// # Safety
///
/// `interval` must be a live interval handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_interval_step(
    _arena: *const Arena,
    interval: *const List,
) -> i64 {
    unsafe { interval_stride(interval) }
}

/// Project whether an interval handle is inclusive (`1`) or half-open (`0`).
///
/// # Safety
///
/// `interval` must be a live interval handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_interval_inclusive(
    _arena: *const Arena,
    interval: *const List,
) -> i32 {
    i32::from(unsafe { interval_parts(interval) }.2)
}

/// Format an interval handle in its construction syntax (`lo‥hi`, `lo…hi`, optional ` per step`).
///
/// # Safety
///
/// `interval` must be a live interval handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_interval_text(
    arena: *const Arena,
    interval: *const List,
) -> *const u8 {
    let (start, end, inclusive) = unsafe { interval_parts(interval) };
    let stride = unsafe { interval_stride(interval) };
    let glyph = if inclusive { "…" } else { "‥" };
    let rendered = if stride != 1 {
        format!("{start}{glyph}{end} per {stride}")
    } else {
        format!("{start}{glyph}{end}")
    };
    text_new(arena, rendered.as_bytes())
}

// Re-export unused constants guard for `VALUE_KIND_U8` when byte helpers grow.
const _: i32 = VALUE_KIND_U8;

#[cfg(test)]
#[path = "rt_v1_numerics_test.rs"]
mod rt_v1_numerics_test;
