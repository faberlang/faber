//! Fixed-width wide integer (`signed[129..=65535]`, `unsigned[129..=65535]`) and
//! wide raw-bits (`bits[65..=65535]`) `faber-rt-v1` facade exports over `runtime/clif`.
//!
//! Each wrapper forwards directly to `crate::wide_limbs` or `crate::numeric` with the
//! canonical leading `arena: *const Arena` parameter. All live wide values use the
//! identical inline `WideLimbsHeader + [u64; limb_count]` layout (`8 + ceil(bits / 64) * 8`
//! bytes, 8-byte aligned) shared between CLIF and LIR.

use crate::arena::Arena;
use crate::numeric::{__faber_clif_v1_parse_status, __faber_clif_v1_wide_hi};
use crate::wide_limbs::{
    __faber_clif_v1_wide_bits_binop, __faber_clif_v1_wide_bits_not,
    __faber_clif_v1_wide_bits_shift, __faber_clif_v1_wide_limbs_binop,
    __faber_clif_v1_wide_limbs_cmp, __faber_clif_v1_wide_limbs_cmp_float,
    __faber_clif_v1_wide_limbs_copy, __faber_clif_v1_wide_limbs_format,
    __faber_clif_v1_wide_limbs_from_dec, __faber_clif_v1_wide_limbs_from_float,
    __faber_clif_v1_wide_limbs_from_i64, __faber_clif_v1_wide_limbs_from_i128,
    __faber_clif_v1_wide_limbs_from_u64, __faber_clif_v1_wide_limbs_parse,
    __faber_clif_v1_wide_limbs_reinterpret, __faber_clif_v1_wide_limbs_store,
    __faber_clif_v1_wide_limbs_text, __faber_clif_v1_wide_limbs_to_float,
    __faber_clif_v1_wide_limbs_to_narrow_store, __faber_clif_v1_wide_limbs_unop,
};

/// Copy an initialized wide-limbs slot into `dst`, extending or masking to `dst_bits`.
///
/// # Safety
///
/// `dst` must be writable and 8-byte aligned for `dst_bits`; `src` must be null or initialized.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_copy(
    arena: *const Arena,
    dst: *mut u8,
    src: *const u8,
    dst_bits: i32,
) {
    unsafe { __faber_clif_v1_wide_limbs_copy(arena, dst, src, dst_bits) };
}

/// Initialize a wide-limbs slot from a signed 64-bit integer.
///
/// # Safety
///
/// `out` must be writable and 8-byte aligned for `bits`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_from_i64(
    arena: *const Arena,
    out: *mut u8,
    value: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    unsafe { __faber_clif_v1_wide_limbs_from_i64(arena, out, value, bits, signed, is_bits) };
}

/// Initialize a wide-limbs slot from an unsigned 64-bit bit pattern.
///
/// # Safety
///
/// `out` must be writable and 8-byte aligned for `bits`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_from_u64(
    arena: *const Arena,
    out: *mut u8,
    value: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    unsafe { __faber_clif_v1_wide_limbs_from_u64(arena, out, value, bits, signed, is_bits) };
}

/// Initialize a wide-limbs slot from a split 128-bit `(low, high)` integer.
///
/// # Safety
///
/// `out` must be writable and 8-byte aligned for `bits`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_from_i128(
    arena: *const Arena,
    out: *mut u8,
    low: i64,
    high: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    unsafe { __faber_clif_v1_wide_limbs_from_i128(arena, out, low, high, bits, signed, is_bits) };
}

/// Initialize a wide-limbs slot from a decimal UTF-8 digit slice.
///
/// # Safety
///
/// `out` must be writable and 8-byte aligned for `bits`; `ptr` must address `len` valid bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_from_dec(
    arena: *const Arena,
    out: *mut u8,
    ptr: *const u8,
    len: i64,
    bits: i32,
    signed: i32,
    is_bits: i32,
) {
    unsafe { __faber_clif_v1_wide_limbs_from_dec(arena, out, ptr, len, bits, signed, is_bits) };
}

/// Execute a binary wide-integer operation (`0=add, 1=sub, 2=mul, 3=div, 4=mod, 5=and, 6=or, 7=xor, 8=shl, 9=shr`).
///
/// # Safety
///
/// `out` must be writable for `dst_bits`; `lhs` and `rhs` must be initialized wide slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_binop(
    arena: *const Arena,
    out: *mut u8,
    op: i32,
    lhs: *const u8,
    rhs: *const u8,
    dst_bits: i32,
    dst_signed: i32,
) {
    unsafe { __faber_clif_v1_wide_limbs_binop(arena, out, op, lhs, rhs, dst_bits, dst_signed) };
}

/// Execute a unary wide-integer operation (`0=neg, 1=bitnot`).
///
/// # Safety
///
/// `out` must be writable for `dst_bits`; `operand` must be an initialized wide slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_unop(
    arena: *const Arena,
    out: *mut u8,
    op: i32,
    operand: *const u8,
    dst_bits: i32,
    dst_signed: i32,
) {
    unsafe { __faber_clif_v1_wide_limbs_unop(arena, out, op, operand, dst_bits, dst_signed) };
}

/// Execute a masked binary bitwise operation (`0=and, 1=or, 2=xor`) on wide raw bits.
///
/// # Safety
///
/// `out` must be writable for `bits`; `lhs` and `rhs` must be initialized wide slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_bits_binop(
    arena: *const Arena,
    out: *mut u8,
    op: i32,
    lhs: *const u8,
    rhs: *const u8,
    bits: i32,
) {
    unsafe { __faber_clif_v1_wide_bits_binop(arena, out, op, lhs, rhs, bits) };
}

/// Execute masked bitwise complement on wide raw bits.
///
/// # Safety
///
/// `out` must be writable for `bits`; `operand` must be an initialized wide slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_bits_not(
    arena: *const Arena,
    out: *mut u8,
    operand: *const u8,
    bits: i32,
) {
    unsafe { __faber_clif_v1_wide_bits_not(arena, out, operand, bits) };
}

/// Execute masked logical shift (`0=shl, 1=shr`) on wide raw bits.
///
/// # Safety
///
/// `out` must be writable for `bits`; `operand` must be an initialized wide slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_bits_shift(
    arena: *const Arena,
    out: *mut u8,
    op: i32,
    operand: *const u8,
    count_lo: i64,
    count_hi: i64,
    bits: i32,
) {
    unsafe {
        __faber_clif_v1_wide_bits_shift(arena, out, op, operand, count_lo, count_hi, bits);
    }
}

/// Reinterpret fixed-width raw bits between `bits[W]`, `signed[W]`, and `unsigned[W]`.
///
/// # Safety
///
/// `out` must be writable for `dst_bits`; `operand` must be an initialized wide slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_reinterpret(
    arena: *const Arena,
    out: *mut u8,
    operand: *const u8,
    dst_bits: i32,
    dst_signed: i32,
    dst_is_bits: i32,
) {
    unsafe {
        __faber_clif_v1_wide_limbs_reinterpret(
            arena,
            out,
            operand,
            dst_bits,
            dst_signed,
            dst_is_bits,
        );
    }
}

/// Store a wide-limbs value into a destination width with policy (`0=trap, 1=wrap, 2=sat`).
///
/// # Safety
///
/// `out` must be writable for `dst_bits`; `operand` must be initialized; `trap_ptr` must be
/// null or address `trap_len` valid UTF-8 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_store(
    arena: *const Arena,
    out: *mut u8,
    operand: *const u8,
    dst_bits: i32,
    dst_signed: i32,
    policy: i32,
    trap_ptr: *const u8,
    trap_len: i64,
) {
    unsafe {
        __faber_clif_v1_wide_limbs_store(
            arena, out, operand, dst_bits, dst_signed, policy, trap_ptr, trap_len,
        );
    }
}

/// Store a wide-limbs value into a `<= 64`-bit integer range `[lo, hi]` with policy
/// (`0=trap, 1=wrap, 2=sat`), returning the low 64 bits and stashing the high half in
/// [`__faber_rt_v1_wide_hi`].
///
/// # Safety
///
/// `operand` must be initialized; `trap_ptr` must be null or address `trap_len` valid UTF-8 bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_to_narrow_store(
    arena: *const Arena,
    operand: *const u8,
    lo_lo: i64,
    lo_hi: i64,
    hi_lo: i64,
    hi_hi: i64,
    policy: i32,
    trap_ptr: *const u8,
    trap_len: i64,
) -> i64 {
    unsafe {
        __faber_clif_v1_wide_limbs_to_narrow_store(
            arena, operand, lo_lo, lo_hi, hi_lo, hi_hi, policy, trap_ptr, trap_len,
        )
    }
}

/// Compare two initialized wide-limbs values (`-1`, `0`, or `1`).
///
/// # Safety
///
/// `lhs` and `rhs` must be initialized wide slots.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_cmp(
    arena: *const Arena,
    lhs: *const u8,
    rhs: *const u8,
) -> i32 {
    unsafe { __faber_clif_v1_wide_limbs_cmp(arena, lhs, rhs) }
}

/// Compare a wide-limbs integer against an `f64` (`-1`, `0`, `1`, or `2` for NaN).
///
/// # Safety
///
/// `handle` must be an initialized wide slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_cmp_float(
    arena: *const Arena,
    handle: *const u8,
    float: f64,
) -> i32 {
    unsafe { __faber_clif_v1_wide_limbs_cmp_float(arena, handle, float) }
}

/// Render a wide-limbs integer or raw-bits value to a newly allocated arena text handle.
///
/// # Safety
///
/// `arena` must be live and `handle` must be an initialized wide slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_text(
    arena: *const Arena,
    handle: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_wide_limbs_text(arena, handle) }
}

/// Format a wide-limbs integer or raw-bits value using a `¶ "spec"` text handle.
///
/// # Safety
///
/// `arena` must be live; `handle` must be an initialized wide slot; `spec` must be a text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_format(
    arena: *const Arena,
    handle: *const u8,
    spec: *const u8,
) -> *const u8 {
    unsafe { __faber_clif_v1_wide_limbs_format(arena, handle, spec) }
}

/// Convert a wide-limbs integer to IEEE-754 float (`narrow`: `1` = f32, `0` = f64).
///
/// # Safety
///
/// `handle` must be an initialized wide slot.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_to_float(
    arena: *const Arena,
    handle: *const u8,
    narrow: i32,
) -> f64 {
    unsafe { __faber_clif_v1_wide_limbs_to_float(arena, handle, narrow) }
}

/// Convert an `f64` into a wide-limbs integer using rounding `mode`, setting parse status on failure.
///
/// # Safety
///
/// `out` must be writable for `dst_bits`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_from_float(
    arena: *const Arena,
    out: *mut u8,
    value: f64,
    mode: i32,
    dst_bits: i32,
    dst_signed: i32,
) {
    unsafe { __faber_clif_v1_wide_limbs_from_float(arena, out, value, mode, dst_bits, dst_signed) };
}

/// Parse a text handle into a wide-limbs integer using `radix`, setting parse status on failure.
///
/// # Safety
///
/// `out` must be writable for `dst_bits`; `text` must be a valid text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_rt_v1_wide_limbs_parse(
    arena: *const Arena,
    out: *mut u8,
    text: *const u8,
    radix: i32,
    dst_bits: i32,
    dst_signed: i32,
) {
    unsafe { __faber_clif_v1_wide_limbs_parse(arena, out, text, radix, dst_bits, dst_signed) };
}

/// Return the upper 64 bits produced by the most recent wide-to-narrow store call.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_wide_hi(arena: *const Arena) -> i64 {
    __faber_clif_v1_wide_hi(arena)
}

/// Return the status code (`0` = ok, nonzero = error/overflow) from the most recent wide store,
/// parse, or float-to-wide conversion.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_rt_v1_parse_status(arena: *const Arena) -> i32 {
    __faber_clif_v1_parse_status(arena)
}

#[cfg(test)]
#[path = "rt_v1_wide_test.rs"]
mod rt_v1_wide_test;
