//! The unbounded integer `inf`.
//!
//! A value is a handle to an immutable `Magnus`, the one bignum the compiler
//! ships (`crates/handroll/src/magnus.rs`, included by path so there is a
//! single implementation; the Rust runtime keeps a byte-identical copy).
//! Arithmetic is exact: `/` and `%` are the floor quotient and remainder, and
//! only a zero divisor fails.

use super::magnus::{Magnus, Radix};
use super::{exact_trap, exit_contract_trap, exit_trap, text_new};
use crate::arena::ArenaPointer;
use radix_runtime_contract::trap::{TrapKind, text as trap_text};
use std::cmp::Ordering;

pub(crate) fn make(arena: *const super::Arena, value: Magnus) -> *const u8 {
    arena.put_drop(value).cast::<u8>()
}

/// A pooled handle: the lowering releases it once its only use, as an operand
/// of the `inf` arithmetic it was materialized for, has read it.
pub(crate) fn make_pooled(arena: *const super::Arena, value: Magnus) -> *const u8 {
    let arena = crate::arena::arena_ref(arena);
    let handle = arena.put_inf(value);
    // The producing call holds the one reference; the destination local inherits it.
    arena.inf_refs.borrow_mut().insert(handle as usize, 1);
    handle.cast::<u8>()
}

/// Add one reference to a pooled handle; a root handle keeps no count.
///
/// # Safety
///
/// `handle` came from this module and is live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_retain(arena: *const super::Arena, handle: *const u8) {
    // SAFETY: the caller guarantees `handle` is a live handle of this module.
    if let Some(count) = crate::arena::arena_ref(arena)
        .inf_refs
        .borrow_mut()
        .get_mut(&(handle as usize))
    {
        *count += 1;
    }
}

/// # Safety
///
/// `handle` came from this module.
#[allow(clippy::cast_ptr_alignment)] // arena.put guarantees the Magnus alignment
unsafe fn big<'a>(handle: *const u8) -> &'a Magnus {
    unsafe { &*handle.cast::<Magnus>() }
}

/// The bignum behind an inf handle.
///
/// # Safety
///
/// `handle` came from this module.
pub(crate) unsafe fn magnus<'a>(handle: *const u8) -> &'a Magnus {
    unsafe { big(handle) }
}

/// Order of two inf handles, for the element comparisons of the runtime.
///
/// # Safety
///
/// Both handles came from this module.
pub(crate) unsafe fn order(a: *const u8, b: *const u8) -> Ordering {
    unsafe { big(a).cmp(big(b)) }
}

/// Decimal text of an inf handle.
///
/// # Safety
///
/// `handle` came from this module.
pub(crate) unsafe fn text(handle: *const u8) -> String {
    unsafe { big(handle) }.to_string_radix(Radix::Dec)
}

/// An inf holding `value`, as the canonical element payload: an integer in the
/// `i64` range is returned as `Some(bits)` for the plain integer tag.
///
/// # Safety
///
/// `handle` came from this module.
pub(crate) unsafe fn as_i64(handle: *const u8) -> Option<i64> {
    unsafe { big(handle) }.to_i64()
}

/// A finite float rounded to an integral binary value using the conversion mode.
fn rounded_float_integer(value: f64, mode: i32) -> Option<f64> {
    if !value.is_finite() {
        return None;
    }
    Some(match mode {
        0 => value.floor(),
        1 => value.ceil(),
        2 => {
            let lower = value.floor();
            let fraction = value - lower;
            if fraction < 0.5 {
                lower
            } else if fraction > 0.5 || lower.rem_euclid(2.0) != 0.0 {
                lower + 1.0
            } else {
                lower
            }
        }
        _ => value.trunc(),
    })
}

/// A finite float rounded to an unbounded integer; non-finite values set a conversion status.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_inf_from_float(
    arena: *const super::Arena,
    value: f64,
    mode: i32,
) -> *const u8 {
    let Some(value) = rounded_float_integer(value, mode) else {
        super::PARSE_STATUS.store(7, std::sync::atomic::Ordering::Relaxed);
        return std::ptr::null();
    };
    let Ok(integer) = Magnus::from_f64(value) else {
        super::PARSE_STATUS.store(7, std::sync::atomic::Ordering::Relaxed);
        return std::ptr::null();
    };
    super::PARSE_STATUS.store(0, std::sync::atomic::Ordering::Relaxed);
    make(arena, integer)
}

/// An inf from an `i64`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_inf_int(arena: *const super::Arena, value: i64) -> *const u8 {
    make_pooled(arena, Magnus::from_i64(value))
}

/// Release one reference to a pooled `inf` handle (from `inf_int`, `inf_wide`,
/// `wide_limbs_to_inf` or an arithmetic result) whose copies and last use the
/// caller has accounted for. The last reference drops the limbs now; the slot
/// is reused by the next pooled handle. A root handle keeps no count.
///
/// /// # Safety
///
/// `handle` is a pooled handle that nothing reads after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_release(
    arena: *const super::Arena,
    handle: *const u8,
) {
    let arena = crate::arena::arena_ref(arena);
    let remaining = arena
        .inf_refs
        .borrow_mut()
        .get_mut(&(handle as usize))
        .map(|count| {
            *count -= 1;
            *count
        });
    // A root handle, or one already released, keeps no count: nothing is freed.
    if remaining == Some(0) {
        arena.inf_refs.borrow_mut().remove(&(handle as usize));
        // SAFETY: the last reference is gone, so nothing reads the handle afterwards.
        unsafe { arena.release_inf(handle.cast_mut().cast::<Magnus>()) };
    }
}

/// An inf from a 128-bit exact intermediate (low half, high half).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_inf_wide(
    arena: *const super::Arena,
    low: i64,
    high: i64,
) -> *const u8 {
    make_pooled(arena, Magnus::from_i128(super::join_wide(low, high)))
}

/// An inf from its decimal digits (a constant).
///
/// # Safety
///
/// `digits` is a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_digits(
    arena: *const super::Arena,
    digits: *const u8,
) -> *const u8 {
    let source = super::text_str(unsafe { super::text_bytes(digits) });
    match Magnus::parse_decimal(&source) {
        Ok(value) => make(arena, value),
        Err(_) => exact_trap(trap_text::INF_MALFORMED_INTEGER_CONSTANT),
    }
}

/// The longest digit token a text-to-inf parse accepts, excluding one leading sign: the
/// runner's own ceiling, so both engines refuse the same inputs.
const PARSE_DIGIT_CEILING: usize = 1 << 17;

/// An inf parsed from `text` in `radix` (16, 8, 2, otherwise 10), or null for malformed text.
/// Sets the parse status to 0 or 1.
///
/// # Safety
///
/// `text` is a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_parse(
    arena: *const super::Arena,
    text: *const u8,
    radix: i32,
) -> *const u8 {
    let source = super::text_str(unsafe { super::text_bytes(text) });
    let digits = source.strip_prefix(['-', '+']).unwrap_or(&source);
    if digits.len() > PARSE_DIGIT_CEILING {
        exact_trap(&trap_text::inf_digit_ceiling_exceeded(PARSE_DIGIT_CEILING));
    }
    let radix = match radix {
        16 => Radix::Hex,
        8 => Radix::Oct,
        2 => Radix::Bin,
        _ => Radix::Dec,
    };
    if let Ok(value) = Magnus::parse_radix(&source, radix) {
        super::PARSE_STATUS.store(0, std::sync::atomic::Ordering::Relaxed);
        make(arena, value)
    } else {
        super::PARSE_STATUS.store(1, std::sync::atomic::Ordering::Relaxed);
        std::ptr::null()
    }
}

/// The runner's inclusive result bit ceiling for size-checked `inf` arithmetic.
const INF_BIT_CEILING: u64 = 1 << 31;
/// The runner's multiplication-work ceiling in 32-bit limb products.
const INF_MUL_WORK_CEILING: u64 = 1 << 27;

fn exhausted(operation: &str) -> ! {
    exact_trap(&trap_text::inf_size_exhausted(operation, INF_BIT_CEILING))
}

/// `left op right` for op 0 `+`, 1 `-`, 2 `*`, 3 `/`, 4 `%`, 5 `&`, 6 `|`,
/// 7 `^`, 8 left shift, 9 arithmetic right shift.
///
/// # Safety
///
/// Both handles came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_binary(
    arena: *const super::Arena,
    left: *const u8,
    right: *const u8,
    op: i32,
) -> *const u8 {
    let (a, b) = unsafe { (big(left), big(right)) };
    let value = match op {
        0 => {
            let value = a + b;
            if value.exceeds_ceiling(INF_BIT_CEILING) {
                exhausted("addition");
            }
            value
        }
        1 => {
            let value = a - b;
            if value.exceeds_ceiling(INF_BIT_CEILING) {
                exhausted("subtraction");
            }
            value
        }
        2 => {
            let limbs_a = a.bit_len().div_ceil(32);
            let limbs_b = b.bit_len().div_ceil(32);
            if limbs_a.saturating_mul(limbs_b) > INF_MUL_WORK_CEILING {
                exhausted("multiplication");
            }
            a.mul_within(b, INF_BIT_CEILING)
                .unwrap_or_else(|_| exhausted("multiplication"))
        }
        3 => a
            .div_floor(b)
            .unwrap_or_else(|_| exact_trap(trap_text::NUMERUS_DIVISION_FAILED)),
        4 => a
            .mod_floor(b)
            .unwrap_or_else(|_| exact_trap(trap_text::NUMERUS_DIVISION_FAILED)),
        5 => a.bit_and(b),
        6 => a.bit_or(b),
        7 => a.bit_xor(b),
        _ => exact_trap(trap_text::INF_UNSUPPORTED_OPERATION),
    };
    // Pooled with one reference for the destination: a tracked local releases it on
    // overwrite, while an untracked destination keeps it until teardown, as before.
    make_pooled(arena, value)
}

/// Exact sum of a list of inf handles; an empty list returns inf zero.
///
/// # Safety
///
/// `list` is a live runtime list whose elements carry `TAG_INF` handles or canonical integer payloads.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_sum_inf(
    arena: *const super::Arena,
    list: *const super::List,
) -> *const u8 {
    let mut total = Magnus::zero();
    for &(tag, bits) in &unsafe { super::list_ref(list) }.items {
        let item = match tag {
            super::TAG_INT => Magnus::from_i64(bits),
            super::TAG_U64 => Magnus::from_u64(u64::from_ne_bytes(bits.to_ne_bytes())),
            super::TAG_INF => unsafe { big(bits as *const u8) }.clone(),
            _ => exact_trap(trap_text::INF_SUM_ELEMENT_TYPE_MISMATCH),
        };
        total = &total + &item;
        if total.exceeds_ceiling(INF_BIT_CEILING) {
            exhausted("summa");
        }
    }
    make(arena, total)
}

/// Shift an inf left (0) or right (1), enforcing the runner's shift errors and size ceiling.
///
/// # Safety
///
/// Both handles came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_shift(
    arena: *const super::Arena,
    value: *const u8,
    count: *const u8,
    direction: i32,
) -> *const u8 {
    let (value, count) = unsafe { (big(value), big(count)) };
    if count.is_negative() {
        exit_contract_trap(
            radix_runtime_contract::trap::Trap::NegativeShiftCount,
            TrapKind::ProgramLogic,
        );
    }
    let shifted = match direction {
        0 => {
            if value.is_zero() {
                Magnus::zero()
            } else {
                const BIT_CEILING: u64 = 1 << 31;
                let count = count
                    .to_u64()
                    .unwrap_or_else(|| exact_trap(trap_text::INF_SIZE_EXHAUSTED_IN_SHIFT));
                value
                    .shl_within(count, BIT_CEILING)
                    .unwrap_or_else(|_| exact_trap(trap_text::INF_SIZE_EXHAUSTED_IN_SHIFT))
            }
        }
        1 => value.shr(count.to_u64().unwrap_or(u64::MAX)),
        _ => exact_trap(trap_text::INF_INVALID_SHIFT_OPERATION),
    };
    make(arena, shifted)
}

/// An inf as an IEEE float. Width codes are 0 `f64`, 1 `f32`, 2 `f16`, 3 `bf16`.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_float(
    _arena: *const super::Arena,
    value: *const u8,
    width: i32,
) -> f64 {
    let value = unsafe { big(value) };
    match width {
        1 | 3 => f64::from(f32::from_bits(super::f64_to_f32_bits(to_f64_round_to_odd(
            value,
        )))),
        2 => {
            if value
                .abs()
                .to_u64()
                .is_none_or(|magnitude| magnitude >= 65_520)
            {
                if value.is_negative() {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                }
            } else {
                value.to_f64()
            }
        }
        _ => value.to_f64(),
    }
}

/// Intermediate used to avoid double-rounding an exact integer through `f64` and then `f32`.
fn to_f64_round_to_odd(value: &Magnus) -> f64 {
    let length = value.bit_len();
    if length <= 53 {
        return value.to_f64();
    }
    let sign = if value.is_negative() { -1.0 } else { 1.0 };
    if length > 1024 {
        return sign * f64::INFINITY;
    }
    let drop = length - 53;
    let magnitude = value.abs();
    let top = magnitude.shr(drop);
    let sticky = top.shl(drop).map_or(true, |rebuilt| rebuilt != magnitude);
    let mut mantissa = top.to_u64().unwrap_or(0);
    if sticky {
        mantissa |= 1;
    }
    #[allow(clippy::cast_precision_loss)]
    let scaled = mantissa as f64 * f64::from_bits((1023 + drop) << 52);
    sign * scaled
}

/// Compare an inf handle with a decimal handle exactly; the result is -1, 0, or 1.
///
/// # Safety
///
/// Both handles came from their respective runtime modules.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_dec_compare(
    _arena: *const super::Arena,
    integer: *const u8,
    decimal: *const u8,
) -> i32 {
    let integer = unsafe { big(integer) };
    match unsafe { crate::dec::compare_integer(integer, decimal) } {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

/// Compare an inf handle with an f64 exactly; 2 denotes an unordered NaN.
///
/// # Safety
///
/// `integer` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_float_compare(
    _arena: *const super::Arena,
    integer: *const u8,
    float: f64,
) -> i32 {
    let integer = unsafe { big(integer) };
    if float.is_nan() {
        return 2;
    }
    if float == f64::INFINITY {
        return -1;
    }
    if float == f64::NEG_INFINITY {
        return 1;
    }
    let truncated = float.trunc();
    let Ok(whole) = Magnus::from_f64(truncated) else {
        return 2;
    };
    match integer.cmp(&whole) {
        Ordering::Less => -1,
        Ordering::Greater => 1,
        Ordering::Equal if float > truncated => -1,
        Ordering::Equal if float < truncated => 1,
        Ordering::Equal => 0,
    }
}

/// Whether an inf holds a negative value: (value) -> 1 when negative, else 0.
/// Lets the compiler keep the pack failure identities apart (a negative
/// source is not a width overflow) without re-deriving the sign from digits.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_negative(
    _arena: *const super::Arena,
    value: *const u8,
) -> i8 {
    i8::from(unsafe { big(value) }.is_negative())
}

/// A nonnegative inf as fixed-width, zero-padded lowercase digits in radix 2, 8 or 16.
/// Returns null for negative values, unsupported radices or a digit count beyond `width`.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_pack(
    arena: *const super::Arena,
    value: *const u8,
    width: i64,
    radix: i32,
) -> *const u8 {
    let value = unsafe { big(value) };
    if value.is_negative() {
        return std::ptr::null();
    }
    let radix = match radix {
        2 => Radix::Bin,
        8 => Radix::Oct,
        16 => Radix::Hex,
        _ => return std::ptr::null(),
    };
    let digits = value.to_string_radix(radix);
    let width = usize::try_from(width).unwrap_or(0);
    if digits.len() > width {
        return std::ptr::null();
    }
    text_new(arena, format!("{digits:0>width$}").as_bytes())
}

/// Trap an inf store with the same exact value and contextual suffix as a bounded integer store.
///
/// # Safety
///
/// `value` is a live inf handle; `suffix` is null or points to `length` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_trap_store_inf(
    _arena: *const super::Arena,
    value: *const u8,
    suffix: *const u8,
    length: i64,
    unsigned_slot: i8,
) -> ! {
    let number = unsafe { big(value) };
    let length = usize::try_from(length).unwrap_or(0);
    let bytes = if suffix.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(suffix, length) }
    };
    let mut message = format!("{}{}", number, String::from_utf8_lossy(bytes));
    if number.is_negative() && unsigned_slot != 0 {
        message.push_str(trap_text::UNSIGNED_SLOT_NEGATIVE);
    }
    exit_trap(&message, TrapKind::ProgramLogic)
}

/// `-value`.
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_neg(
    arena: *const super::Arena,
    value: *const u8,
) -> *const u8 {
    let value = unsafe { big(value) };
    make(arena, -value)
}

/// `inf` as minimal two's-complement byte list, using big-endian when `big_endian` is nonzero.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_to_bytes(
    arena: *const super::Arena,
    value: *const u8,
    big_endian: i32,
) -> *mut super::List {
    let bytes = if big_endian != 0 {
        unsafe { big(value) }.to_bytes_be()
    } else {
        unsafe { big(value) }.to_bytes_le()
    };
    let cells = bytes
        .into_iter()
        .map(|byte| (super::TAG_BITS, i64::from(byte)))
        .collect::<Vec<_>>();
    super::list_new_from(arena, &cells)
}

/// Decode raw byte-cell payloads as a two's-complement `inf`.
///
/// # Safety
///
/// `list` is a live runtime list of byte cells.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_from_bytes(
    arena: *const super::Arena,
    list: *const super::List,
    big_endian: i32,
) -> *const u8 {
    let bytes = unsafe { super::list_ref(list) }
        .items
        .iter()
        .map(|&(_, bits)| bits.to_le_bytes()[0])
        .collect::<Vec<_>>();
    let value = if big_endian != 0 {
        Magnus::from_bytes_be(&bytes)
    } else {
        Magnus::from_bytes_le(&bytes)
    };
    make(arena, value)
}

/// `inf` as minimal two's-complement packed byte list, using big-endian when `big_endian` is nonzero.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_to_packed_bytes(
    arena: *const super::Arena,
    value: *const u8,
    big_endian: i32,
) -> *mut crate::packed_byte_list::PackedByteList {
    let bytes = if big_endian != 0 {
        unsafe { big(value) }.to_bytes_be()
    } else {
        unsafe { big(value) }.to_bytes_le()
    };
    crate::packed_byte_list::packed_new_from(arena, &bytes)
}

/// Decode a packed byte list as a two's-complement `inf`.
///
/// # Safety
///
/// `list` is a live runtime `PackedByteList`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_from_packed_bytes(
    arena: *const super::Arena,
    list: *const crate::packed_byte_list::PackedByteList,
    big_endian: i32,
) -> *const u8 {
    let bytes = unsafe { crate::packed_byte_list::packed_ref(list) }
        .items
        .as_slice();
    let value = if big_endian != 0 {
        Magnus::from_bytes_be(bytes)
    } else {
        Magnus::from_bytes_le(bytes)
    };
    make(arena, value)
}

/// An `inf` as its nearest binary64 value.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_to_float(
    _arena: *const super::Arena,
    value: *const u8,
) -> f64 {
    unsafe { big(value).to_f64() }
}

/// Three-way comparison: -1, 0 or 1.
///
/// # Safety
///
/// Both handles came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_compare(
    _arena: *const super::Arena,
    left: *const u8,
    right: *const u8,
) -> i32 {
    match unsafe { order(left, right) } {
        Ordering::Less => -1,
        Ordering::Equal => 0,
        Ordering::Greater => 1,
    }
}

/// The exact unbounded-integer `≈`: `10^9 · |a − b| ≤ max(|a|, |b|)`.
///
/// Mirrors `radix-mir-values::inf::fuzzy_equal`, the golden authority: the
/// `Magnus` path applies no arithmetic resource ceilings to these exact
/// intermediates, so a bounded and an unbounded operand follow one rule.
///
/// # Safety
///
/// Both handles came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_approx_inf(
    _arena: *const super::Arena,
    left: *const u8,
    right: *const u8,
) -> i8 {
    let (a, b) = unsafe { (big(left), big(right)) };
    let scaled = (a - b).abs() * Magnus::from_i128(1_000_000_000);
    i8::from(scaled <= a.abs().max(b.abs()))
}

/// Decimal text of an inf.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_text(
    arena: *const super::Arena,
    value: *const u8,
) -> *const u8 {
    text_new(arena, unsafe { text(value) }.as_bytes())
}

/// The integer in `[low, high]`; parse status 2 (out of range) and 0 returned
/// when it does not fit.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_to_int(
    _arena: *const super::Arena,
    value: *const u8,
    low: i64,
    high: i64,
) -> i64 {
    let value = unsafe { big(value) };
    match value.to_i64() {
        Some(integer) if integer >= low && integer <= high => {
            super::PARSE_STATUS.store(0, std::sync::atomic::Ordering::Relaxed);
            integer
        }
        _ => {
            super::PARSE_STATUS.store(6, std::sync::atomic::Ordering::Relaxed);
            0
        }
    }
}

/// An inf as an unsigned 64-bit value carried in the i64 bit pattern; status 0 means success, 6 means out of range.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_to_u64(
    _arena: *const super::Arena,
    value: *const u8,
) -> i64 {
    if let Some(integer) = unsafe { big(value) }.to_u64() {
        super::PARSE_STATUS.store(0, std::sync::atomic::Ordering::Relaxed);
        i64::from_ne_bytes(integer.to_ne_bytes())
    } else {
        super::PARSE_STATUS.store(6, std::sync::atomic::Ordering::Relaxed);
        0
    }
}

/// An inf as open data: a plain integer payload when it fits `i64`, else an
/// inf payload.
///
/// # Safety
///
/// `value` came from this module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_box(
    arena: *const super::Arena,
    value: *const u8,
) -> *const super::Present {
    let (tag, bits) = match unsafe { as_i64(value) } {
        Some(integer) => (super::TAG_INT, integer),
        None => (super::TAG_INF, value as i64),
    };
    super::__faber_clif_v1_opt_some(arena, tag, bits)
}

/// The inf an open-data box holds (an integer or an inf payload), or null.
///
/// # Safety
///
/// `value` is null or a live boxed payload.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_inf_unbox(
    arena: *const super::Arena,
    value: *const super::Present,
) -> *const u8 {
    match unsafe { value.as_ref() } {
        Some(present) if present.tag == super::TAG_INT => {
            make(arena, Magnus::from_i64(present.bits))
        }
        Some(present) if present.tag == super::TAG_U64 => {
            make(arena, Magnus::from_u64(present.bits.cast_unsigned()))
        }
        Some(present) if present.tag == super::TAG_INF => present.bits as *const u8,
        _ => std::ptr::null(),
    }
}

#[cfg(test)]
#[path = "inf_test.rs"]
mod tests;
