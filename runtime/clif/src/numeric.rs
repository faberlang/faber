//! Wide exact integer arithmetic, float bit conversions, scalar math, parsing,
//! and binary scalar/list rewidthing.

use radix_runtime_contract::trap::ConversionTrap;
use radix_runtime_contract::trap::text as trap_text;

use crate::arena::Arena;
use crate::list::{List, list_mut, list_new_from, list_ref};
use crate::text::{text_bytes, text_new, text_str};
use crate::values::{TAG_BITS, TAG_FLOAT, TAG_FLOAT32, TAG_INF, TAG_INT, TAG_U64};
use crate::{emit, exact_trap, param_float};

/// Print one signed integer line for an exact intermediate beyond the 64-bit
/// carrier, given as its low and high halves.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_print_wide(
    _arena: *const Arena,
    stream: i32,
    low: i64,
    high: i64,
) {
    emit(stream, &join_wide(low, high).to_string());
}

/// Render an exact intermediate as text.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_text_from_wide(
    arena: *const Arena,
    low: i64,
    high: i64,
) -> *const u8 {
    text_new(arena, join_wide(low, high).to_string().as_bytes())
}

/// Inclusive exact integer bounds: the union of signed and unsigned 64-bit ranges.
pub(crate) const EXACT_MIN: i128 = i64::MIN as i128;
pub(crate) const EXACT_MAX: i128 = u64::MAX as i128;

/// High half of the latest wide result (the runtime is single-threaded).
#[cfg(test)]
pub(crate) static WIDE_HIGH: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);
#[cfg(not(test))]
static WIDE_HIGH: std::sync::atomic::AtomicI64 = std::sync::atomic::AtomicI64::new(0);

pub(crate) fn join_wide(low: i64, high: i64) -> i128 {
    (i128::from(high) << 64) | i128::from(low.cast_unsigned())
}

pub(crate) fn return_wide(value: i128) -> i64 {
    let [
        lo0,
        lo1,
        lo2,
        lo3,
        lo4,
        lo5,
        lo6,
        lo7,
        hi0,
        hi1,
        hi2,
        hi3,
        hi4,
        hi5,
        hi6,
        hi7,
    ] = value.to_le_bytes();
    let high = i64::from_le_bytes([hi0, hi1, hi2, hi3, hi4, hi5, hi6, hi7]);
    WIDE_HIGH.store(high, std::sync::atomic::Ordering::Relaxed);
    i64::from_le_bytes([lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7])
}

/// Exact product of two intermediates; outside the exact range is an overflow.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_wide_mul(
    _arena: *const Arena,
    a_low: i64,
    a_high: i64,
    b_low: i64,
    b_high: i64,
) -> i64 {
    let product = join_wide(a_low, a_high).checked_mul(join_wide(b_low, b_high));
    match product {
        Some(value) if (EXACT_MIN..=EXACT_MAX).contains(&value) => return_wide(value),
        _ => exact_trap(trap_text::NUMERUS_OVERFLOW),
    }
}

/// Floor quotient (`remainder == 0`) or floor remainder of two intermediates.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_wide_div(
    _arena: *const Arena,
    a_low: i64,
    a_high: i64,
    b_low: i64,
    b_high: i64,
    remainder: i32,
) -> i64 {
    let (a, b) = (join_wide(a_low, a_high), join_wide(b_low, b_high));
    if b == 0 {
        exact_trap(trap_text::NUMERUS_DIVISION_FAILED);
    }
    let quotient = a / b;
    let floored = if a % b != 0 && ((a < 0) != (b < 0)) {
        quotient - 1
    } else {
        quotient
    };
    if remainder == 0 {
        return_wide(floored)
    } else {
        return_wide(a - b * floored)
    }
}

/// The high half of the latest wide result.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_wide_hi(_arena: *const Arena) -> i64 {
    WIDE_HIGH.load(std::sync::atomic::Ordering::Relaxed)
}

/// `f32` to the nearest `f16` pattern, ties to even.
fn f32_to_f16(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7e00;
    }
    let bits = x.to_bits();
    let sign = u16::try_from((bits >> 16) & 0x8000).unwrap_or_default();
    let exponent = i32::try_from((bits >> 23) & 0xff).unwrap_or_default();
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00;
    }
    let biased = exponent - 127 + 15;
    if biased >= 0x1f {
        return sign | 0x7c00;
    }
    if biased <= 0 {
        if biased < -10 {
            return sign;
        }
        let shift = u32::try_from(14 - biased).unwrap_or_default();
        let half = mantissa | 0x80_0000;
        let rounded = half + (1 << (shift - 1)) - 1 + ((half >> shift) & 1);
        return sign | u16::try_from(rounded >> shift).unwrap_or_default();
    }
    let biased_u16 = u16::try_from(biased).unwrap_or_default();
    let round_bits = mantissa & 0x1fff;
    let mut half_mantissa = u16::try_from(mantissa >> 13).unwrap_or_default();
    if round_bits > 0x1000 || (round_bits == 0x1000 && (half_mantissa & 1) == 1) {
        half_mantissa += 1;
        if half_mantissa == 0x400 {
            return sign | ((biased_u16 + 1) << 10);
        }
    }
    sign | (biased_u16 << 10) | half_mantissa
}

/// An `f16` pattern as `f32` (infinities and NaNs keep their sign).
fn f16_to_f32(bits: u16) -> f32 {
    let negative = bits & 0x8000 != 0;
    let exponent = i32::from((bits >> 10) & 0x1f);
    let mantissa = f32::from(bits & 0x3ff);
    let magnitude = if exponent == 0 {
        mantissa * 2f32.powi(-24)
    } else if exponent == 0x1f {
        if bits.trailing_zeros() >= 10 {
            f32::INFINITY
        } else {
            f32::NAN
        }
    } else {
        (1.0 + mantissa / 1024.0) * 2f32.powi(exponent - 15)
    };
    if negative { -magnitude } else { magnitude }
}

/// The `f64` carrier bits of a binary32 pattern. A NaN keeps its sign and its whole payload,
/// quiet bit included, so a signaling NaN is not quieted on the way in; the hardware widening
/// would set the quiet bit.
fn f32_pattern_to_carrier_bits(pattern: u32) -> u64 {
    let wide = f32::from_bits(pattern);
    if wide.is_nan() {
        let sign = u64::from(pattern >> 31) << 63;
        return sign | (0x7ff_u64 << 52) | (u64::from(pattern & 0x007f_ffff) << 29);
    }
    f64::from(wide).to_bits()
}

/// The binary32 pattern of an `f64` carrier, the inverse of [`f32_pattern_to_carrier_bits`]: a NaN
/// keeps its sign and payload bits instead of being quieted.
fn carrier_bits_to_f32_pattern(bits: u64) -> u32 {
    let value = f64::from_bits(bits);
    if value.is_nan() {
        let sign = u32::try_from(bits >> 63).unwrap_or_default() << 31;
        let payload = u32::try_from((bits >> 29) & 0x007f_ffff).unwrap_or_default();
        return sign | 0x7f80_0000 | if payload == 0 { 0x0040_0000 } else { payload };
    }
    f64_to_f32_bits(value)
}

/// Convert an `f64` carrier bit pattern to its binary32 pattern using the
/// runtime's existing rounding and NaN payload rules.
#[must_use]
pub fn f32_bits_from_carrier(bits: u64) -> u32 {
    carrier_bits_to_f32_pattern(bits)
}

/// The `f64` carrier bit pattern for an IEEE binary16 pattern, preserving NaN sign and payload
/// bits (including signaling NaNs) without quieting them.
pub(crate) fn f16_pattern_to_carrier_bits(pattern: u16) -> u64 {
    if pattern & 0x7c00 == 0x7c00 && pattern & 0x03ff != 0 {
        let sign = u64::from(pattern >> 15) << 63;
        return sign | (0x7ff_u64 << 52) | (u64::from(pattern & 0x03ff) << 42);
    }
    f64::from(f16_to_f32(pattern)).to_bits()
}

/// The IEEE binary16 pattern of an `f64` carrier, the inverse of [`f16_pattern_to_carrier_bits`].
pub(crate) fn carrier_bits_to_f16_pattern(bits: u64) -> u16 {
    let value = f64::from_bits(bits);
    if value.is_nan() {
        let sign = u16::try_from((bits >> 63) & 1).unwrap_or_default() << 15;
        let payload = u16::try_from((bits >> 42) & 0x03ff).unwrap_or_default();
        return sign | 0x7c00 | if payload == 0 { 0x0200 } else { payload };
    }
    f32_to_f16(f32::from_bits(f64_to_f32_bits(value)))
}

/// The `f64` carrier bit pattern for a bfloat16 pattern, preserving NaN sign and payload bits
/// (including signaling NaNs) without quieting them.
pub(crate) fn bf16_pattern_to_carrier_bits(pattern: u16) -> u64 {
    if pattern & 0x7f80 == 0x7f80 && pattern & 0x007f != 0 {
        let sign = u64::from(pattern >> 15) << 63;
        return sign | (0x7ff_u64 << 52) | (u64::from(pattern & 0x007f) << 45);
    }
    f64::from(f32::from_bits(u32::from(pattern) << 16)).to_bits()
}

/// The bfloat16 pattern of an `f64` carrier, the inverse of [`bf16_pattern_to_carrier_bits`].
pub(crate) fn carrier_bits_to_bf16_pattern(bits: u64) -> u16 {
    let value = f64::from_bits(bits);
    if value.is_nan() {
        let sign = u16::try_from((bits >> 63) & 1).unwrap_or_default() << 15;
        let payload = u16::try_from((bits >> 45) & 0x007f).unwrap_or_default();
        return sign | 0x7f80 | if payload == 0 { 0x0040 } else { payload };
    }
    let f32_bits = f64_to_f32_bits(value);
    let round_bit = (f32_bits >> 16) & 1;
    let rounded = f32_bits.wrapping_add(0x7fff_u32 + round_bit);
    u16::try_from(rounded >> 16).unwrap_or_default()
}

/// The `b16` pattern of an `f16` value held as `f64`; a NaN keeps its sign
/// and top payload bits and never collapses to infinity.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_f16_to_bits(_arena: *const Arena, value: f64) -> i64 {
    let wide = f64_to_f32_bits(value);
    if value.is_nan() {
        let payload = ((wide >> 13) & 0x03ff).max(0x0200);
        return i64::from(((wide >> 16) & 0x8000) | 0x7c00 | payload);
    }
    i64::from(f32_to_f16(f32::from_bits(wide)))
}

/// The `f16` value of a `b16` pattern, held as `f64`; a NaN keeps its
/// payload.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_f16_from_bits(_arena: *const Arena, pattern: i64) -> f64 {
    let [lo, hi, ..] = pattern.to_le_bytes();
    let bits = u16::from_le_bytes([lo, hi]);
    if bits & 0x7c00 == 0x7c00 && bits & 0x03ff != 0 {
        let sign = u32::from(bits >> 15) << 31;
        let payload = u32::from(bits & 0x03ff) << 13;
        return f64::from(f32::from_bits(sign | 0x7f80_0000 | payload));
    }
    f64::from(f16_to_f32(bits))
}

/// Round `value` once into the packed parameterized float format `(signed << 16) | (E << 8) | M`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_param_float_round(
    _arena: *const Arena,
    value: f64,
    packed_fmt: i32,
) -> f64 {
    param_float::round(value, packed_fmt)
}

/// Saturating-round `value` into the packed parameterized float format.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_param_float_saturating_round(
    _arena: *const Arena,
    value: f64,
    packed_fmt: i32,
) -> f64 {
    param_float::saturating_round(value, packed_fmt)
}

/// Encode `value` into the packed parameterized float format's bit pattern.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_param_float_to_bits(
    _arena: *const Arena,
    value: f64,
    packed_fmt: i32,
) -> i64 {
    param_float::to_bits(value, packed_fmt)
}

/// Decode a packed parameterized float bit pattern into exact `f64`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_param_float_from_bits(
    _arena: *const Arena,
    pattern: i64,
    packed_fmt: i32,
) -> f64 {
    param_float::from_bits(pattern, packed_fmt)
}

/// Compute single-rounded `value * 2^exp` in the packed binary float format.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_float_ldexp(
    _arena: *const Arena,
    value: f64,
    exp: i64,
    unsigned_exp: i8,
    packed_fmt: i32,
) -> f64 {
    param_float::ldexp(value, exp, unsigned_exp, packed_fmt)
}

/// Compute exact single-rounded fused multiply-add `a * b + c` in the packed binary float format.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_float_fma(
    _arena: *const Arena,
    a: f64,
    b: f64,
    c: f64,
    packed_fmt: i32,
) -> f64 {
    param_float::fma(a, b, c, packed_fmt)
}

/// The outcome of the latest parse: 0 ok, 1 malformed integer, 2 integer out
/// of range, 3 malformed float.
pub(crate) static PARSE_STATUS: std::sync::atomic::AtomicI32 = std::sync::atomic::AtomicI32::new(0);

/// Parse a text as an integer in `radix`; a malformed text or a value outside
/// `[low, high]` sets a nonzero status and returns 0.
///
/// # Safety
///
/// `text` is a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_parse_int(
    _arena: *const Arena,
    text: *const u8,
    radix: i32,
    low: i64,
    high: i64,
) -> i64 {
    let source = text_str(unsafe { text_bytes(text) });
    let radix = u32::try_from(radix).unwrap_or(10);
    let (status, value) = match i128::from_str_radix(&source, radix) {
        Err(_) => (1, 0),
        Ok(parsed) => {
            if parsed >= i128::from(low) && parsed <= i128::from(high) {
                (0, i64::try_from(parsed).unwrap_or(0))
            } else {
                (2, 0)
            }
        }
    };
    PARSE_STATUS.store(status, std::sync::atomic::Ordering::Relaxed);
    value
}

/// Parse an unsigned 64-bit integer in `radix`, retaining its exact bit pattern.
///
/// # Safety
///
/// `text` is a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_parse_u64(
    _arena: *const Arena,
    text: *const u8,
    radix: i32,
) -> i64 {
    let source = text_str(unsafe { text_bytes(text) });
    let radix = u32::try_from(radix).unwrap_or(10);
    let unsigned = source.strip_prefix('+').unwrap_or(&source);
    let negative = unsigned.strip_prefix('-');
    let digits = negative.unwrap_or(unsigned);
    let valid = !digits.is_empty() && digits.chars().all(|digit| digit.is_digit(radix));
    let (status, value) = if !valid {
        (1, 0)
    } else if negative.is_some() {
        (2, 0)
    } else {
        match u64::from_str_radix(digits, radix) {
            Ok(parsed) => (0, i64::from_ne_bytes(parsed.to_ne_bytes())),
            Err(_) => (2, 0),
        }
    };
    PARSE_STATUS.store(status, std::sync::atomic::Ordering::Relaxed);
    value
}

/// Parse a text as a float; a malformed text sets status 3 and returns 0.
///
/// # Safety
///
/// `text` is a well-formed text handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_parse_f64(_arena: *const Arena, text: *const u8) -> f64 {
    let source = text_str(unsafe { text_bytes(text) });
    let (status, value) = match source.parse::<f64>() {
        Ok(parsed) => (0, parsed),
        Err(_) => (3, 0.0),
    };
    PARSE_STATUS.store(status, std::sync::atomic::Ordering::Relaxed);
    value
}

/// The outcome of the latest parse.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_parse_status(_arena: *const Arena) -> i32 {
    PARSE_STATUS.load(std::sync::atomic::Ordering::Relaxed)
}

/// The conversion fault a nonzero parse/conversion status names.
///
/// The rows are the runner's status table: 2 is an unparsed or out-of-range text,
/// 3 a malformed float, 4/5 a decimal that does not fit or cannot be computed,
/// 6 an unbounded integer outside the integer cell, 7 a float outside an integer cell, and every
/// other code the generic text-to-integer failure.
#[must_use]
pub fn convert_fault(status: i32) -> ConversionTrap {
    ConversionTrap::from_status(status)
}

/// The failure text of a nonzero parse status (the runner's wording).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_convert_message(arena: *const Arena, status: i32) -> *const u8 {
    let message = convert_fault(status).text();
    text_new(arena, message.as_bytes())
}

/// Scalar math the instruction set lacks: 0 exp, 1 ln, 2 log10, 3 sin,
/// 4 cos, 5 tan, 6 cbrt, 7 asin, 8 acos, 9 atan, 10 sinh, 11 cosh, 12 tanh,
/// 13 asinh, 14 acosh, 15 atanh, 16 exp2, 17 log2, 18 expm1, 19 log1p
/// (the same libm calls the runner makes).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_math_f64(_arena: *const Arena, op: i32, value: f64) -> f64 {
    match op {
        0 => value.exp(),
        1 => value.ln(),
        2 => value.log10(),
        3 => value.sin(),
        4 => value.cos(),
        6 => value.cbrt(),
        7 => value.asin(),
        8 => value.acos(),
        9 => value.atan(),
        10 => value.sinh(),
        11 => value.cosh(),
        12 => value.tanh(),
        13 => value.asinh(),
        14 => value.acosh(),
        15 => value.atanh(),
        16 => value.exp2(),
        17 => value.log2(),
        18 => value.exp_m1(),
        19 => value.ln_1p(),
        _ => value.tan(),
    }
}

/// `atan2(y, x)`: the quadrant-aware arctangent (the runner's libm call).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_float_atan2(_arena: *const Arena, y: f64, x: f64) -> f64 {
    y.atan2(x)
}

/// `hypot(y, x)`: the two-operand hypotenuse (the runner's libm call).
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_float_hypot(_arena: *const Arena, y: f64, x: f64) -> f64 {
    y.hypot(x)
}

/// `a % b` on floats: `fmod`, the sign of the dividend.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_float_rem(_arena: *const Arena, a: f64, b: f64) -> f64 {
    a % b
}

/// The exact integer `≈`: `10^9 · |a − b| ≤ max(|a|, |b|)`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_approx_int(_arena: *const Arena, left: i64, right: i64) -> i8 {
    let (x, y) = (i128::from(left), i128::from(right));
    i8::from(1_000_000_000 * (x - y).abs() <= x.abs().max(y.abs()))
}

/// Decode `bytes` (up to 8 bytes) in big- or little-endian order into a 64-bit pattern.
fn decode_order_pattern(bytes: &[u8], big_endian: bool) -> u64 {
    let mut pattern = 0_u64;
    if big_endian {
        for &byte in bytes {
            pattern = (pattern << 8) | u64::from(byte);
        }
    } else {
        for (index, &byte) in bytes.iter().enumerate() {
            pattern |= u64::from(byte) << (8 * index);
        }
    }
    pattern
}

/// Append the lowest `width` bytes of `pattern` in big- or little-endian order.
fn push_order_bytes(out: &mut Vec<u8>, pattern: u64, width: usize, big_endian: bool) {
    if big_endian {
        out.extend_from_slice(&pattern.to_be_bytes()[8 - width..]);
    } else {
        out.extend_from_slice(&pattern.to_le_bytes()[..width]);
    }
}

/// A scalar read from a list of bytes; see the generator's `LIST_READ_SCALAR`.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_read_scalar(
    _arena: *const Arena,
    list: *const List,
    width: i32,
    flags: i32,
) -> i64 {
    let width = usize::try_from(width).unwrap_or(0).min(8);
    let items = &unsafe { list_ref(list) }.items;
    let mut bytes = [0_u8; 8];
    for (slot, &(_, bits)) in bytes.iter_mut().zip(items.iter()).take(width) {
        *slot = bits.to_le_bytes()[0];
    }
    decode_scalar_pattern(&bytes[..width], flags)
}

/// Apply the shared read-scalar decode to collected bytes: endian order, the
/// f32 carrier narrow, and the signed sign-extension.
pub(crate) fn decode_scalar_pattern(bytes: &[u8], flags: i32) -> i64 {
    let width = bytes.len();
    let pattern = decode_order_pattern(bytes, flags & 1 != 0);
    if flags & 4 != 0 {
        let bits = match width {
            2 if flags & 8 != 0 => {
                let low = u16::try_from(pattern & u64::from(u16::MAX)).unwrap_or_default();
                bf16_pattern_to_carrier_bits(low)
            }
            2 => {
                let low = u16::try_from(pattern & u64::from(u16::MAX)).unwrap_or_default();
                f16_pattern_to_carrier_bits(low)
            }
            4 => {
                let low = u32::try_from(pattern & u64::from(u32::MAX)).unwrap_or_default();
                f32_pattern_to_carrier_bits(low)
            }
            _ => pattern,
        };
        return bits.cast_signed();
    }
    if flags & 2 != 0 && width < 8 {
        let shift = 64 - 8 * u32::try_from(width).unwrap_or(0);
        return (pattern << shift).cast_signed() >> shift;
    }
    pattern.cast_signed()
}

/// Encode one scalar payload pattern into `out` using the shared `SCALAR_BYTES`
/// flag contract (bit 0: big-endian, bit 2: float narrow, bit 3: bf16 vs f16).
pub(crate) fn encode_scalar_bytes(bits: i64, width: usize, flags: i32, out: &mut Vec<u8>) {
    let width = width.min(8);
    let pattern = if flags & 4 != 0 {
        match width {
            2 if flags & 8 != 0 => u64::from(carrier_bits_to_bf16_pattern(bits.cast_unsigned())),
            2 => u64::from(carrier_bits_to_f16_pattern(bits.cast_unsigned())),
            4 => u64::from(carrier_bits_to_f32_pattern(bits.cast_unsigned())),
            _ => bits.cast_unsigned(),
        }
    } else {
        bits.cast_unsigned()
    };
    push_order_bytes(out, pattern, width, flags & 1 != 0);
}

/// Regroup raw bytes into a list of `to`-bit elements; returns null when the
/// byte count does not divide evenly into target elements.
pub(crate) fn rewidth_byte_slice(
    arena: *const Arena,
    bytes: &[u8],
    to: i32,
    flags: i32,
) -> *mut List {
    let to = usize::try_from(to / 8).unwrap_or(1).clamp(1, 8);
    if !bytes.len().is_multiple_of(to) {
        return std::ptr::null_mut();
    }
    let big = flags & 1 != 0;
    let kind = (flags >> 1) & 3;
    let raw_tag = TAG_BITS + i32::try_from(to.trailing_zeros()).unwrap_or(0);
    let out: Vec<(i32, i64)> = bytes
        .chunks_exact(to)
        .map(|chunk| rewidth_cell(decode_order_pattern(chunk, big), kind, to, raw_tag, flags))
        .collect();
    list_new_from(arena, &out)
}

/// A scalar written as bytes in the byte order of a flag; see the generator's
/// `SCALAR_BYTES`.
#[unsafe(no_mangle)]
pub extern "C" fn __faber_clif_v1_scalar_bytes(
    arena: *const Arena,
    bits: i64,
    width: i32,
    flags: i32,
) -> *mut List {
    let width = usize::try_from(width).unwrap_or(0).min(8);
    let mut bytes = Vec::with_capacity(width);
    encode_scalar_bytes(bits, width, flags, &mut bytes);
    list_new_from(
        arena,
        &bytes
            .into_iter()
            .map(|byte| (TAG_BITS, i64::from(byte)))
            .collect::<Vec<(i32, i64)>>(),
    )
}

/// The ruled direct encode onto a byte list; see the generator's
/// `LIST_APPEND_ENCODED_BYTES`. The bytes are pushed straight onto `list` and
/// no encoded list is allocated.
///
/// # Safety
///
/// `arena` and `list` are live runtime objects.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_append_encoded_bytes(
    arena: *const Arena,
    list: *mut List,
    bits: i64,
    width: i32,
    flags: i32,
) -> *mut List {
    let width = usize::try_from(width).unwrap_or(0).min(8);
    let pattern = if flags & 4 != 0 && width == 4 {
        u64::from(carrier_bits_to_f32_pattern(bits.cast_unsigned()))
    } else {
        bits.cast_unsigned()
    };
    let mut bytes = Vec::with_capacity(width);
    push_order_bytes(&mut bytes, pattern, width, flags & 1 != 0);
    let items = &mut unsafe { list_mut(list) }.items;
    for byte in bytes {
        items.push(arena, (TAG_BITS, i64::from(byte)));
    }
    list
}

/// Round a nonnegative significand right to the nearest integer, ties to even.
fn round_shift_right_even(value: u64, shift: u32) -> u64 {
    let retained = value >> shift;
    let remainder_mask = (1_u64 << shift) - 1;
    let remainder = value & remainder_mask;
    let halfway = 1_u64 << (shift - 1);
    retained + u64::from(remainder > halfway || (remainder == halfway && retained & 1 != 0))
}

pub(crate) fn f64_to_f32_bits(value: f64) -> u32 {
    let bits = value.to_bits();
    let sign = if bits >> 63 == 0 { 0 } else { 0x8000_0000 };
    let exponent_bits = (bits >> 52) & 0x7ff;
    let fraction = bits & 0x000f_ffff_ffff_ffff;
    if exponent_bits == 0x7ff {
        let payload = u32::try_from(fraction >> 29).unwrap_or_default();
        return sign
            | if fraction == 0 {
                0x7f80_0000
            } else {
                0x7fc0_0000 | payload
            };
    }
    if exponent_bits == 0 {
        // Every binary64 subnormal is too small to reach even half a binary32 subnormal.
        return sign;
    }

    let mut exponent = i64::from(u32::try_from(exponent_bits).unwrap_or_default()) - 1023;
    let significand = (1_u64 << 52) | fraction;
    if exponent >= -126 {
        let mut rounded = round_shift_right_even(significand, 29);
        if rounded == 1_u64 << 24 {
            rounded >>= 1;
            exponent += 1;
        }
        if exponent > 127 {
            return sign | 0x7f80_0000;
        }
        let encoded_exponent = u32::try_from(exponent + 127).unwrap_or_default() << 23;
        let encoded_fraction = u32::try_from(rounded - (1_u64 << 23)).unwrap_or_default();
        sign | encoded_exponent | encoded_fraction
    } else if exponent < -150 {
        sign
    } else {
        let shift = u32::try_from(-(exponent + 97)).unwrap_or_default();
        let rounded = round_shift_right_even(significand, shift);
        sign | u32::try_from(rounded).unwrap_or_default()
    }
}

/// Narrow a binary64 float to binary32 with nearest-even rounding.
pub(crate) fn f64_to_f32(value: f64) -> f32 {
    f32::from_bits(f64_to_f32_bits(value))
}

/// Convert a signed integer to its nearest-even binary64 representation.
pub(crate) fn i64_to_f64(value: i64) -> f64 {
    let sign = u64::from(value.is_negative()) << 63;
    let magnitude = value.unsigned_abs();
    if magnitude == 0 {
        return f64::from_bits(sign);
    }

    let mut exponent = magnitude.ilog2();
    let mut significand = if exponent > 52 {
        round_shift_right_even(magnitude, exponent - 52)
    } else {
        magnitude << (52 - exponent)
    };
    if significand == 1_u64 << 53 {
        significand >>= 1;
        exponent += 1;
    }

    let encoded_exponent = u64::from(exponent + 1023) << 52;
    let fraction = significand & 0x000f_ffff_ffff_ffff;
    f64::from_bits(sign | encoded_exponent | fraction)
}

/// Every element of a list written as its own bytes; see the generator's `LIST_ENCODE_BYTES`.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_encode_bytes(
    arena: *const Arena,
    list: *const List,
    width: i32,
    flags: i32,
) -> *mut List {
    let width = usize::try_from(width).unwrap_or(0).min(8);
    let mut out: Vec<(i32, i64)> = Vec::new();
    let mut bytes = Vec::with_capacity(width);
    for &(_, bits) in &unsafe { list_ref(list) }.items {
        let pattern = if flags & 4 != 0 {
            match width {
                2 if flags & 8 != 0 => {
                    u64::from(carrier_bits_to_bf16_pattern(bits.cast_unsigned()))
                }
                2 => u64::from(carrier_bits_to_f16_pattern(bits.cast_unsigned())),
                4 => u64::from(carrier_bits_to_f32_pattern(bits.cast_unsigned())),
                _ => bits.cast_unsigned(),
            }
        } else {
            bits.cast_unsigned()
        };
        bytes.clear();
        push_order_bytes(&mut bytes, pattern, width, flags & 1 != 0);
        for &byte in &bytes {
            out.push((TAG_BITS, i64::from(byte)));
        }
    }
    list_new_from(arena, &out)
}

/// Tag and sign-extend or re-pack one rewidthed chunk pattern according to `kind` and `to`.
fn rewidth_cell(pattern: u64, kind: i32, to: usize, raw_tag: i32, flags: i32) -> (i32, i64) {
    let shift = 64 - 8 * u32::try_from(to).unwrap_or(8);
    match kind {
        3 if to == 2 && flags & 8 != 0 => {
            let low = u16::try_from(pattern & u64::from(u16::MAX)).unwrap_or_default();
            (TAG_FLOAT, bf16_pattern_to_carrier_bits(low).cast_signed())
        }
        3 if to == 2 => {
            let low = u16::try_from(pattern & u64::from(u16::MAX)).unwrap_or_default();
            (TAG_FLOAT, f16_pattern_to_carrier_bits(low).cast_signed())
        }
        3 if to == 4 => {
            let low = u32::try_from(pattern & u64::from(u32::MAX)).unwrap_or_default();
            (TAG_FLOAT32, f32_pattern_to_carrier_bits(low).cast_signed())
        }
        3 => (TAG_FLOAT, pattern.cast_signed()),
        2 => (TAG_INT, (pattern << shift).cast_signed() >> shift),
        1 if to == 8 => (TAG_U64, pattern.cast_signed()),
        1 => (TAG_INT, pattern.cast_signed()),
        _ => (raw_tag, pattern.cast_signed()),
    }
}

/// A list regrouped at another element width through its byte string; null
/// when the bytes do not divide into whole target elements.
///
/// # Safety
///
/// `list` is a live runtime list.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_rewidth(
    arena: *const Arena,
    list: *const List,
    from: i32,
    to: i32,
    flags: i32,
) -> *mut List {
    let (from, to) = (
        usize::try_from(from / 8).unwrap_or(1),
        usize::try_from(to / 8).unwrap_or(1),
    );
    let big = flags & 1 != 0;
    let kind = (flags >> 1) & 3;
    let items = &unsafe { list_ref(list) }.items;
    let mut bytes = Vec::with_capacity(items.len() * from);
    for &(_, bits) in items {
        push_order_bytes(&mut bytes, bits.cast_unsigned(), from, big);
    }
    if bytes.len() % to != 0 {
        return std::ptr::null_mut();
    }
    let raw_tag = TAG_BITS + i32::try_from(to.trailing_zeros()).unwrap_or(0);
    let out: Vec<(i32, i64)> = bytes
        .chunks_exact(to)
        .map(|chunk| rewidth_cell(decode_order_pattern(chunk, big), kind, to, raw_tag, flags))
        .collect();
    list_new_from(arena, &out)
}

/// Decode a borrowed byte-list carrier directly into a vector/list of `to`-bit
/// elements without materializing an intermediate byte list; null when the
/// visible byte count does not divide into whole target elements.
///
/// # Safety
///
/// `kind` and `handle` must identify a live immutable byte-list backing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_byte_list_rewidth(
    arena: *const Arena,
    kind: i64,
    handle: *const u8,
    to: i32,
    flags: i32,
) -> *mut List {
    let Some(view) = (unsafe { crate::list::ByteListCarrier { kind, handle }.view() }) else {
        crate::exact_trap("invalid byte-list carrier");
    };
    let to = usize::try_from(to / 8).unwrap_or(1).clamp(1, 8);
    let len = view.len();
    if len % to != 0 {
        return std::ptr::null_mut();
    }
    let big = flags & 1 != 0;
    let elem_kind = (flags >> 1) & 3;
    let raw_tag = TAG_BITS + i32::try_from(to.trailing_zeros()).unwrap_or(0);
    let mut bytes = view.bytes();
    let mut chunk = [0_u8; 8];
    let mut out = Vec::with_capacity(len / to);
    for _ in 0..(len / to) {
        for slot in &mut chunk[..to] {
            *slot = bytes.next().unwrap_or(0).to_le_bytes()[0];
        }
        out.push(rewidth_cell(
            decode_order_pattern(&chunk[..to], big),
            elem_kind,
            to,
            raw_tag,
            flags,
        ));
    }
    list_new_from(arena, &out)
}

/// Convert numeric list cells to a checked signed or unsigned integer width.
/// Floats are truncated; returns null if any cell is nonnumeric or does not fit.
///
/// # Safety
/// `list` is a live runtime list, and any inf cells contain live inf handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_convert_integer(
    arena: *const Arena,
    list: *const List,
    width: i32,
    signed: i32,
) -> *mut List {
    if !(1..=64).contains(&width) || !(0..=1).contains(&signed) {
        return std::ptr::null_mut();
    }
    let (min, max) = if signed == 1 {
        (-(1_i128 << (width - 1)), (1_i128 << (width - 1)) - 1)
    } else {
        (0, (1_i128 << width) - 1)
    };
    let mut out = Vec::new();
    for &(tag, bits) in &unsafe { list_ref(list) }.items {
        let value = match tag {
            TAG_INT => i128::from(bits),
            TAG_U64 => i128::from(bits.cast_unsigned()),
            TAG_FLOAT | TAG_FLOAT32 => {
                let value = f64::from_bits(bits.cast_unsigned());
                if !value.is_finite() {
                    return std::ptr::null_mut();
                }
                value.trunc() as i128
            }
            TAG_INF => match unsafe { crate::inf::magnus(bits as *const u8) }.to_i128() {
                Some(value) => value,
                None => return std::ptr::null_mut(),
            },
            _ => return std::ptr::null_mut(),
        };
        if !(min..=max).contains(&value) {
            return std::ptr::null_mut();
        }
        if signed == 0 && width == 64 {
            let Ok(value) = u64::try_from(value) else {
                return std::ptr::null_mut();
            };
            out.push((TAG_U64, value.cast_signed()));
        } else {
            let Ok(value) = i64::try_from(value) else {
                return std::ptr::null_mut();
            };
            out.push((TAG_INT, value));
        }
    }
    list_new_from(arena, &out)
}

/// Convert numeric list cells to unbounded integers, truncating finite floats.
///
/// # Safety
/// `list` and any inf cells must be live runtime handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_convert_inf(
    arena: *const Arena,
    list: *const List,
) -> *mut List {
    let mut out = Vec::new();
    for &(tag, bits) in &unsafe { list_ref(list) }.items {
        let value = match tag {
            TAG_INT => crate::inf::__faber_clif_v1_inf_int(arena, bits),
            TAG_U64 => crate::inf::__faber_clif_v1_inf_wide(arena, bits, 0),
            TAG_FLOAT | TAG_FLOAT32 => crate::inf::__faber_clif_v1_inf_from_float(
                arena,
                f64::from_bits(bits.cast_unsigned()),
                3,
            ),
            TAG_INF => bits as *const u8,
            _ => return std::ptr::null_mut(),
        };
        if value.is_null() {
            return std::ptr::null_mut();
        }
        out.push((TAG_INF, value as i64));
    }
    list_new_from(arena, &out)
}

/// Convert numeric list cells to binary32 or binary64 float carriers. Returns null for unsupported cells or widths.
///
/// # Safety
/// `list` is a live runtime list, and any inf cells contain live inf handles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn __faber_clif_v1_list_convert_float(
    arena: *const Arena,
    list: *const List,
    width: i32,
) -> *mut List {
    if width != 32 && width != 64 {
        return std::ptr::null_mut();
    }
    let mut out = Vec::new();
    for &(tag, bits) in &unsafe { list_ref(list) }.items {
        let value = match (tag, width) {
            (TAG_INT, 32) => f64::from(bits as f32),
            (TAG_INT, _) => i64_to_f64(bits),
            (TAG_U64, 32) => f64::from(bits.cast_unsigned() as f32),
            (TAG_U64, _) => bits.cast_unsigned() as f64,
            (TAG_FLOAT | TAG_FLOAT32, 32) => {
                f64::from(f64_to_f32(f64::from_bits(bits.cast_unsigned())))
            }
            (TAG_FLOAT | TAG_FLOAT32, _) => f64::from_bits(bits.cast_unsigned()),
            (TAG_INF, _) => unsafe {
                crate::inf::__faber_clif_v1_inf_float(
                    arena,
                    bits as *const u8,
                    i32::from(width == 32),
                )
            },
            _ => return std::ptr::null_mut(),
        };
        out.push((
            if width == 32 { TAG_FLOAT32 } else { TAG_FLOAT },
            value.to_bits().cast_signed(),
        ));
    }
    list_new_from(arena, &out)
}

#[cfg(test)]
#[path = "half_bytes_test.rs"]
mod half_bytes_test;
#[cfg(test)]
#[path = "numeric_test.rs"]
mod numeric_test;
