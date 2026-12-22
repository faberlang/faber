//! Float helpers for generated Rust.
//!
//! The Rust target has no std half-float carrier, so `fractus<f16>` and
//! `fractus<bf16>` exist only as conversion-chain intermediates carried as an
//! `f32` holding the half value exactly, the same width-agnostic float-carrier
//! model the MIR runner uses. The raw-bits conversions `b16 ↦ f16`,
//! `f16 ↦ b16`, `b16 ↦ bf16` and `bf16 ↦ b16` lower through the four helpers
//! here instead of a nonexistent std `f16::from_bits`.

/// Compute `(sin(x), cos(x))` in binary64 using one circular range reduction.
#[must_use]
pub fn sincos(x: f64) -> (f64, f64) {
    libm::sincos(x)
}

/// Compute in binary64 and round each result once to binary16, carried as `f32`.
#[must_use]
pub fn sincos_f16(x: f64) -> (f32, f32) {
    let (s, c) = sincos(x);
    let round = |v| f16_bits_to_f32(f32_to_f16_bits(half_rounding_intermediate(v)));
    (round(s), round(c))
}

/// Compute in binary64 and round each result once to bfloat16, carried as `f32`.
#[must_use]
pub fn sincos_bf16(x: f64) -> (f32, f32) {
    let (s, c) = sincos(x);
    let round = |v| bf16_bits_to_f32(f32_to_bf16_bits(half_rounding_intermediate(v)));
    (round(s), round(c))
}

// Every half-format midpoint is exactly representable with an even f32 low bit.
// For an inexact f32 conversion, pick the odd neighbor on the input's side of
// any such midpoint, so rounding to half cannot mistake it for an exact tie.
#[allow(clippy::cast_possible_truncation)]
fn half_rounding_intermediate(value: f64) -> f32 {
    let narrow = value as f32;
    if narrow.to_bits() & 1 == 0 {
        let widened = f64::from(narrow);
        if value < widened {
            return narrow.next_down();
        }
        if value > widened {
            return narrow.next_up();
        }
    }
    narrow
}

/// The `f32` an IEEE half-float bit pattern denotes: the standard
/// sign/exponent/mantissa decode, mirroring the MIR runner's `half_to_f32`.
/// Subnormals scale by 2^-24; the infinity/NaN row honors the sign bit and
/// carries a NaN payload into the top of the `f32` mantissa, so a pattern
/// round trip through [`f32_to_f16_bits`] is bit-identical for all 65536
/// patterns.
// WHY: the casts are the semantic ops of the decode (a 10-bit mantissa and a 5-bit
// exponent widen into `f32` exactly), mirrored from the compiler's former prelude.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_wrap)]
#[must_use]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1);
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    if exponent == 0 {
        if mantissa == 0 {
            return if sign == 1 { -0.0 } else { 0.0 };
        }
        return (mantissa as f32) * 2f32.powi(-24) * if sign == 1 { -1.0 } else { 1.0 };
    }
    if exponent == 0x1f {
        return f32::from_bits((sign << 31) | 0x7f80_0000 | (mantissa << 13));
    }
    let value = (1.0f32 + mantissa as f32 / 1024.0f32) * 2f32.powi(exponent as i32 - 15);
    if sign == 1 { -value } else { value }
}

/// The IEEE half-float bit pattern of an `f32`, rounded to nearest even: the
/// inverse of [`f16_bits_to_f32`] for every value a half can hold exactly, and
/// the correctly rounded half otherwise. Overflow gives the signed infinity;
/// a NaN keeps the top ten bits of its payload (a payload that vanishes in
/// the shift becomes the quiet NaN `0x7e00`).
// WHY: the casts split a 32-bit pattern into its sign, exponent and mantissa
// fields; each narrowed value is masked or range-checked first.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
#[must_use]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        if mantissa == 0 {
            return sign | 0x7c00;
        }
        let payload = (mantissa >> 13) as u16;
        return sign | 0x7c00 | if payload == 0 { 0x0200 } else { payload };
    }
    let half_exponent = exponent - 112;
    if half_exponent >= 0x1f {
        return sign | 0x7c00;
    }
    if half_exponent <= 0 {
        if half_exponent < -10 {
            return sign;
        }
        // Subnormal half: shift the 24-bit significand down and round.
        let significand = mantissa | 0x80_0000;
        let shift = (14 - half_exponent) as u32;
        let mut out = significand >> shift;
        let remainder = significand & ((1 << shift) - 1);
        let halfway = 1 << (shift - 1);
        if remainder > halfway || (remainder == halfway && out & 1 == 1) {
            out += 1;
        }
        return sign | out as u16;
    }
    let mut out = ((half_exponent as u32) << 10) | (mantissa >> 13);
    let remainder = mantissa & 0x1fff;
    if remainder > 0x1000 || (remainder == 0x1000 && out & 1 == 1) {
        // A carry out of the mantissa bumps the exponent, up to infinity.
        out += 1;
    }
    sign | out as u16
}

/// The `f32` a bfloat16 bit pattern denotes: bfloat16 is the top half of an
/// `f32`, so the decode is a shift and every pattern, NaN payloads included,
/// is exact.
#[must_use]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// The bfloat16 bit pattern of an `f32`, rounded to nearest even: the inverse
/// of [`bf16_bits_to_f32`]. A NaN keeps its sign and top payload bits; a
/// payload that vanishes in the shift becomes the quiet NaN, so a NaN never
/// turns into an infinity.
#[allow(clippy::cast_possible_truncation)]
#[must_use]
pub fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    if value.is_nan() {
        let top = (bits >> 16) as u16;
        return if top & 0x007f == 0 { top | 0x0040 } else { top };
    }
    let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1));
    (rounded >> 16) as u16
}

#[cfg(test)]
#[path = "float_test.rs"]
mod tests;
