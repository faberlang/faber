//! Reference numeric semantics: what a store, a conversion and a raw-bits
//! operation mean. Pure functions, no IR: the oracle executes programs with
//! them, and a printer's tests may compare against them.
//!
//! # Numbers are exact in the ether
//!
//! Arithmetic is exact (integers) or IEEE (floats) and never clamps or wraps
//! per operation. An exact integer intermediate occupies ruling 17's envelope,
//! [`INTEGER_ENVELOPE`] (`[-2^63, 2^64 - 1]`, the union of the `i64` and `u64`
//! ranges): inside it the value is exact, and an operation whose result leaves
//! it traps. A device carries intermediates in a signed 64-bit word; its
//! overflow fault is faithful only at a Plain or Trapping landing in an
//! i64-or-narrower destination. Other potentially out-of-signed-range landings
//! require the `wide-integer-carrier` capability ([`crate::carrier`]). The
//! `d64` decimal carrier and `MulHi`'s double-width product are their own
//! domains. (A backend may contract `a * b + c` unless the program
//! is deterministic; this module defines the uncontracted meaning.) Width
//! limits apply only where a value lands: at a
//! `Store` into a typed cell and at a `Convert`. Both carry the destination's
//! [`StorePolicy`], and both are [`convert`]:
//!
//! * **Integer destinations.**
//!   * `Wrapping` reduces the exact value modulo 2^W (into the signed range
//!     for a signed type).
//!   * `Saturating` clamps to the type's bounds, once, at the store.
//!   * `Trapping` faults ([`NumericError::OutOfRange`]) when the value does not
//!     fit.
//!   * `Plain` states that the value is already in range; a value that is not
//!     is a defect of the program, reported as the same error rather than
//!     silently reduced.
//! * **Float destinations** follow their container. Nothing clamps to the
//!   largest finite value: an overflow gives infinity and NaN propagates under
//!   `Plain` and `Saturating`. Only `Trapping` errors, and only when a
//!   non-finite value lands in the cell ([`NumericError::NonFinite`]).
//!   `Wrapping` has no meaning for a float cell and is refused by name.
//! * **Float to integer** follows the language's conversion rule: the value
//!   truncates toward zero and the integer destination's policy applies to
//!   the exact result. Under `Saturating` a NaN converts to zero and an
//!   infinity to the bound (the cross-tier `as` behaviour); under every other
//!   policy a non-finite source is an error.
//! * **Integer to float** rounds the exact value to the destination with the
//!   stated [`Rounding`].
//! * **`bf16`** is storage only. `bf16` to `f32` (and `f64`) is exact.
//!   `f32` to `bf16` rounds with the stated rounding; a NaN stays a quiet NaN
//!   of the same sign. Conversions between `bf16` and `f64` narrowing, and
//!   between `bf16` and integers, are refused by name: write the `f32` step
//!   explicitly.
//! * **Raw bits** (`b8`..`b64`) are their own domain. Every operation acts at
//!   the type's width: a left shift drops bits off the top, a shift by the
//!   width or more gives zeros, a negative count is an error ([`bits_shl`],
//!   [`bits_shr`]); complement flips exactly the width's bits ([`bits_not`]);
//!   ordering is by unsigned bit pattern ([`bits_compare`]). There is no
//!   arithmetic, and conversions between bits and numbers are refused by name
//!   until a printer needs them.
//!
//! Rounding applies to `f64` to `f32`, `f32` to `bf16` and integer to float:
//! [`Rounding::NearestEven`] and [`Rounding::TowardZero`].

use crate::ir::{Rounding, StorePolicy, WordOp};
use crate::types::ScalarType;
use std::cmp::Ordering;
use std::fmt;

/// A typed number a conversion reads or produces. Integer values carry their
/// exact value (the destination type decides what fits); `Bf16` is the 16
/// stored bits; `Bits` is a raw-bits value of `width` bits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Number {
    Int(i128),
    F32(f32),
    F64(f64),
    F16(u16),
    Bf16(u16),
    Bits { width: u32, value: u64 },
}

/// Why a numeric operation did not produce a value: a store or conversion
/// that did not fit, a conversion this module refuses by name, or an exact
/// integer intermediate outside [`INTEGER_ENVELOPE`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum NumericError {
    /// The exact value does not fit the destination (a trapping store, or a
    /// plain one whose value was not in range).
    OutOfRange { value: String, to: ScalarType },
    /// A non-finite value met a destination that cannot hold it.
    NonFinite { to: ScalarType },
    /// A negative shift count.
    NegativeShift { count: i128 },
    /// An exact integer intermediate left [`INTEGER_ENVELOPE`].
    OutsideEnvelope { value: String },
    /// A conversion this module refuses by name.
    Unsupported { what: &'static str },
}

impl fmt::Display for NumericError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::OutOfRange { value, to } => write!(f, "value {value} does not fit {to}"),
            Self::NonFinite { to } => write!(f, "a non-finite value cannot be stored in {to}"),
            Self::NegativeShift { count } => write!(f, "negative shift count {count}"),
            Self::OutsideEnvelope { value } => write!(
                f,
                "integer intermediate {value} is outside [-2^63, 2^64 - 1]"
            ),
            Self::Unsupported { what } => write!(f, "unsupported: {what}"),
        }
    }
}

/// A feature this crate will never support (language rule, target or ABI limit,
/// or operator ruling).
fn impossible(what: &'static str) -> NumericError {
    NumericError::Unsupported { what }
}

/// An internal consistency error, not a feature refusal.
fn internal(what: &'static str) -> NumericError {
    NumericError::Unsupported { what }
}

impl std::error::Error for NumericError {}

/// Ruling 17's integer envelope: the inclusive range every exact integer
/// intermediate occupies, the union of the `i64` and `u64` ranges. Arithmetic
/// is exact inside it and traps outside it; a typed cell's narrower range
/// ([`integer_range`]) applies only where a value lands.
pub const INTEGER_ENVELOPE: (i128, i128) = (i64::MIN as i128, u64::MAX as i128);

/// Whether `value` is inside [`INTEGER_ENVELOPE`], the range an exact integer
/// intermediate may occupy.
#[must_use]
pub const fn in_integer_envelope(value: i128) -> bool {
    value >= INTEGER_ENVELOPE.0 && value <= INTEGER_ENVELOPE.1
}

/// The kernel tolerance's absolute floor. A kernel result `got` is within the
/// default-tier tolerance of `want` when
/// `|got - want| <= KERNEL_ATOL + KERNEL_RTOL * |want|`.
///
/// This is the one definition of the default-tier kernel tolerance: the corpus
/// self-checks reach it through `norma:kernel`, and the GPU verification
/// harness reads the two constants from this file. A per-case derived envelope
/// is a different claim and must not be called the kernel tolerance.
pub const KERNEL_ATOL: f64 = 1e-6;

/// The kernel tolerance's relative term; see [`KERNEL_ATOL`].
pub const KERNEL_RTOL: f64 = 1e-6;

/// The default-tier kernel tolerance, [`KERNEL_ATOL`] and [`KERNEL_RTOL`]
/// together as one value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KernelTolerance {
    pub atol: f64,
    pub rtol: f64,
}

impl KernelTolerance {
    #[must_use]
    pub const fn new(atol: f64, rtol: f64) -> Self {
        Self { atol, rtol }
    }

    /// Whether `got` agrees with `want` within this tolerance. Finite values
    /// compare within the bound; a non-finite value never agrees with a finite
    /// result, and a non-finite pair agrees only when it is the same value.
    #[must_use]
    pub fn within(self, got: f64, want: f64) -> bool {
        if !got.is_finite() || !want.is_finite() {
            return same_non_finite(got, want);
        }
        (got - want).abs() <= self.atol + self.rtol * want.abs()
    }
}

/// The default-tier kernel tolerance as one value.
pub const KERNEL_TOLERANCE: KernelTolerance = KernelTolerance::new(KERNEL_ATOL, KERNEL_RTOL);

/// Whether two kernel results agree within the default-tier kernel tolerance;
/// see [`KernelTolerance::within`].
#[must_use]
pub fn kernel_within_tolerance(got: f64, want: f64) -> bool {
    KERNEL_TOLERANCE.within(got, want)
}

/// Two NaNs, or two infinities of one sign. A finite value is never the same
/// as a non-finite one.
fn same_non_finite(a: f64, b: f64) -> bool {
    (a.is_nan() && b.is_nan())
        || (a.is_infinite() && b.is_infinite() && a.is_sign_positive() == b.is_sign_positive())
}

/// The inclusive range of an integer scalar type, or `None` for a type that is
/// not an integer.
pub const fn integer_range(ty: ScalarType) -> Option<(i128, i128)> {
    Some(match ty {
        ScalarType::I8 => (i8::MIN as i128, i8::MAX as i128),
        ScalarType::I16 => (i16::MIN as i128, i16::MAX as i128),
        ScalarType::I32 => (i32::MIN as i128, i32::MAX as i128),
        ScalarType::I64 => (i64::MIN as i128, i64::MAX as i128),
        ScalarType::U8 => (0, u8::MAX as i128),
        ScalarType::U16 => (0, u16::MAX as i128),
        ScalarType::U32 => (0, u32::MAX as i128),
        ScalarType::U64 => (0, u64::MAX as i128),
        _ => return None,
    })
}

/// The width in bits of a raw-bits type, or `None` for any other type.
pub const fn bits_width(ty: ScalarType) -> Option<u32> {
    match ty {
        ScalarType::B8 => Some(8),
        ScalarType::B16 => Some(16),
        ScalarType::B32 => Some(32),
        ScalarType::B64 => Some(64),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Integer stores
// ---------------------------------------------------------------------------

/// Store the exact integer `value` into integer type `to` under `policy`.
///
/// # Errors
///
/// [`NumericError::OutOfRange`] for a trapping (or plain) store that does not
/// fit; [`NumericError::Unsupported`] when `to` is not an integer type.
pub fn store_integer(
    value: i128,
    to: ScalarType,
    policy: StorePolicy,
) -> Result<i128, NumericError> {
    let Some((width_low, width_high)) = integer_range(to) else {
        return Err(internal("integer store into a non-integer type"));
    };
    let (low, high) = match policy.bounds() {
        Some((lo, hi)) => (width_low.max(lo), width_high.min(hi)),
        None => (width_low, width_high),
    };
    if low > high {
        return Err(internal("ranged store has empty bounds"));
    }
    if (low..=high).contains(&value) {
        return Ok(value);
    }
    match policy.kind() {
        crate::ir::StorePolicyKind::Saturating => Ok(value.clamp(low, high)),
        crate::ir::StorePolicyKind::Wrapping => {
            // The range holds 2^W values, W <= 64, so the modulus fits i128.
            // Each term is reduced before they meet, so no step leaves `i128`
            // whatever `value` is: `(value - low) mod modulus`, then `+ low`.
            let modulus = high - low + 1;
            let wrapped = (value.rem_euclid(modulus) - low.rem_euclid(modulus)).rem_euclid(modulus);
            Ok(wrapped + low)
        }
        crate::ir::StorePolicyKind::Trapping | crate::ir::StorePolicyKind::Plain => {
            Err(NumericError::OutOfRange {
                value: value.to_string(),
                to,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// Legal word arithmetic
// ---------------------------------------------------------------------------

/// The exact value of `a op b` before any reduction: `a + b`, `a - b`,
/// `a * b`, or `a * 2^b`, together with whether the shift alone decides the
/// result overflows (a nonzero value shifted by the width or more).
///
/// The overflow flag is kept apart from the exact value: a shift past the
/// width has the word zero, but its exact value is `a * 2^b`, which leaves
/// the carrier for a nonzero `a`. Reducing first would lose that fact.
///
/// # Errors
///
/// [`NumericError::NegativeShift`] for a negative count, whatever the value
/// being shifted; the existing [`NumericError::Unsupported`] error when the
/// carrier is not an integer type.
fn word_exact(
    op: WordOp,
    carrier: ScalarType,
    a: i128,
    b: i128,
) -> Result<(i128, bool), NumericError> {
    if integer_range(carrier).is_none() {
        return Err(internal("word arithmetic at a non-integer carrier"));
    }
    let exact = match op {
        WordOp::Add => a.checked_add(b).map(|value| (value, false)),
        WordOp::Sub => a.checked_sub(b).map(|value| (value, false)),
        WordOp::Mul => a.checked_mul(b).map(|value| (value, false)),
        WordOp::Shl => {
            if b < 0 {
                return Err(NumericError::NegativeShift { count: b });
            } else if a == 0 {
                Some((0, false))
            } else if b >= i128::from(carrier.size_bytes() * 8) {
                // Every bit is shifted out; computing the product only below
                // the width keeps the exact value inside `i128`. The shift
                // itself overflows for any nonzero `a`.
                Some((0, true))
            } else {
                // `b` is already checked to be `0..width` (width <= 64), so
                // `1 << b` fits `i128`.
                a.checked_mul(1_i128 << b).map(|value| (value, false))
            }
        }
    };
    exact.ok_or_else(|| NumericError::OutsideEnvelope {
        value: format!("{} {} {}", a, op.name(), b),
    })
}

/// The word of `a op b` at carrier `carrier`: the exact result reduced
/// modulo the carrier's width into its range ([`WordOp::Shl`]: a shift by
/// the width or more gives zero, a negative count is an error). This is the
/// pure reference for [`crate::ir::Expr::Word`].
///
/// # Errors
///
/// [`NumericError::NegativeShift`] for a negative count;
/// [`NumericError::Unsupported`] when the carrier is not an integer type;
/// [`NumericError::OutsideEnvelope`] when the exact value leaves
/// [`INTEGER_ENVELOPE`].
pub fn word(op: WordOp, carrier: ScalarType, a: i128, b: i128) -> Result<i128, NumericError> {
    let (exact, _) = word_exact(op, carrier, a, b)?;
    store_integer(exact, carrier, StorePolicy::Wrapping)
}

/// Whether the exact result of `a op b` leaves carrier `carrier`'s range:
/// the pure reference for [`crate::ir::Expr::Overflows`], a bool.
///
/// # Errors
///
/// As [`word`].
pub fn overflows(op: WordOp, carrier: ScalarType, a: i128, b: i128) -> Result<bool, NumericError> {
    let (exact, shifted_out) = word_exact(op, carrier, a, b)?;
    let Some((low, high)) = integer_range(carrier) else {
        return Err(internal("word arithmetic at a non-integer carrier"));
    };
    Ok(shifted_out || !(low..=high).contains(&exact))
}

// ---------------------------------------------------------------------------
// Float rounding
// ---------------------------------------------------------------------------

/// The next `f32` toward zero (the value itself for zero and NaN).
fn step_toward_zero(x: f32) -> f32 {
    if x == 0.0 || x.is_nan() {
        return x;
    }
    f32::from_bits(x.to_bits() - 1)
}

/// `f64` to `f32` with the stated rounding. NaN and infinities pass through;
/// a finite value beyond the `f32` range gives infinity under
/// [`Rounding::NearestEven`] and the largest finite `f32` under
/// [`Rounding::TowardZero`].
#[allow(
    clippy::cast_possible_truncation,
    reason = "the cast is the IEEE round-to-nearest-even narrowing"
)]
pub fn f64_to_f32(x: f64, rounding: Rounding) -> f32 {
    let nearest = x as f32;
    if rounding == Rounding::NearestEven || x.is_nan() || x.is_infinite() {
        return nearest;
    }
    if f64::from(nearest).abs() > x.abs() {
        step_toward_zero(nearest)
    } else {
        nearest
    }
}

/// `bf16` bits to `f32`: exact.
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// IEEE binary16 bits to `f32`: exact (a subnormal half is a normal `f32`; a
/// NaN keeps its sign and payload bits, shifted into the wider field).
pub fn half_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x3ff);
    match exponent {
        0 => {
            // mantissa * 2^-24, exact in f32.
            let magnitude = f32::from_bits(0x3380_0000) * mantissa as f32;
            if sign == 0 { magnitude } else { -magnitude }
        }
        0x1f => f32::from_bits(sign | 0x7f80_0000 | (mantissa << 13)),
        _ => f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13)),
    }
}

/// The value of [`crate::ir::Expr::FloatFromBits`]: the low 16 bits of `word`
/// read as `format`, widened to `f32` exactly.
pub fn float_from_bits(word: u32, format: crate::ir::FloatBits) -> f32 {
    let bits = (word & 0xffff) as u16;
    match format {
        crate::ir::FloatBits::Half => half_to_f32(bits),
        crate::ir::FloatBits::Brain => bf16_to_f32(bits),
    }
}

/// The value of [`crate::ir::Expr::FloatToBits`]: `value` rounded
/// (nearest-even) to `format` in the low 16 bits of a `u32`.
pub fn float_to_bits(value: f32, format: crate::ir::FloatBits) -> u32 {
    u32::from(match format {
        crate::ir::FloatBits::Half => f32_to_f16(value, Rounding::NearestEven),
        crate::ir::FloatBits::Brain => f32_to_bf16(value, Rounding::NearestEven),
    })
}

/// The value of [`crate::ir::Expr::PackedLoad`]: `width` bytes of `bytes`
/// from `offset`, little-endian, zero-extended; `None` when any byte is out
/// of bounds.
pub fn packed_load(bytes: &[u8], offset: u64, width: u32) -> Option<u32> {
    let start = usize::try_from(offset).ok()?;
    let end = start.checked_add(usize::try_from(width).ok()?)?;
    let slice = bytes.get(start..end)?;
    Some(
        slice
            .iter()
            .enumerate()
            .fold(0u32, |word, (i, byte)| word | (u32::from(*byte) << (8 * i))),
    )
}

/// The value of [`crate::ir::Expr::IntDot`]: `acc` plus the exact sum of the
/// four byte-lane products, each lane signed or unsigned per its operand.
pub fn int_dot(a: u32, b: u32, acc: i32, a_signed: bool, b_signed: bool) -> i128 {
    let lane = |word: u32, i: u32, signed: bool| -> i128 {
        let byte = (word >> (8 * i)) & 0xff;
        if signed {
            i128::from(byte as u8 as i8)
        } else {
            i128::from(byte)
        }
    };
    (0..4).fold(i128::from(acc), |sum, i| {
        sum + lane(a, i, a_signed) * lane(b, i, b_signed)
    })
}

/// `f32` to IEEE binary16 (`f16`) bits with the stated rounding. NaN stays a
/// quiet NaN of the same sign; overflow rounds to infinity under nearest-even
/// and clamps to `±65504.0` (`0x7bff` / `0xfbff`) under toward-zero.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "IEEE binary16 bit-layout masks and shifts are bounded"
)]
pub fn f32_to_f16(x: f32, rounding: Rounding) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    if x.is_nan() {
        return sign | 0x7c00 | (((bits >> 13) & 0x03ff).max(0x0200) as u16);
    }
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    if exponent == 0xff {
        return sign | 0x7c00;
    }
    let biased = exponent - 127 + 15;
    if biased >= 0x1f {
        return match rounding {
            Rounding::NearestEven => sign | 0x7c00,
            Rounding::TowardZero => sign | 0x7bff,
        };
    }
    if biased <= 0 {
        if biased < -10 {
            return sign;
        }
        let shift = 14 - biased;
        let half = mantissa | 0x80_0000;
        let shifted = match rounding {
            Rounding::TowardZero => half >> shift,
            Rounding::NearestEven => {
                let rounded = half + (1 << (shift - 1)) - 1 + ((half >> shift) & 1);
                rounded >> shift
            }
        };
        return sign | (shifted as u16);
    }
    let half_mantissa = (mantissa >> 13) as u16;
    match rounding {
        Rounding::TowardZero => sign | ((biased as u16) << 10) | half_mantissa,
        Rounding::NearestEven => {
            let round_bits = mantissa & 0x1fff;
            let mut m = half_mantissa;
            if round_bits > 0x1000 || (round_bits == 0x1000 && (m & 1) == 1) {
                m += 1;
                if m == 0x400 {
                    return sign | ((biased as u16 + 1) << 10);
                }
            }
            sign | ((biased as u16) << 10) | m
        }
    }
}

/// `f32` to `bf16` bits with the stated rounding. NaN stays a quiet NaN of the
/// same sign; overflow rounds to infinity under nearest-even.
pub fn f32_to_bf16(x: f32, rounding: Rounding) -> u16 {
    let bits = x.to_bits();
    if x.is_nan() {
        return ((bits >> 16) as u16) | 0x0040;
    }
    match rounding {
        Rounding::TowardZero => (bits >> 16) as u16,
        Rounding::NearestEven => {
            let half_up = 0x7fff + ((bits >> 16) & 1);
            ((bits.wrapping_add(half_up)) >> 16) as u16
        }
    }
}

/// Round the exact integer `value` to a binary float with `mantissa` bits of
/// significand (24 for `f32`, 53 for `f64`), returned as an `f64` (an `f32`
/// result is exactly representable in it).
#[allow(
    clippy::cast_precision_loss,
    reason = "the value is reduced to at most 53 significant bits first, so each cast is exact"
)]
fn int_to_float(value: i128, mantissa: u32, rounding: Rounding) -> f64 {
    let negative = value < 0;
    let magnitude = value.unsigned_abs();
    let bit_length = 128 - magnitude.leading_zeros();
    let rounded = if bit_length <= mantissa {
        magnitude as f64
    } else {
        let shift = bit_length - mantissa;
        let mut kept = magnitude >> shift;
        let remainder = magnitude & ((1u128 << shift) - 1);
        let half = 1u128 << (shift - 1);
        if rounding == Rounding::NearestEven
            && (remainder > half || (remainder == half && kept & 1 == 1))
        {
            kept += 1;
        }
        // `kept` has at most `mantissa + 1` bits, exact in f64; the scale is a power of two.
        (kept as f64) * 2f64.powi(i32::try_from(shift).unwrap_or(i32::MAX))
    };
    if negative { -rounded } else { rounded }
}

fn check_trapping_float(
    value: f64,
    to: ScalarType,
    policy: StorePolicy,
) -> Result<(), NumericError> {
    if policy == StorePolicy::Trapping && !value.is_finite() {
        return Err(NumericError::NonFinite { to });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Convert and store
// ---------------------------------------------------------------------------

/// Convert `value` to type `to` under `policy`, rounding as stated. A store is
/// the same operation with [`Rounding::NearestEven`] (see [`store`]).
///
/// # Errors
///
/// A [`NumericError`] when the value does not fit a trapping destination, a
/// non-finite value meets a destination that cannot hold it, or the conversion
/// is one this module refuses by name (see the module documentation).
pub fn convert(
    value: Number,
    to: ScalarType,
    policy: StorePolicy,
    rounding: Rounding,
) -> Result<Number, NumericError> {
    if to == ScalarType::Bool {
        // language: bool is not a number, so nothing converts to it
        return Err(impossible("conversion to bool"));
    }
    if let Some(width) = bits_width(to) {
        return match value {
            Number::Bits { width: from, value } if from == width => {
                Ok(Number::Bits { width, value })
            }
            // language: a raw-bits value converts only to raw bits of its own width
            Number::Bits { .. } => Err(impossible("conversion between raw-bits widths")),
            // language: raw bits are their own domain, apart from numbers
            _ => Err(impossible("conversion between raw bits and numbers")),
        };
    }
    if matches!(value, Number::Bits { .. }) {
        // language: raw bits are their own domain, apart from numbers
        return Err(impossible("conversion between raw bits and numbers"));
    }
    if integer_range(to).is_some() {
        return to_integer(value, to, policy);
    }
    if policy == StorePolicy::Wrapping {
        // language: a float cell follows its container, so wrapping has no meaning
        return Err(impossible("a wrapping policy for a float cell"));
    }
    to_float(value, to, policy, rounding)
}

/// Store `value` into a cell of type `to` under `policy`: [`convert`] with the
/// default rounding, for values that already have the cell's family (an integer
/// into an integer cell, a float into a float cell).
///
/// # Errors
///
/// As [`convert`], plus [`NumericError::Unsupported`] when the value's family
/// is not the cell's (crossing families is an explicit `Convert`).
pub fn store(value: Number, to: ScalarType, policy: StorePolicy) -> Result<Number, NumericError> {
    let same_family = match value {
        Number::Int(_) => integer_range(to).is_some(),
        Number::F32(_) | Number::F64(_) | Number::F16(_) | Number::Bf16(_) => to.is_float(),
        Number::Bits { .. } => bits_width(to).is_some(),
    };
    if !same_family {
        // language: crossing number families is an explicit convert
        return Err(impossible(
            "a store that crosses number families needs an explicit convert",
        ));
    }
    convert(value, to, policy, Rounding::NearestEven)
}

/// 2^127: the magnitude from which a finite float has no `i128` value.
const I128_LIMIT: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0;

#[allow(
    clippy::cast_possible_truncation,
    reason = "`trunc() as i128` is exact: the magnitude is checked below 2^127 first"
)]
fn to_integer(value: Number, to: ScalarType, policy: StorePolicy) -> Result<Number, NumericError> {
    let exact = match value {
        Number::Int(v) => v,
        Number::F32(_) | Number::F64(_) | Number::F16(_) | Number::Bf16(_) => {
            let x = match value {
                Number::F32(x) => f64::from(x),
                Number::F64(x) => x,
                Number::F16(bits) => f64::from(half_to_f32(bits)),
                Number::Bf16(bits) => f64::from(bf16_to_f32(bits)),
                _ => unreachable!("filtered by the outer match"),
            };
            if x.is_nan() || x.is_infinite() {
                if policy.base() != StorePolicy::Saturating {
                    return Err(NumericError::NonFinite { to });
                }
                let (width_low, width_high) = integer_range(to).unwrap_or((0, 0));
                let (low, high) = match policy.bounds() {
                    Some((lo, hi)) => (width_low.max(lo), width_high.min(hi)),
                    None => (width_low, width_high),
                };
                let clamped = if x.is_nan() {
                    0_i128.clamp(low, high)
                } else if x > 0.0 {
                    high
                } else {
                    low
                };
                return Ok(Number::Int(clamped));
            }
            // A finite float of 2^127 or more has no `i128` value. It is a
            // multiple of 2^75, so a wrapping store of it is zero at every
            // integer width; a saturating one clamps by its sign, any other
            // does not fit.
            if x.abs() >= I128_LIMIT {
                return match policy.kind() {
                    crate::ir::StorePolicyKind::Wrapping => Ok(Number::Int(0)),
                    crate::ir::StorePolicyKind::Saturating => {
                        let (width_low, width_high) = integer_range(to).unwrap_or((0, 0));
                        let (low, high) = match policy.bounds() {
                            Some((lo, hi)) => (width_low.max(lo), width_high.min(hi)),
                            None => (width_low, width_high),
                        };
                        Ok(Number::Int(if x > 0.0 { high } else { low }))
                    }
                    crate::ir::StorePolicyKind::Trapping | crate::ir::StorePolicyKind::Plain => {
                        Err(NumericError::OutOfRange {
                            value: x.to_string(),
                            to,
                        })
                    }
                };
            }
            // Truncate toward zero: exact, the magnitude is below 2^127.
            x.trunc() as i128
        }
        Number::Bits { .. } => unreachable!("raw bits are filtered before this point"),
    };
    store_integer(exact, to, policy).map(Number::Int)
}

#[allow(
    clippy::cast_possible_truncation,
    reason = "an exactly rounded f64 narrows to f32 with the stated mantissa"
)]
fn to_float(
    value: Number,
    to: ScalarType,
    policy: StorePolicy,
    rounding: Rounding,
) -> Result<Number, NumericError> {
    let result = match (value, to) {
        (Number::Int(v), ScalarType::F32) => Number::F32(int_to_float(v, 24, rounding) as f32),
        (Number::Int(v), ScalarType::F64) => Number::F64(int_to_float(v, 53, rounding)),
        (Number::Int(_), _) => {
            // language: bf16 is storage only, reached through f32
            return Err(impossible("conversion from an integer to bf16"));
        }
        (Number::F32(x), ScalarType::F32) => Number::F32(x),
        (Number::F32(x), ScalarType::F64) => Number::F64(f64::from(x)),
        (Number::F32(x), ScalarType::F16) => Number::F16(f32_to_f16(x, rounding)),
        (Number::F32(x), ScalarType::Bf16) => Number::Bf16(f32_to_bf16(x, rounding)),
        (Number::F64(x), ScalarType::F32) => Number::F32(f64_to_f32(x, rounding)),
        (Number::F64(x), ScalarType::F64) => Number::F64(x),
        (Number::F64(_), _) => {
            // language: f16 and bf16 are storage only, reached through f32
            return Err(impossible("narrowing f64 to 16-bit float in one step"));
        }
        (Number::F16(bits), ScalarType::F16) => Number::F16(bits),
        (Number::F16(bits), ScalarType::F32) => Number::F32(half_to_f32(bits)),
        (Number::F16(bits), ScalarType::F64) => Number::F64(f64::from(half_to_f32(bits))),
        (Number::F16(_), ScalarType::Bf16) => {
            return Err(impossible("direct conversion between f16 and bf16"));
        }
        (Number::Bf16(bits), ScalarType::Bf16) => Number::Bf16(bits),
        (Number::Bf16(bits), ScalarType::F32) => Number::F32(bf16_to_f32(bits)),
        (Number::Bf16(bits), ScalarType::F64) => Number::F64(f64::from(bf16_to_f32(bits))),
        (Number::Bf16(_), ScalarType::F16) => {
            return Err(impossible("direct conversion between bf16 and f16"));
        }
        _ => {
            return Err(internal("a conversion into a type that is not a float"));
        }
    };
    let landed = match result {
        Number::F32(x) => f64::from(x),
        Number::F64(x) => x,
        Number::F16(bits) => f64::from(half_to_f32(bits)),
        Number::Bf16(bits) => f64::from(bf16_to_f32(bits)),
        _ => 0.0,
    };
    check_trapping_float(landed, to, policy)?;
    Ok(result)
}

// ---------------------------------------------------------------------------
// Raw bits
// ---------------------------------------------------------------------------

/// The mask of the low `width` bits.
pub const fn bits_mask(width: u32) -> u64 {
    if width >= 64 {
        u64::MAX
    } else {
        (1u64 << width) - 1
    }
}

/// `value << count` at `width` bits: bits shifted off the top are dropped, a
/// shift by `width` or more gives zero.
///
/// # Errors
///
/// [`NumericError::NegativeShift`] for a negative count.
pub fn bits_shl(width: u32, value: u64, count: i128) -> Result<u64, NumericError> {
    if count < 0 {
        return Err(NumericError::NegativeShift { count });
    }
    if count >= i128::from(width) {
        return Ok(0);
    }
    Ok((value << count) & bits_mask(width))
}

/// `value >> count` at `width` bits, logical (zero-filling): a shift by
/// `width` or more gives zero.
///
/// # Errors
///
/// [`NumericError::NegativeShift`] for a negative count.
pub fn bits_shr(width: u32, value: u64, count: i128) -> Result<u64, NumericError> {
    if count < 0 {
        return Err(NumericError::NegativeShift { count });
    }
    if count >= i128::from(width) {
        return Ok(0);
    }
    Ok((value & bits_mask(width)) >> count)
}

/// Complement: flips exactly the low `width` bits.
pub const fn bits_not(width: u32, value: u64) -> u64 {
    !value & bits_mask(width)
}

/// Bitwise and at `width` bits.
pub const fn bits_and(width: u32, a: u64, b: u64) -> u64 {
    a & b & bits_mask(width)
}

/// Bitwise or at `width` bits.
pub const fn bits_or(width: u32, a: u64, b: u64) -> u64 {
    (a | b) & bits_mask(width)
}

/// Bitwise exclusive or at `width` bits.
pub const fn bits_xor(width: u32, a: u64, b: u64) -> u64 {
    (a ^ b) & bits_mask(width)
}

/// Ordering by unsigned bit pattern at `width` bits.
pub fn bits_compare(width: u32, a: u64, b: u64) -> Ordering {
    (a & bits_mask(width)).cmp(&(b & bits_mask(width)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use StorePolicy::{Plain, Saturating, Trapping, Wrapping};

    const NE: Rounding = Rounding::NearestEven;
    const TZ: Rounding = Rounding::TowardZero;

    fn int(value: i128, to: ScalarType, policy: StorePolicy) -> Result<i128, NumericError> {
        store_integer(value, to, policy)
    }

    #[test]
    fn exact_arithmetic_meets_the_store_only_at_the_store() {
        // (a + b) / 2 with wrapping<u8> 200 and 100 is 150; the sum 300 is only
        // reduced when it is stored.
        let sum = 200i128 + 100;
        assert_eq!(sum / 2, 150);
        assert_eq!(int(sum, ScalarType::U8, Wrapping), Ok(44));
        assert_eq!(int(sum / 2, ScalarType::U8, Wrapping), Ok(150));
    }

    #[test]
    fn saturating_clamps_once_at_the_store() {
        // 250 + 200 - 100 stores 255 into saturating<u8>, not the 155 that
        // clamping each step would give.
        assert_eq!(int(250 + 200 - 100, ScalarType::U8, Saturating), Ok(255));
        // Clamping each step would give 155: that needs separate stores.
        let step = int(250 + 200, ScalarType::U8, Saturating).unwrap();
        assert_eq!(int(step - 100, ScalarType::U8, Saturating), Ok(155));
        assert_eq!(int(-5, ScalarType::U8, Saturating), Ok(0));
        assert_eq!(
            int(1 << 70, ScalarType::I64, Saturating),
            Ok(i128::from(i64::MAX))
        );
        assert_eq!(
            int(-(1 << 70), ScalarType::I32, Saturating),
            Ok(i128::from(i32::MIN))
        );
    }

    #[test]
    fn wrapping_reduces_modulo_the_width_into_the_destination_range() {
        assert_eq!(int(256, ScalarType::U8, Wrapping), Ok(0));
        assert_eq!(int(-1, ScalarType::U8, Wrapping), Ok(255));
        assert_eq!(int(100 + 100, ScalarType::I8, Wrapping), Ok(-56));
        assert_eq!(int(-129, ScalarType::I8, Wrapping), Ok(127));
        assert_eq!(int(1 << 64, ScalarType::U64, Wrapping), Ok(0));
        assert_eq!(
            int(i128::from(u64::MAX) + 2, ScalarType::U64, Wrapping),
            Ok(1)
        );
        assert_eq!(
            int(i128::from(i64::MAX) + 1, ScalarType::I64, Wrapping),
            Ok(i128::from(i64::MIN))
        );
    }

    /// The legal-only word and overflow references at their boundaries.
    #[test]
    fn word_reduces_the_exact_result_modulo_the_carrier() {
        use WordOp::{Add, Mul, Sub};
        // i64::MIN - 1 wraps to i64::MAX and overflows.
        assert_eq!(
            word(Sub, ScalarType::I64, i128::from(i64::MIN), 1),
            Ok(i128::from(i64::MAX))
        );
        assert!(matches!(
            overflows(Sub, ScalarType::I64, i128::from(i64::MIN), 1),
            Ok(true)
        ));
        // u32::MAX * u32::MAX wraps to 1 at u32 and overflows.
        assert_eq!(
            word(
                Mul,
                ScalarType::U32,
                i128::from(u32::MAX),
                i128::from(u32::MAX)
            ),
            Ok(1)
        );
        assert!(matches!(
            overflows(
                Mul,
                ScalarType::U32,
                i128::from(u32::MAX),
                i128::from(u32::MAX)
            ),
            Ok(true)
        ));
        // i32::MAX + 1 wraps to i32::MIN and overflows.
        assert_eq!(
            word(Add, ScalarType::I32, i128::from(i32::MAX), 1),
            Ok(i128::from(i32::MIN))
        );
        assert!(matches!(
            overflows(Add, ScalarType::I32, i128::from(i32::MAX), 1),
            Ok(true)
        ));
        // A non-overflowing case.
        assert_eq!(word(Add, ScalarType::U8, 1, 2), Ok(3));
        assert!(matches!(overflows(Add, ScalarType::U8, 1, 2), Ok(false)));
    }

    #[test]
    fn word_shift_gives_zero_at_and_past_the_width() {
        use WordOp::Shl;
        // 1 << 32 at u32: zero, and it overflows.
        assert_eq!(word(Shl, ScalarType::U32, 1, 32), Ok(0));
        assert!(matches!(overflows(Shl, ScalarType::U32, 1, 32), Ok(true)));
        // 0 << anything is zero and never overflows, even past the width.
        assert_eq!(word(Shl, ScalarType::U32, 0, 40), Ok(0));
        assert!(matches!(overflows(Shl, ScalarType::U32, 0, 40), Ok(false)));
        // 1 << 31 at i32 is the negative word i32::MIN.
        assert_eq!(word(Shl, ScalarType::I32, 1, 31), Ok(i128::from(i32::MIN)));
        assert!(matches!(overflows(Shl, ScalarType::I32, 1, 31), Ok(true)));
        // 3 << 64 at u64: zero, overflow.
        assert_eq!(word(Shl, ScalarType::U64, 3, 64), Ok(0));
        assert!(matches!(overflows(Shl, ScalarType::U64, 3, 64), Ok(true)));
        // Counts at or above 128 must be caught before a Rust i128 shift.
        assert_eq!(word(Shl, ScalarType::U32, 1, 128), Ok(0));
        assert!(matches!(overflows(Shl, ScalarType::U32, 1, 128), Ok(true)));
        // Shifting the largest u64 by its width also gives zero and overflows.
        assert_eq!(word(Shl, ScalarType::U64, i128::from(u64::MAX), 64), Ok(0));
        assert!(matches!(
            overflows(Shl, ScalarType::U64, i128::from(u64::MAX), 64),
            Ok(true)
        ));
        // A count of 127 is also past the carrier width, not an i128 shift.
        assert_eq!(word(Shl, ScalarType::U64, 1, 127), Ok(0));
        assert!(matches!(overflows(Shl, ScalarType::U64, 1, 127), Ok(true)));
        // A negative count is a named error, not a value, even when the
        // shifted value is zero.
        assert_eq!(
            word(Shl, ScalarType::U32, 1, -1),
            Err(NumericError::NegativeShift { count: -1 })
        );
        assert_eq!(
            word(Shl, ScalarType::U32, 0, -1),
            Err(NumericError::NegativeShift { count: -1 })
        );
        assert_eq!(
            overflows(Shl, ScalarType::U32, 0, -1),
            Err(NumericError::NegativeShift { count: -1 })
        );
        // A float carrier is refused by name.
        assert_eq!(
            word(WordOp::Add, ScalarType::F32, 1, 2),
            Err(NumericError::Unsupported {
                what: "word arithmetic at a non-integer carrier"
            })
        );
    }

    /// The wrapped value is the value modulo 2^W whatever the exact value's
    /// size: the reduction must not overflow `i128` on its way.
    #[test]
    fn wrapping_an_extreme_exact_value_does_not_overflow() {
        assert_eq!(int(i128::MAX, ScalarType::I8, Wrapping), Ok(-1));
        assert_eq!(int(i128::MAX, ScalarType::I64, Wrapping), Ok(-1));
        assert_eq!(int(i128::MAX, ScalarType::U8, Wrapping), Ok(255));
        assert_eq!(int(i128::MIN, ScalarType::I8, Wrapping), Ok(0));
        assert_eq!(int(i128::MIN, ScalarType::I64, Wrapping), Ok(0));
        assert_eq!(int(i128::MIN + 1, ScalarType::U64, Wrapping), Ok(1));
        assert_eq!(int(i128::MAX - 5, ScalarType::I32, Wrapping), Ok(-6));
    }

    /// A finite float past 2^127 is a multiple of 2^64, so a wrapping store of
    /// it is zero at every width, not the saturated `i128` reduced.
    #[test]
    fn a_float_past_the_i128_range_wraps_to_zero() {
        for big in [
            2f64.powi(127),
            2f64.powi(200),
            f64::MAX,
            -(2f64.powi(127)),
            -f64::MAX,
        ] {
            for to in [
                ScalarType::U8,
                ScalarType::I8,
                ScalarType::U32,
                ScalarType::I64,
                ScalarType::U64,
            ] {
                assert_eq!(
                    convert(Number::F64(big), to, Wrapping, NE),
                    Ok(Number::Int(0)),
                    "{big} into {to}"
                );
                assert!(
                    convert(Number::F64(big), to, Trapping, NE).is_err(),
                    "{big} into {to}"
                );
            }
        }
        assert_eq!(
            convert(Number::F64(f64::MAX), ScalarType::U64, Saturating, NE),
            Ok(Number::Int(i128::from(u64::MAX)))
        );
        assert_eq!(
            convert(Number::F64(-f64::MAX), ScalarType::I64, Saturating, NE),
            Ok(Number::Int(i128::from(i64::MIN)))
        );
    }

    #[test]
    fn trapping_and_plain_refuse_what_does_not_fit_and_pass_what_does() {
        for policy in [Trapping, Plain] {
            assert_eq!(int(255, ScalarType::U8, policy), Ok(255));
            assert_eq!(
                int(256, ScalarType::U8, policy),
                Err(NumericError::OutOfRange {
                    value: "256".into(),
                    to: ScalarType::U8
                })
            );
            assert!(int(-1, ScalarType::U32, policy).is_err());
            assert_eq!(
                int(i128::from(i32::MIN), ScalarType::I32, policy),
                Ok(i128::from(i32::MIN))
            );
        }
        assert!(store_integer(1, ScalarType::F32, Plain).is_err());
    }

    #[test]
    fn float_cells_follow_their_container() {
        let big = Number::F64(1.0e300);
        // Plain and saturating give infinity, never the largest finite value.
        for policy in [Plain, Saturating] {
            assert_eq!(
                convert(big, ScalarType::F32, policy, NE),
                Ok(Number::F32(f32::INFINITY))
            );
        }
        // NaN propagates.
        match convert(Number::F64(f64::NAN), ScalarType::F32, Plain, NE) {
            Ok(Number::F32(x)) => assert!(x.is_nan()),
            other => panic!("{other:?}"),
        }
        // Only a trapping cell errors, and only for a non-finite landing value.
        assert_eq!(
            convert(big, ScalarType::F32, Trapping, NE),
            Err(NumericError::NonFinite {
                to: ScalarType::F32
            })
        );
        assert_eq!(
            convert(Number::F64(2.5), ScalarType::F32, Trapping, NE),
            Ok(Number::F32(2.5))
        );
        assert_eq!(
            convert(Number::F32(f32::NAN), ScalarType::F32, Trapping, NE),
            Err(NumericError::NonFinite {
                to: ScalarType::F32
            })
        );
        // A modular word takes an integer width.
        assert!(matches!(
            convert(Number::F32(1.0), ScalarType::F32, Wrapping, NE),
            Err(NumericError::Unsupported { .. })
        ));
    }

    #[test]
    fn float_to_integer_truncates_toward_zero_and_saturating_clamps() {
        let conv = |x: f64, to, policy| convert(Number::F64(x), to, policy, NE);
        assert_eq!(conv(2.9, ScalarType::I32, Plain), Ok(Number::Int(2)));
        assert_eq!(conv(-2.9, ScalarType::I32, Plain), Ok(Number::Int(-2)));
        assert_eq!(
            conv(300.0, ScalarType::U8, Saturating),
            Ok(Number::Int(255))
        );
        assert_eq!(conv(-3.0, ScalarType::U8, Saturating), Ok(Number::Int(0)));
        assert_eq!(
            conv(f64::NAN, ScalarType::I32, Saturating),
            Ok(Number::Int(0))
        );
        assert_eq!(
            conv(f64::INFINITY, ScalarType::I32, Saturating),
            Ok(Number::Int(i128::from(i32::MAX)))
        );
        assert_eq!(
            conv(f64::NEG_INFINITY, ScalarType::I32, Saturating),
            Ok(Number::Int(i128::from(i32::MIN)))
        );
        assert_eq!(
            conv(300.0, ScalarType::U8, Trapping),
            Err(NumericError::OutOfRange {
                value: "300".into(),
                to: ScalarType::U8
            })
        );
        // A non-finite source is an error under every policy but saturating.
        for policy in [Plain, Trapping, Wrapping] {
            assert_eq!(
                conv(f64::NAN, ScalarType::I32, policy),
                Err(NumericError::NonFinite {
                    to: ScalarType::I32
                })
            );
            assert!(conv(f64::INFINITY, ScalarType::I32, policy).is_err());
        }
        assert_eq!(conv(300.7, ScalarType::U8, Wrapping), Ok(Number::Int(44)));
    }

    #[test]
    fn integer_to_float_rounds_as_stated() {
        // 2^24 + 1 is the first integer an f32 cannot hold.
        let v = (1i128 << 24) + 1;
        assert_eq!(
            convert(Number::Int(v), ScalarType::F32, Plain, NE),
            Ok(Number::F32(16_777_216.0)),
            "a tie goes to even"
        );
        assert_eq!(
            convert(Number::Int(v + 2), ScalarType::F32, Plain, NE),
            Ok(Number::F32(16_777_220.0))
        );
        assert_eq!(
            convert(Number::Int(v + 1), ScalarType::F32, Plain, NE),
            Ok(Number::F32(16_777_218.0)),
            "representable"
        );
        assert_eq!(
            convert(Number::Int(v + 2), ScalarType::F32, Plain, TZ),
            Ok(Number::F32(16_777_218.0))
        );
        assert_eq!(
            convert(Number::Int(-(v + 2)), ScalarType::F32, Plain, TZ),
            Ok(Number::F32(-16_777_218.0))
        );
        assert_eq!(
            convert(
                Number::Int(i128::from(u64::MAX)),
                ScalarType::F32,
                Plain,
                NE
            ),
            Ok(Number::F32(18_446_744_073_709_551_616.0))
        );
        assert_eq!(
            convert(
                Number::Int(i128::from(u64::MAX)),
                ScalarType::F32,
                Plain,
                TZ
            ),
            Ok(Number::F32(18_446_742_974_197_923_840.0))
        );
        assert_eq!(
            convert(Number::Int((1 << 53) + 1), ScalarType::F64, Plain, NE),
            Ok(Number::F64(9_007_199_254_740_992.0))
        );
        assert_eq!(
            convert(Number::Int((1 << 53) + 3), ScalarType::F64, Plain, NE),
            Ok(Number::F64(9_007_199_254_740_996.0))
        );
        assert_eq!(
            convert(Number::Int(0), ScalarType::F32, Plain, NE),
            Ok(Number::F32(0.0))
        );
        // Every i128 value is inside the f32 range, so an integer never makes infinity.
        assert!(
            matches!(convert(Number::Int(i128::MAX), ScalarType::F32, Plain, NE), Ok(Number::F32(x)) if x.is_finite())
        );
    }

    #[test]
    fn f64_to_f32_rounds_as_stated() {
        let just_above_one = 1.0 + 2f64.powi(-24) + 2f64.powi(-40); // above the f32 midpoint
        assert_eq!(f64_to_f32(just_above_one, NE), 1.0 + f32::EPSILON);
        assert_eq!(f64_to_f32(just_above_one, TZ), 1.0);
        assert_eq!(f64_to_f32(-just_above_one, TZ), -1.0);
        // Exactly representable values are unchanged by either rounding.
        assert_eq!(f64_to_f32(0.5, TZ), 0.5);
        // Beyond the range: infinity to nearest, the largest finite toward zero.
        assert_eq!(f64_to_f32(1.0e300, NE), f32::INFINITY);
        assert_eq!(f64_to_f32(1.0e300, TZ), f32::MAX);
        assert_eq!(f64_to_f32(-1.0e300, TZ), f32::MIN);
        assert_eq!(f64_to_f32(f64::INFINITY, TZ), f32::INFINITY);
        assert!(f64_to_f32(f64::NAN, TZ).is_nan());
    }

    #[test]
    fn bf16_widens_exactly_and_narrows_with_the_stated_rounding() {
        // Every bf16 value survives a round trip through f32.
        for bits in [
            0x0000u16, 0x8000, 0x3f80, 0xbf80, 0x7f7f, 0x0001, 0x7f80, 0xff80,
        ] {
            assert_eq!(f32_to_bf16(bf16_to_f32(bits), NE), bits, "{bits:#06x}");
            assert_eq!(f32_to_bf16(bf16_to_f32(bits), TZ), bits, "{bits:#06x}");
        }
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(
            convert(Number::Bf16(0xc000), ScalarType::F64, Plain, NE),
            Ok(Number::F64(-2.0))
        );
        // 1 + 2^-8 sits exactly between two bf16 values: nearest-even picks 1.0.
        let tie = 1.0f32 + 2f32.powi(-8);
        assert_eq!(f32_to_bf16(tie, NE), 0x3f80);
        assert_eq!(f32_to_bf16(tie, TZ), 0x3f80);
        // Just above the midpoint rounds up to nearest, truncates down toward zero.
        let above = f32::from_bits(tie.to_bits() + 1);
        assert_eq!(f32_to_bf16(above, NE), 0x3f81);
        assert_eq!(f32_to_bf16(above, TZ), 0x3f80);
        assert_eq!(f32_to_bf16(-above, NE), 0xbf81);
        assert_eq!(f32_to_bf16(-above, TZ), 0xbf80);
        // A tie with an odd lower neighbour rounds up to the even one.
        let odd_tie = f32::from_bits(0x3f81_8000);
        assert_eq!(f32_to_bf16(odd_tie, NE), 0x3f82);
        // Overflow: the largest bf16 plus a half rounds to infinity (nearest), stays finite (toward zero).
        let nearly_inf = f32::from_bits(0x7f7f_ffff);
        assert_eq!(f32_to_bf16(nearly_inf, NE), 0x7f80);
        assert_eq!(f32_to_bf16(nearly_inf, TZ), 0x7f7f);
        // NaN stays a quiet NaN of the same sign.
        let nan = f32_to_bf16(f32::NAN, NE);
        assert!(bf16_to_f32(nan).is_nan());
        assert_eq!(
            f32_to_bf16(f32::from_bits(0xff80_0001), NE) & 0xff80,
            0xff80
        );
        assert!(bf16_to_f32(f32_to_bf16(f32::from_bits(0xff80_0001), TZ)).is_nan());
    }

    #[test]
    fn bf16_conversions_outside_the_f32_step_are_refused_by_name() {
        assert!(matches!(
            convert(Number::F64(1.0), ScalarType::Bf16, Plain, NE),
            Err(NumericError::Unsupported { .. })
        ));
        assert!(matches!(
            convert(Number::Int(1), ScalarType::Bf16, Plain, NE),
            Err(NumericError::Unsupported { .. })
        ));
        assert!(matches!(
            convert(Number::Bf16(0x3f80), ScalarType::I32, Plain, NE),
            Ok(Number::Int(1))
        ));
        // A store of an f32 into a bf16 cell rounds to nearest even.
        assert_eq!(
            store(Number::F32(tie_up()), ScalarType::Bf16, Plain),
            Ok(Number::Bf16(0x3f82))
        );
    }

    #[test]
    fn f16_roundtrip_and_rounding_modes() {
        for bits in 0..=u16::MAX {
            let f = half_to_f32(bits);
            if !f.is_nan() {
                assert_eq!(f32_to_f16(f, NE), bits, "{bits:#06x}");
                assert_eq!(f32_to_f16(f, TZ), bits, "{bits:#06x}");
            } else {
                assert!(half_to_f32(f32_to_f16(f, NE)).is_nan(), "{bits:#06x}");
                assert!(half_to_f32(f32_to_f16(f, TZ)).is_nan(), "{bits:#06x}");
            }
        }
        assert_eq!(half_to_f32(0x3c00), 1.0);
        assert_eq!(
            convert(Number::F16(0xc000), ScalarType::F64, Plain, NE),
            Ok(Number::F64(-2.0))
        );
        // Overflow: 65520.0 (midpoint above 65504.0) rounds to +inf under NE, clamps to 0x7bff under TZ.
        assert_eq!(f32_to_f16(65_520.0, NE), 0x7c00);
        assert_eq!(f32_to_f16(65_520.0, TZ), 0x7bff);
        assert_eq!(f32_to_f16(65_519.0, NE), 0x7bff);
        assert!(matches!(
            convert(Number::F64(1.0), ScalarType::F16, Plain, NE),
            Err(NumericError::Unsupported { .. })
        ));
        assert!(matches!(
            convert(Number::Int(1), ScalarType::F16, Plain, NE),
            Err(NumericError::Unsupported { .. })
        ));
        assert_eq!(
            store(Number::F32(1.5), ScalarType::F16, Trapping),
            Ok(Number::F16(0x3e00))
        );
        assert!(matches!(
            store(Number::F32(65_520.0), ScalarType::F16, Trapping),
            Err(NumericError::NonFinite {
                to: ScalarType::F16
            })
        ));
    }

    fn tie_up() -> f32 {
        f32::from_bits(0x3f81_8000)
    }

    #[test]
    fn a_store_into_the_wrong_family_is_refused_but_a_convert_crosses() {
        assert!(matches!(
            store(Number::Int(1), ScalarType::F32, Plain),
            Err(NumericError::Unsupported { .. })
        ));
        assert!(matches!(
            store(Number::F32(1.0), ScalarType::I32, Plain),
            Err(NumericError::Unsupported { .. })
        ));
        assert_eq!(
            convert(Number::F32(1.0), ScalarType::I32, Plain, NE),
            Ok(Number::Int(1))
        );
        assert_eq!(
            store(Number::Int(7), ScalarType::U8, Trapping),
            Ok(Number::Int(7))
        );
        assert!(matches!(
            convert(Number::Int(1), ScalarType::Bool, Plain, NE),
            Err(NumericError::Unsupported { .. })
        ));
    }

    #[test]
    fn bits_and_numbers_do_not_mix() {
        let b = Number::Bits {
            width: 32,
            value: 0xdead_beef,
        };
        assert_eq!(convert(b, ScalarType::B32, Plain, NE), Ok(b));
        assert!(convert(b, ScalarType::B16, Plain, NE).is_err());
        assert!(convert(b, ScalarType::U32, Plain, NE).is_err());
        assert!(convert(Number::Int(1), ScalarType::B32, Plain, NE).is_err());
        assert!(convert(b, ScalarType::F32, Plain, NE).is_err());
    }

    #[test]
    fn left_shift_drops_bits_off_the_top_and_a_wide_shift_gives_zero() {
        assert_eq!(bits_shl(8, 0b1100_0001, 1), Ok(0b1000_0010));
        assert_eq!(bits_shl(8, 0xff, 7), Ok(0x80));
        assert_eq!(bits_shl(8, 0xff, 8), Ok(0));
        assert_eq!(bits_shl(8, 0xff, 200), Ok(0));
        assert_eq!(bits_shl(32, 0xffff_ffff, 4), Ok(0xffff_fff0));
        assert_eq!(bits_shl(64, u64::MAX, 63), Ok(1 << 63));
        assert_eq!(bits_shl(64, u64::MAX, 64), Ok(0));
        assert_eq!(bits_shl(16, 1, 0), Ok(1));
    }

    #[test]
    fn right_shift_is_logical_and_a_wide_shift_gives_zero() {
        assert_eq!(bits_shr(8, 0x80, 7), Ok(1));
        assert_eq!(bits_shr(8, 0x80, 8), Ok(0));
        assert_eq!(bits_shr(32, 0x8000_0000, 31), Ok(1));
        assert_eq!(bits_shr(64, u64::MAX, 1), Ok(u64::MAX >> 1));
        assert_eq!(bits_shr(16, 0xffff, 100), Ok(0));
    }

    #[test]
    fn a_negative_shift_count_is_an_error() {
        assert_eq!(
            bits_shl(8, 1, -1),
            Err(NumericError::NegativeShift { count: -1 })
        );
        assert_eq!(
            bits_shr(64, 1, -64),
            Err(NumericError::NegativeShift { count: -64 })
        );
    }

    #[test]
    fn complement_flips_exactly_the_width() {
        assert_eq!(bits_not(8, 0b0000_0101), 0b1111_1010);
        assert_eq!(bits_not(8, 0), 0xff);
        assert_eq!(bits_not(16, 0xffff), 0);
        assert_eq!(bits_not(32, 0), 0xffff_ffff);
        assert_eq!(bits_not(64, 0), u64::MAX);
        // A value with stray high bits is read at the width.
        assert_eq!(bits_not(8, 0x1ff), 0);
    }

    #[test]
    fn bit_ordering_is_unsigned_at_the_width() {
        assert_eq!(bits_compare(8, 0x80, 0x7f), Ordering::Greater);
        assert_eq!(bits_compare(8, 0xff, 0x00), Ordering::Greater);
        assert_eq!(bits_compare(32, 0x8000_0000, 1), Ordering::Greater);
        assert_eq!(bits_compare(16, 3, 3), Ordering::Equal);
        assert_eq!(bits_compare(8, 0x1ff, 0xff), Ordering::Equal);
        assert_eq!(bits_and(8, 0xf0, 0x3c), 0x30);
        assert_eq!(bits_or(8, 0xf0, 0x0f), 0xff);
        assert_eq!(bits_xor(8, 0xff, 0x0f), 0xf0);
    }

    /// Ruling 17: the envelope is the union of the `i64` and `u64` ranges, and
    /// its edges are inside it while the next value each way is not.
    #[test]
    fn the_integer_envelope_is_the_union_of_the_i64_and_u64_ranges() {
        assert_eq!(
            INTEGER_ENVELOPE,
            (i128::from(i64::MIN), i128::from(u64::MAX))
        );
        for value in [
            i128::from(i64::MIN),
            i128::from(i64::MIN) + 1,
            -1,
            0,
            1,
            i128::from(i64::MAX),
            i128::from(i64::MAX) + 1,
            i128::from(u64::MAX),
        ] {
            assert!(in_integer_envelope(value), "{value}");
        }
        for value in [
            i128::from(i64::MIN) - 1,
            i128::from(u64::MAX) + 1,
            i128::MAX,
            i128::MIN,
        ] {
            assert!(!in_integer_envelope(value), "{value}");
        }
        // A narrower cell range is not the envelope: `u64` stops at zero below.
        assert_eq!(
            integer_range(ScalarType::U64),
            Some((0, INTEGER_ENVELOPE.1))
        );
    }

    #[test]
    fn type_helpers() {
        assert_eq!(integer_range(ScalarType::I8), Some((-128, 127)));
        assert_eq!(
            integer_range(ScalarType::U64),
            Some((0, i128::from(u64::MAX)))
        );
        assert_eq!(integer_range(ScalarType::F32), None);
        assert_eq!(bits_width(ScalarType::B16), Some(16));
        assert_eq!(bits_width(ScalarType::U16), None);
        assert_eq!(bits_mask(64), u64::MAX);
        assert_eq!(bits_mask(8), 0xff);
    }
}

#[cfg(test)]
#[path = "semantics_test.rs"]
mod kernel_tolerance_tests;
