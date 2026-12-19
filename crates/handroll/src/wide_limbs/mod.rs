//! Fixed-width multi-limb integer and raw-bits helpers over `[u64]` slices.
//!
//! Used by both the runner value model (`radix-mir-values`) and the Cranelift host
//! runtime (`runtime/clif`) for static bit widths `W` in `1..=65535` (especially
//! `W > 128`, where values live in fixed-count `[u64; ceil(W / 64)]` limb arrays
//! distinct from dynamically sized heap `inf`).
//!
//! Representation invariant:
//! - Limbs are stored in little-endian word order (`limbs[0]` holds bits `0..64`).
//! - Raw-bits values (`bits[W]`) and unsigned integers (`unsigned[W]`) keep all
//!   unused high bits above bit `W - 1` cleared to zero.
//! - Signed fixed-width integers (`signed[W]`) keep their two's-complement bit
//!   pattern masked to the low `W` bits (so bit `W - 1` is the sign bit and bits
//!   `>= W` are zero in canonical storage); arithmetic helpers sign-extend from
//!   bit `W - 1` on read and mask back to `W` bits on store.

mod arith;
mod bits_store;
mod convert;
mod div_pow;

pub use arith::*;
pub use bits_store::*;
pub use convert::*;
pub use div_pow::*;

use crate::magnus::Magnus;
use std::cmp::Ordering;
use std::ops::{Deref, DerefMut};

/// Maximum fixed limb count covering the entire static width domain `1..=65535`
/// (`ceil(65535 / 64) = 1024` limbs) plus one scratch guard limb for Knuth division
/// normalization (`un`) and float rounding.
pub const MAX_LIMBS: usize = 1025;

/// Fixed-capacity inline stack `[u64]` limb buffer covering the entire static width
/// domain (`W ∈ 1..=65535`) with zero heap allocation.
#[derive(Clone)]
pub struct LimbBuf {
    len: usize,
    data: [u64; MAX_LIMBS],
}

impl LimbBuf {
    /// Fallibly allocate a fixed-length inline stack buffer filled with `word`.
    /// Returns `None` when `len > MAX_LIMBS`.
    #[must_use]
    pub fn try_filled(len: usize, word: u64) -> Option<Self> {
        if len > MAX_LIMBS {
            return None;
        }
        let mut data = [0_u64; MAX_LIMBS];
        data[..len].fill(word);
        Some(Self { len, data })
    }

    /// Fallibly allocate a zero-initialized inline stack buffer of `len` limbs.
    /// Returns `None` when `len > MAX_LIMBS`.
    #[must_use]
    pub fn try_zeroed(len: usize) -> Option<Self> {
        Self::try_filled(len, 0)
    }

    /// Fallibly copy `slice` into a fixed-length inline stack buffer.
    /// Returns `None` when `slice.len() > MAX_LIMBS`.
    #[must_use]
    pub fn try_from_slice(slice: &[u64]) -> Option<Self> {
        let mut buf = Self::try_zeroed(slice.len())?;
        buf.copy_from_slice(slice);
        Some(buf)
    }

    /// Internal constructor for width-derived counts (`limb_count(u16) <= 1024 < MAX_LIMBS`).
    #[must_use]
    pub(super) fn filled(len: usize, word: u64) -> Self {
        let clamped = len.min(MAX_LIMBS);
        let mut data = [0_u64; MAX_LIMBS];
        data[..clamped].fill(word);
        Self { len: clamped, data }
    }

    /// Internal zero-initialized constructor for width-derived counts.
    #[must_use]
    pub(super) fn zeroed(len: usize) -> Self {
        Self::filled(len, 0)
    }

    /// Convert into an owned boxed limb slice for interpreter `Value` storage.
    #[must_use]
    pub fn into_boxed_slice(self) -> Box<[u64]> {
        self.data[..self.len].to_vec().into_boxed_slice()
    }
}

impl std::fmt::Debug for LimbBuf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(&self.data[..self.len]).finish()
    }
}

impl PartialEq for LimbBuf {
    fn eq(&self, other: &Self) -> bool {
        self.data[..self.len] == other.data[..other.len]
    }
}

impl Eq for LimbBuf {}

impl Deref for LimbBuf {
    type Target = [u64];

    fn deref(&self) -> &[u64] {
        &self.data[..self.len]
    }
}

impl DerefMut for LimbBuf {
    fn deref_mut(&mut self) -> &mut [u64] {
        &mut self.data[..self.len]
    }
}

/// Number of 64-bit limbs required to hold `bits` bits (`ceil(bits / 64)`, at least 1 for `bits >= 1`).
#[must_use]
pub const fn limb_count(bits: u16) -> usize {
    if bits == 0 {
        0
    } else {
        (bits as usize).div_ceil(64)
    }
}

/// Bitmask covering the active low bits of the highest 64-bit limb for width `bits`.
/// Returns `u64::MAX` when `bits` is a positive multiple of 64, and `0` when `bits == 0`.
#[must_use]
pub const fn top_limb_mask(bits: u16) -> u64 {
    if bits == 0 {
        return 0;
    }
    let rem = (bits as u32) % 64;
    if rem == 0 {
        u64::MAX
    } else {
        (1_u64 << rem) - 1
    }
}

/// Mask `limbs` in place to the low `bits` bits, zeroing any unused high bits and extra limbs.
pub fn mask_in_place(limbs: &mut [u64], bits: u16) {
    let count = limb_count(bits);
    if count == 0 {
        limbs.fill(0);
        return;
    }
    if let Some(top) = limbs.get_mut(count - 1) {
        *top &= top_limb_mask(bits);
    }
    if limbs.len() > count {
        limbs[count..].fill(0);
    }
}

/// Whether the `W`-bit two's-complement value stored in `limbs` is negative (bit `W - 1` set).
#[must_use]
pub fn is_negative_signed(limbs: &[u64], bits: u16) -> bool {
    if bits == 0 {
        return false;
    }
    let idx = usize::from(bits - 1) / 64;
    let bit = u32::from(bits - 1) % 64;
    limbs.get(idx).is_some_and(|word| ((word >> bit) & 1) != 0)
}

/// Whether the `bits`-wide value stored in `limbs` is identically zero.
#[must_use]
pub fn is_zero(limbs: &[u64], bits: u16) -> bool {
    let count = limb_count(bits);
    let mask = top_limb_mask(bits);
    for i in 0..count {
        let mut word = limbs.get(i).copied().unwrap_or(0);
        if i + 1 == count {
            word &= mask;
        }
        if word != 0 {
            return false;
        }
    }
    true
}

/// Read limb `idx` of `(limbs, bits, signed)` as a sign-extended (or zero-extended) word.
#[must_use]
pub fn read_sign_extended(limbs: &[u64], bits: u16, signed: bool, idx: usize) -> u64 {
    let count = limb_count(bits);
    let neg = signed && is_negative_signed(limbs, bits);
    if count == 0 {
        return 0;
    }
    if idx + 1 < count {
        limbs.get(idx).copied().unwrap_or(0)
    } else if idx + 1 == count {
        let mask = top_limb_mask(bits);
        let word = limbs.get(idx).copied().unwrap_or(0) & mask;
        if neg { word | !mask } else { word }
    } else if neg {
        u64::MAX
    } else {
        0
    }
}

/// Sign-extend or zero-extend `(src, src_bits, src_signed)` into every limb of `dst`.
pub fn extend_into(src: &[u64], src_bits: u16, src_signed: bool, dst: &mut [u64]) {
    for (idx, slot) in dst.iter_mut().enumerate() {
        *slot = read_sign_extended(src, src_bits, src_signed, idx);
    }
}

/// Extract `(is_negative, magnitude_limbs)` for a fixed-width integer.
///
/// The unsigned magnitude of any `W`-bit signed integer (`|-2^(W-1)| = 2^(W-1)`)
/// always fits in `W` unsigned bits (`limb_count(W)` limbs).
#[must_use]
pub fn abs_magnitude(limbs: &[u64], bits: u16, signed: bool) -> (bool, LimbBuf) {
    let count = limb_count(bits);
    let neg = signed && is_negative_signed(limbs, bits);
    let mut out = LimbBuf::zeroed(count);
    extend_into(limbs, bits, signed, &mut out);
    if neg {
        negate_in_place(&mut out);
    }
    mask_in_place(&mut out, bits);
    (neg, out)
}

/// Negate a two's-complement limb slice in place (`out = -out mod 2^(64*len)`).
pub(crate) fn negate_in_place(limbs: &mut [u64]) {
    let mut carry = true;
    for word in limbs.iter_mut() {
        let inverted = !*word;
        let (sum, next_carry) = inverted.overflowing_add(u64::from(carry));
        *word = sum;
        carry = next_carry;
    }
}

/// Exact range check on fixed-count limbs: whether `(src, src_bits, src_signed)` fits
/// in `(dst_bits, dst_signed)` without overflow.
#[must_use]
pub fn fits_width(
    src: &[u64],
    src_bits: u16,
    src_signed: bool,
    dst_bits: u16,
    dst_signed: bool,
) -> bool {
    if dst_bits == 0 || (dst_signed && dst_bits < 2) {
        return false;
    }
    let src_neg = src_signed && is_negative_signed(src, src_bits);
    let src_count = limb_count(src_bits);
    if !dst_signed {
        if src_neg {
            return false;
        }
        let dst_count = limb_count(dst_bits);
        let dst_mask = top_limb_mask(dst_bits);
        for i in 0..src_count {
            let word = read_sign_extended(src, src_bits, false, i);
            if i + 1 == dst_count {
                if (word & !dst_mask) != 0 {
                    return false;
                }
            } else if i >= dst_count && word != 0 {
                return false;
            }
        }
        return true;
    }
    // Signed destination: every bit at position `>= dst_bits - 1` must equal the sign bit.
    let sign_bit = usize::from(dst_bits - 1);
    let sign_word = sign_bit / 64;
    let sign_off = u32::try_from(sign_bit % 64).unwrap_or(0);
    let hi_mask = !0_u64 << sign_off;
    let expected_fill = if src_neg { u64::MAX } else { 0 };
    let max_words = src_count.max(sign_word + 1);
    for i in sign_word..max_words {
        let word = read_sign_extended(src, src_bits, src_signed, i);
        if i == sign_word {
            if (word & hi_mask) != (expected_fill & hi_mask) {
                return false;
            }
        } else if word != expected_fill {
            return false;
        }
    }
    true
}

/// Wrapping store (reduction mod `2^dst_bits`) directly on fixed-count limbs.
#[must_use]
pub fn store_wrapping(src: &[u64], src_bits: u16, src_signed: bool, dst_bits: u16) -> LimbBuf {
    let mut out = LimbBuf::zeroed(limb_count(dst_bits));
    extend_into(src, src_bits, src_signed, &mut out);
    mask_in_place(&mut out, dst_bits);
    out
}

/// Saturating store (clamp to destination min/max) directly on fixed-count limbs.
#[must_use]
pub fn store_saturating(
    src: &[u64],
    src_bits: u16,
    src_signed: bool,
    dst_bits: u16,
    dst_signed: bool,
) -> LimbBuf {
    if fits_width(src, src_bits, src_signed, dst_bits, dst_signed) {
        return store_wrapping(src, src_bits, src_signed, dst_bits);
    }
    let count = limb_count(dst_bits);
    let src_neg = src_signed && is_negative_signed(src, src_bits);
    if src_neg {
        if !dst_signed {
            return LimbBuf::zeroed(count);
        }
        // Signed minimum: `-2^(dst_bits - 1)` has only bit `dst_bits - 1` set.
        let mut out = LimbBuf::zeroed(count);
        let idx = usize::from(dst_bits - 1) / 64;
        let bit = u32::from(dst_bits - 1) % 64;
        if let Some(slot) = out.get_mut(idx) {
            *slot = 1_u64 << bit;
        }
        return out;
    }
    // Positive saturation: `2^dst_bits - 1` (unsigned) or `2^(dst_bits - 1) - 1` (signed).
    let mut out = LimbBuf::filled(count, u64::MAX);
    let max_bits = if dst_signed { dst_bits - 1 } else { dst_bits };
    mask_in_place(&mut out, max_bits);
    out
}

/// Trapping store check directly on fixed-count limbs: returns `Some` iff the value fits.
#[must_use]
pub fn store_trapping(
    src: &[u64],
    src_bits: u16,
    src_signed: bool,
    dst_bits: u16,
    dst_signed: bool,
) -> Option<LimbBuf> {
    fits_width(src, src_bits, src_signed, dst_bits, dst_signed)
        .then(|| store_wrapping(src, src_bits, src_signed, dst_bits))
}

/// Extract exact `i128` value directly from fixed-count limbs if it fits `i128`.
#[must_use]
pub fn try_to_i128(limbs: &[u64], bits: u16, signed: bool) -> Option<i128> {
    if !fits_width(limbs, bits, signed, 128, true) {
        return None;
    }
    let lo = read_sign_extended(limbs, bits, signed, 0);
    let hi = read_sign_extended(limbs, bits, signed, 1);
    #[allow(clippy::cast_possible_wrap)]
    Some((u128::from(lo) | (u128::from(hi) << 64)) as i128)
}

/// Extract exact `u128` value directly from fixed-count limbs if it fits `u128`.
#[must_use]
pub fn try_to_u128(limbs: &[u64], bits: u16, signed: bool) -> Option<u128> {
    if !fits_width(limbs, bits, signed, 128, false) {
        return None;
    }
    let lo = read_sign_extended(limbs, bits, signed, 0);
    let hi = read_sign_extended(limbs, bits, signed, 1);
    Some(u128::from(lo) | (u128::from(hi) << 64))
}

/// Test whether `value` fits in `unsigned[bits]` (`0..=2^bits - 1`).
#[must_use]
pub fn magnus_fits_unsigned(value: &Magnus, bits: u16) -> bool {
    !value.is_negative() && value.bit_len() <= u64::from(bits)
}

/// Test whether `value` fits in `signed[bits]` (`-2^(bits-1)..=2^(bits-1) - 1`).
#[must_use]
pub fn magnus_fits_signed(value: &Magnus, bits: u16) -> bool {
    if bits < 2 {
        return false;
    }
    let limit = u64::from(bits - 1);
    if !value.is_negative() {
        value.bit_len() <= limit
    } else {
        // `-value - 1` must fit in `bits - 1` unsigned bits so `value >= -2^(bits - 1)`.
        let shifted = (-value) - Magnus::one();
        shifted.bit_len() <= limit
    }
}

/// Decode little-endian `u64` limbs masked to `bits` into a non-negative `Magnus` (`inf` interop).
#[must_use]
pub fn limbs_to_magnus_unsigned(limbs: &[u64], bits: u16) -> Magnus {
    let count = limb_count(bits);
    if count == 0 {
        return Magnus::zero();
    }
    let mut bytes = Vec::with_capacity(count * 8 + 1);
    let mask = top_limb_mask(bits);
    for i in 0..count {
        let mut word = limbs.get(i).copied().unwrap_or(0);
        if i + 1 == count {
            word &= mask;
        }
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    // `Magnus::from_bytes_le` is signed two's complement; append a zero byte so
    // magnitudes with bit `count * 64 - 1` set stay non-negative.
    bytes.push(0);
    Magnus::from_bytes_le(&bytes)
}

/// Decode little-endian `u64` limbs as a `bits`-bit two's-complement signed `Magnus` (`inf` interop).
#[must_use]
pub fn limbs_to_magnus_signed(limbs: &[u64], bits: u16) -> Magnus {
    if bits == 0 {
        return Magnus::zero();
    }
    if !is_negative_signed(limbs, bits) {
        return limbs_to_magnus_unsigned(limbs, bits);
    }
    let count = limb_count(bits);
    let mask = top_limb_mask(bits);
    let mut bytes = Vec::with_capacity(count * 8 + 1);
    for i in 0..count {
        let mut word = limbs.get(i).copied().unwrap_or(0);
        if i + 1 == count {
            word = (word & mask) | !mask;
        }
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    // Ensure top sign byte is 0xFF so `Magnus::from_bytes_le` always sees a negative value.
    bytes.push(0xFF);
    Magnus::from_bytes_le(&bytes)
}

/// Encode `value` into `ceil(bits / 64)` little-endian `u64` limbs reduced modulo `2^bits` (`inf` interop).
#[must_use]
pub fn limbs_from_magnus_wrapping(value: &Magnus, bits: u16) -> Box<[u64]> {
    let count = limb_count(bits);
    if count == 0 {
        return Box::new([]);
    }
    let fill_byte = if value.is_negative() {
        0xFF_u8
    } else {
        0x00_u8
    };
    let fill_word = if value.is_negative() { u64::MAX } else { 0_u64 };
    let mut out = vec![fill_word; count];
    let bytes = value.to_bytes_le();
    for (i, dst) in out.iter_mut().enumerate() {
        let start = i * 8;
        if start >= bytes.len() {
            break;
        }
        let mut buf = [fill_byte; 8];
        let end = (start + 8).min(bytes.len());
        buf[..end - start].copy_from_slice(&bytes[start..end]);
        *dst = u64::from_le_bytes(buf);
    }
    mask_in_place(&mut out, bits);
    out.into_boxed_slice()
}

/// Encode a `Magnus` into `unsigned[bits]` limbs if it fits `0..=2^bits - 1` (`inf` interop).
#[must_use]
pub fn limbs_from_magnus_unsigned(value: &Magnus, bits: u16) -> Option<Box<[u64]>> {
    magnus_fits_unsigned(value, bits).then(|| limbs_from_magnus_wrapping(value, bits))
}

/// Encode a `Magnus` into `signed[bits]` limbs if it fits `-2^(bits-1)..=2^(bits-1) - 1` (`inf` interop).
#[must_use]
pub fn limbs_from_magnus_signed(value: &Magnus, bits: u16) -> Option<Box<[u64]>> {
    magnus_fits_signed(value, bits).then(|| limbs_from_magnus_wrapping(value, bits))
}

/// Clamp `value` to the inclusive range of `signed[bits]` or `unsigned[bits]` (`inf` interop).
#[must_use]
pub fn clamp_magnus_to_width(value: &Magnus, bits: u16, signed: bool) -> Magnus {
    if signed {
        if magnus_fits_signed(value, bits) {
            return value.clone();
        }
        if value.is_negative() {
            let Ok(half) = Magnus::one().shl(u64::from(bits - 1)) else {
                return value.clone();
            };
            -half
        } else {
            let Ok(half) = Magnus::one().shl(u64::from(bits - 1)) else {
                return value.clone();
            };
            half - Magnus::one()
        }
    } else {
        if magnus_fits_unsigned(value, bits) {
            return value.clone();
        }
        if value.is_negative() {
            Magnus::zero()
        } else {
            let Ok(bound) = Magnus::one().shl(u64::from(bits)) else {
                return value.clone();
            };
            bound - Magnus::one()
        }
    }
}

/// Wrap `value` modulo `2^bits`, returning the canonical signed or unsigned `Magnus` (`inf` interop).
#[must_use]
pub fn wrap_magnus_to_width(value: &Magnus, bits: u16, signed: bool) -> Magnus {
    let limbs = limbs_from_magnus_wrapping(value, bits);
    if signed {
        limbs_to_magnus_signed(&limbs, bits)
    } else {
        limbs_to_magnus_unsigned(&limbs, bits)
    }
}

/// Construct `bits`-wide limbs from a `u64` (zero-extended, masked to `bits`).
#[must_use]
pub fn limbs_from_u64(value: u64, bits: u16) -> Box<[u64]> {
    limbs_from_u64_buf(value, bits).into_boxed_slice()
}

/// Stack-backed `bits`-wide limbs from a `u64` (zero-extended, masked to `bits`).
#[must_use]
pub fn limbs_from_u64_buf(value: u64, bits: u16) -> LimbBuf {
    let mut out = LimbBuf::zeroed(limb_count(bits));
    if let Some(first) = out.first_mut() {
        *first = value;
    }
    mask_in_place(&mut out, bits);
    out
}

/// Construct `bits`-wide limbs from a `u128` (zero-extended, masked to `bits`).
#[must_use]
pub fn limbs_from_u128(value: u128, bits: u16) -> Box<[u64]> {
    limbs_from_u128_buf(value, bits).into_boxed_slice()
}

/// Stack-backed `bits`-wide limbs from a `u128` (zero-extended, masked to `bits`).
#[must_use]
pub fn limbs_from_u128_buf(value: u128, bits: u16) -> LimbBuf {
    let mut out = LimbBuf::zeroed(limb_count(bits));
    #[allow(clippy::cast_possible_truncation)]
    if let Some(first) = out.first_mut() {
        *first = value as u64;
    }
    #[allow(clippy::cast_possible_truncation)]
    if let Some(second) = out.get_mut(1) {
        *second = (value >> 64) as u64;
    }
    mask_in_place(&mut out, bits);
    out
}

/// Construct `bits`-wide limbs from an `i128` (sign-extended, masked to `bits`).
#[must_use]
pub fn limbs_from_i128(value: i128, bits: u16) -> Box<[u64]> {
    limbs_from_i128_buf(value, bits).into_boxed_slice()
}

/// Stack-backed `bits`-wide limbs from an `i128` (sign-extended, masked to `bits`).
#[must_use]
pub fn limbs_from_i128_buf(value: i128, bits: u16) -> LimbBuf {
    let fill = if value < 0 { u64::MAX } else { 0 };
    let mut out = LimbBuf::filled(limb_count(bits), fill);
    let raw = value.cast_unsigned();
    #[allow(clippy::cast_possible_truncation)]
    if let Some(first) = out.first_mut() {
        *first = raw as u64;
    }
    #[allow(clippy::cast_possible_truncation)]
    if let Some(second) = out.get_mut(1) {
        *second = (raw >> 64) as u64;
    }
    mask_in_place(&mut out, bits);
    out
}

/// Raw-bits AND masked to `bits`.
#[must_use]
pub fn bits_and(lhs: &[u64], rhs: &[u64], bits: u16) -> Box<[u64]> {
    bits_and_buf(lhs, rhs, bits).into_boxed_slice()
}

/// Stack-backed raw-bits AND masked to `bits`.
#[must_use]
pub fn bits_and_buf(lhs: &[u64], rhs: &[u64], bits: u16) -> LimbBuf {
    let count = limb_count(bits);
    let mut out = LimbBuf::zeroed(count);
    for i in 0..count {
        out[i] = lhs.get(i).copied().unwrap_or(0) & rhs.get(i).copied().unwrap_or(0);
    }
    mask_in_place(&mut out, bits);
    out
}

/// Raw-bits OR masked to `bits`.
#[must_use]
pub fn bits_or(lhs: &[u64], rhs: &[u64], bits: u16) -> Box<[u64]> {
    bits_or_buf(lhs, rhs, bits).into_boxed_slice()
}

/// Stack-backed raw-bits OR masked to `bits`.
#[must_use]
pub fn bits_or_buf(lhs: &[u64], rhs: &[u64], bits: u16) -> LimbBuf {
    let count = limb_count(bits);
    let mut out = LimbBuf::zeroed(count);
    for i in 0..count {
        out[i] = lhs.get(i).copied().unwrap_or(0) | rhs.get(i).copied().unwrap_or(0);
    }
    mask_in_place(&mut out, bits);
    out
}

/// Raw-bits XOR masked to `bits`.
#[must_use]
pub fn bits_xor(lhs: &[u64], rhs: &[u64], bits: u16) -> Box<[u64]> {
    bits_xor_buf(lhs, rhs, bits).into_boxed_slice()
}

/// Stack-backed raw-bits XOR masked to `bits`.
#[must_use]
pub fn bits_xor_buf(lhs: &[u64], rhs: &[u64], bits: u16) -> LimbBuf {
    let count = limb_count(bits);
    let mut out = LimbBuf::zeroed(count);
    for i in 0..count {
        out[i] = lhs.get(i).copied().unwrap_or(0) ^ rhs.get(i).copied().unwrap_or(0);
    }
    mask_in_place(&mut out, bits);
    out
}

/// Raw-bits bitwise NOT masked to `bits`.
#[must_use]
pub fn bits_not(operand: &[u64], bits: u16) -> Box<[u64]> {
    bits_not_buf(operand, bits).into_boxed_slice()
}

/// Stack-backed raw-bits bitwise NOT masked to `bits`.
#[must_use]
pub fn bits_not_buf(operand: &[u64], bits: u16) -> LimbBuf {
    let count = limb_count(bits);
    let mut out = LimbBuf::zeroed(count);
    for i in 0..count {
        out[i] = !operand.get(i).copied().unwrap_or(0);
    }
    mask_in_place(&mut out, bits);
    out
}

/// Raw-bits logical left shift by `shift` bits, masked to `bits`.
#[must_use]
pub fn bits_shl(operand: &[u64], shift: u64, bits: u16) -> Box<[u64]> {
    bits_shl_buf(operand, shift, bits).into_boxed_slice()
}

/// Stack-backed raw-bits logical left shift by `shift` bits, masked to `bits`.
#[must_use]
pub fn bits_shl_buf(operand: &[u64], shift: u64, bits: u16) -> LimbBuf {
    let mut out = LimbBuf::zeroed(limb_count(bits));
    bits_shl_into(operand, shift, bits, &mut out);
    out
}

/// Shift raw bits into exactly the destination's limb count.
pub fn bits_shl_into(operand: &[u64], shift: u64, bits: u16, out: &mut [u64]) {
    let count = limb_count(bits);
    assert_eq!(out.len(), count);
    out.fill(0);
    if shift >= u64::from(bits) || count == 0 {
        return;
    }
    #[allow(clippy::cast_possible_truncation)]
    let word_shift = (shift / 64) as usize;
    #[allow(clippy::cast_possible_truncation)]
    let bit_shift = (shift % 64) as u32;
    for dst in word_shift..count {
        let src_lo = dst - word_shift;
        let lo = operand.get(src_lo).copied().unwrap_or(0);
        if bit_shift == 0 {
            out[dst] = lo;
        } else {
            let hi_part = lo << bit_shift;
            let lo_part = if src_lo > 0 {
                operand.get(src_lo - 1).copied().unwrap_or(0) >> (64 - bit_shift)
            } else {
                0
            };
            out[dst] = hi_part | lo_part;
        }
    }
    mask_in_place(out, bits);
}

/// Raw-bits logical right shift by `shift` bits over a `bits`-wide value.
#[must_use]
pub fn bits_shr(operand: &[u64], shift: u64, bits: u16) -> Box<[u64]> {
    bits_shr_buf(operand, shift, bits).into_boxed_slice()
}

/// Stack-backed raw-bits logical right shift by `shift` bits over a `bits`-wide value.
#[must_use]
pub fn bits_shr_buf(operand: &[u64], shift: u64, bits: u16) -> LimbBuf {
    let mut out = LimbBuf::zeroed(limb_count(bits));
    bits_shr_into(operand, shift, bits, &mut out);
    out
}

/// Shift raw bits into exactly the destination's limb count.
pub fn bits_shr_into(operand: &[u64], shift: u64, bits: u16, out: &mut [u64]) {
    let count = limb_count(bits);
    assert_eq!(out.len(), count);
    out.fill(0);
    if shift >= u64::from(bits) || count == 0 {
        return;
    }
    let mask = top_limb_mask(bits);
    let read_masked = |idx: usize| -> u64 {
        let word = operand.get(idx).copied().unwrap_or(0);
        if idx + 1 == count {
            word & mask
        } else if idx >= count {
            0
        } else {
            word
        }
    };
    #[allow(clippy::cast_possible_truncation)]
    let word_shift = (shift / 64) as usize;
    #[allow(clippy::cast_possible_truncation)]
    let bit_shift = (shift % 64) as u32;
    for dst in 0..count {
        let src = dst + word_shift;
        if src >= count {
            break;
        }
        let lo = read_masked(src);
        if bit_shift == 0 {
            out[dst] = lo;
        } else {
            let lo_part = lo >> bit_shift;
            let hi_part = read_masked(src + 1) << (64 - bit_shift);
            out[dst] = lo_part | hi_part;
        }
    }
    mask_in_place(out, bits);
}

/// Unsigned ordering of two `bits`-wide raw-bit patterns.
#[must_use]
pub fn bits_cmp(lhs: &[u64], rhs: &[u64], bits: u16) -> Ordering {
    let count = limb_count(bits);
    let mask = top_limb_mask(bits);
    for i in (0..count).rev() {
        let mut a = lhs.get(i).copied().unwrap_or(0);
        let mut b = rhs.get(i).copied().unwrap_or(0);
        if i + 1 == count {
            a &= mask;
            b &= mask;
        }
        let ord = a.cmp(&b);
        if ord != Ordering::Equal {
            return ord;
        }
    }
    Ordering::Equal
}

/// Format a `bits`-wide raw-bits value as canonical lowercase `0x`-prefixed hex
/// padded to `ceil(bits / 4)` hex digits.
#[must_use]
pub fn bits_format_hex(limbs: &[u64], bits: u16) -> String {
    let hex_digits = usize::from(bits).div_ceil(4);
    let mut out = String::with_capacity(2 + hex_digits);
    out.push_str("0x");
    let mask = top_limb_mask(bits);
    let count = limb_count(bits);
    for nibble_idx in (0..hex_digits).rev() {
        let bit_pos = nibble_idx * 4;
        let word_idx = bit_pos / 64;
        let bit_in_word = bit_pos % 64;
        let mut word = limbs.get(word_idx).copied().unwrap_or(0);
        if word_idx + 1 == count {
            word &= mask;
        }
        #[allow(clippy::cast_possible_truncation)]
        let nibble = ((word >> bit_in_word) & 0xf) as u8;
        let ch = match nibble {
            0..=9 => (b'0' + nibble) as char,
            _ => (b'a' + (nibble - 10)) as char,
        };
        out.push(ch);
    }
    out
}

/// Compare two fixed-width integers (which may have different widths and signedness) by exact value.
#[must_use]
pub fn limbs_cmp_int(
    lhs: &[u64],
    lhs_bits: u16,
    lhs_signed: bool,
    rhs: &[u64],
    rhs_bits: u16,
    rhs_signed: bool,
) -> Ordering {
    let a_neg = lhs_signed && is_negative_signed(lhs, lhs_bits);
    let b_neg = rhs_signed && is_negative_signed(rhs, rhs_bits);
    match (a_neg, b_neg) {
        (true, false) => Ordering::Less,
        (false, true) => Ordering::Greater,
        (false, false) | (true, true) => {
            let max_count = limb_count(lhs_bits).max(limb_count(rhs_bits));
            for i in (0..max_count).rev() {
                let aw = read_sign_extended(lhs, lhs_bits, lhs_signed, i);
                let bw = read_sign_extended(rhs, rhs_bits, rhs_signed, i);
                let ord = aw.cmp(&bw);
                if ord != Ordering::Equal {
                    return ord;
                }
            }
            Ordering::Equal
        }
    }
}

#[cfg(test)]
#[path = "wide_limbs_test.rs"]
mod tests;
