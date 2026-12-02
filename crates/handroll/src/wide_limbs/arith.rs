//! Basic fixed-count `[u64]` limb arithmetic: addition, subtraction, multiplication,
//! negation, absolute value, and sign.
//!
//! All scratch buffers use [`LimbBuf`] (fixed-capacity inline `[u64; MAX_LIMBS]` on the
//! stack across the entire static width domain `1..=65535`, with zero heap allocation).

use super::{
    LimbBuf, abs_magnitude, extend_into, is_negative_signed, is_zero, limb_count, mask_in_place,
    negate_in_place, read_sign_extended,
};

/// Two's-complement addition directly on fixed-count limbs, masked to `dst_bits`.
#[must_use]
pub fn limbs_add(
    lhs: &[u64],
    lh_bits: u16,
    lh_signed: bool,
    rhs: &[u64],
    rh_bits: u16,
    rh_signed: bool,
    dst_bits: u16,
) -> LimbBuf {
    let count = limb_count(dst_bits);
    let mut out = LimbBuf::zeroed(count);
    let mut carry = false;
    for i in 0..count {
        let a = read_sign_extended(lhs, lh_bits, lh_signed, i);
        let b = read_sign_extended(rhs, rh_bits, rh_signed, i);
        let (s1, c1) = a.overflowing_add(b);
        let (s2, c2) = s1.overflowing_add(u64::from(carry));
        out[i] = s2;
        carry = c1 || c2;
    }
    mask_in_place(&mut out, dst_bits);
    out
}

/// Two's-complement subtraction directly on fixed-count limbs, masked to `dst_bits`.
#[must_use]
pub fn limbs_sub(
    lhs: &[u64],
    lh_bits: u16,
    lh_signed: bool,
    rhs: &[u64],
    rh_bits: u16,
    rh_signed: bool,
    dst_bits: u16,
) -> LimbBuf {
    let count = limb_count(dst_bits);
    let mut out = LimbBuf::zeroed(count);
    let mut borrow = false;
    for i in 0..count {
        let a = read_sign_extended(lhs, lh_bits, lh_signed, i);
        let b = read_sign_extended(rhs, rh_bits, rh_signed, i);
        let (d1, b1) = a.overflowing_sub(b);
        let (d2, b2) = d1.overflowing_sub(u64::from(borrow));
        out[i] = d2;
        borrow = b1 || b2;
    }
    mask_in_place(&mut out, dst_bits);
    out
}

/// Schoolbook low-`n` multiplication of two sign-extended fixed-count limb operands,
/// masked to `dst_bits`. Exact whenever the mathematical product fits `dst_bits`.
#[must_use]
pub fn limbs_mul(
    lhs: &[u64],
    lh_bits: u16,
    lh_signed: bool,
    rhs: &[u64],
    rh_bits: u16,
    rh_signed: bool,
    dst_bits: u16,
) -> LimbBuf {
    let count = limb_count(dst_bits);
    let mut a = LimbBuf::zeroed(count);
    let mut b = LimbBuf::zeroed(count);
    extend_into(lhs, lh_bits, lh_signed, &mut a);
    extend_into(rhs, rh_bits, rh_signed, &mut b);
    let mut out = LimbBuf::zeroed(count);
    mul_low_limbs(&a, &b, &mut out);
    mask_in_place(&mut out, dst_bits);
    out
}

/// Compute `out = (a * b) mod 2^(64 * out.len())` into zeroed `out`.
pub(super) fn mul_low_limbs(a: &[u64], b: &[u64], out: &mut [u64]) {
    let n = out.len();
    for (i, &ai) in a.iter().take(n).enumerate() {
        if ai == 0 {
            continue;
        }
        let mut carry: u128 = 0;
        let ai_wide = u128::from(ai);
        for (j, &bj) in b.iter().take(n - i).enumerate() {
            let acc = u128::from(out[i + j]) + ai_wide * u128::from(bj) + carry;
            #[allow(clippy::cast_possible_truncation)]
            {
                out[i + j] = acc as u64;
            }
            carry = acc >> 64;
        }
    }
}

/// Exact arithmetic negation (`-a`) directly on fixed-count limbs.
#[must_use]
pub fn limbs_int_neg(operand: &[u64], src_bits: u16, src_signed: bool, dst_bits: u16) -> LimbBuf {
    let mut out = LimbBuf::zeroed(limb_count(dst_bits));
    extend_into(operand, src_bits, src_signed, &mut out);
    negate_in_place(&mut out);
    mask_in_place(&mut out, dst_bits);
    out
}

/// Absolute value (`|a|`) directly on fixed-count limbs.
#[must_use]
pub fn limbs_int_abs(operand: &[u64], src_bits: u16, src_signed: bool, dst_bits: u16) -> LimbBuf {
    let (_, mag) = abs_magnitude(operand, src_bits, src_signed);
    let count = limb_count(dst_bits);
    let mut out = LimbBuf::zeroed(count);
    let copy_len = count.min(mag.len());
    out[..copy_len].copy_from_slice(&mag[..copy_len]);
    mask_in_place(&mut out, dst_bits);
    out
}

/// Sign (`-1`, `0`, or `1`) directly on fixed-count limbs.
#[must_use]
pub fn limbs_int_sign(operand: &[u64], src_bits: u16, src_signed: bool, dst_bits: u16) -> LimbBuf {
    let count = limb_count(dst_bits);
    if is_zero(operand, src_bits) {
        return LimbBuf::zeroed(count);
    }
    if src_signed && is_negative_signed(operand, src_bits) {
        let mut out = LimbBuf::filled(count, u64::MAX);
        mask_in_place(&mut out, dst_bits);
        out
    } else {
        let mut out = LimbBuf::zeroed(count);
        if let Some(first) = out.first_mut() {
            *first = 1;
        }
        mask_in_place(&mut out, dst_bits);
        out
    }
}

/// Read a non-negative `u64` shift/exponent count from fixed-count limbs, or `None` if `>= 2^64`.
pub(super) fn try_nonneg_u64(limbs: &[u64], bits: u16, signed: bool) -> Option<u64> {
    let count = limb_count(bits);
    for i in 1..count {
        if read_sign_extended(limbs, bits, signed, i) != 0 {
            return None;
        }
    }
    Some(read_sign_extended(limbs, bits, signed, 0))
}
