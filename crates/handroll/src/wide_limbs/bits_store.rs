//! Bitwise integer operations, exact shifts, and narrow store policies over fixed-count `[u64]` limbs.
//!
//! All scratch buffers use [`LimbBuf`] (fixed-capacity inline `[u64; MAX_LIMBS]` on the
//! stack across `1..=65535`, with zero heap allocation).

use super::arith::try_nonneg_u64;
use super::div_pow::limbs_rem_u128_unsigned;
use super::{
    LimbBuf, abs_magnitude, is_negative_signed, is_zero, limb_count, mask_in_place,
    read_sign_extended, try_to_i128,
};

/// Failure reason for exact integer shift operations on fixed-count limbs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftError {
    /// Shift count was negative.
    NegativeCount,
    /// Left shift overflowed the destination width.
    Overflow,
}

/// Binary bitwise operation on sign-extended fixed-count integer limbs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BitwiseOp {
    /// Bitwise AND (`&`).
    And,
    /// Bitwise OR (`|`).
    Or,
    /// Bitwise XOR (`^`).
    Xor,
}

/// Signed/unsigned integer bitwise AND, OR, or XOR on sign-extended limbs, masked to `dst_bits`.
#[must_use]
pub fn limbs_int_bitwise(
    op: BitwiseOp,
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
    limbs_int_bitwise_into(
        op, lhs, lh_bits, lh_signed, rhs, rh_bits, rh_signed, dst_bits, &mut out,
    );
    out
}

/// Write a bitwise operation into exactly the destination's limb count.
pub fn limbs_int_bitwise_into(
    op: BitwiseOp,
    lhs: &[u64],
    lh_bits: u16,
    lh_signed: bool,
    rhs: &[u64],
    rh_bits: u16,
    rh_signed: bool,
    dst_bits: u16,
    out: &mut [u64],
) {
    let count = limb_count(dst_bits);
    assert_eq!(out.len(), count);
    for i in 0..count {
        let a = read_sign_extended(lhs, lh_bits, lh_signed, i);
        let b = read_sign_extended(rhs, rh_bits, rh_signed, i);
        out[i] = match op {
            BitwiseOp::And => a & b,
            BitwiseOp::Or => a | b,
            BitwiseOp::Xor => a ^ b,
        };
    }
    mask_in_place(out, dst_bits);
}

/// Two's-complement bitwise NOT (`~a = -a - 1`) directly on fixed-count limbs.
#[must_use]
pub fn limbs_int_bitnot(
    operand: &[u64],
    src_bits: u16,
    src_signed: bool,
    dst_bits: u16,
) -> LimbBuf {
    let count = limb_count(dst_bits);
    let mut out = LimbBuf::zeroed(count);
    limbs_int_bitnot_into(operand, src_bits, src_signed, dst_bits, &mut out);
    out
}

/// Write a bitwise complement into exactly the destination's limb count.
pub fn limbs_int_bitnot_into(
    operand: &[u64],
    src_bits: u16,
    src_signed: bool,
    dst_bits: u16,
    out: &mut [u64],
) {
    let count = limb_count(dst_bits);
    assert_eq!(out.len(), count);
    for i in 0..count {
        out[i] = !read_sign_extended(operand, src_bits, src_signed, i);
    }
    mask_in_place(out, dst_bits);
}

/// Exact integer left shift (`a << n`) directly on fixed-count limbs.
pub fn limbs_int_shl(
    lhs: &[u64],
    lh_bits: u16,
    lh_signed: bool,
    rhs: &[u64],
    rh_bits: u16,
    rh_signed: bool,
    dst_bits: u16,
) -> Result<LimbBuf, ShiftError> {
    let mut out = LimbBuf::zeroed(limb_count(dst_bits));
    limbs_int_shl_into(
        lhs, lh_bits, lh_signed, rhs, rh_bits, rh_signed, dst_bits, &mut out,
    )?;
    Ok(out)
}

/// Shift left into exactly the destination's limb count.
pub fn limbs_int_shl_into(
    lhs: &[u64],
    lh_bits: u16,
    lh_signed: bool,
    rhs: &[u64],
    rh_bits: u16,
    rh_signed: bool,
    dst_bits: u16,
    out: &mut [u64],
) -> Result<(), ShiftError> {
    if rh_signed && is_negative_signed(rhs, rh_bits) {
        return Err(ShiftError::NegativeCount);
    }
    let count = limb_count(dst_bits);
    assert_eq!(out.len(), count);
    out.fill(0);
    if is_zero(lhs, lh_bits) {
        return Ok(());
    }
    let Some(shift) = try_nonneg_u64(rhs, rh_bits, rh_signed) else {
        return Err(ShiftError::Overflow);
    };
    if shift > u64::from(dst_bits) + 64 {
        return Err(ShiftError::Overflow);
    }
    if shift >= u64::from(dst_bits) {
        // Non-zero operand shifted past the entire destination width.
        return Err(ShiftError::Overflow);
    }
    #[allow(clippy::cast_possible_truncation)]
    let word_shift = (shift / 64) as usize;
    #[allow(clippy::cast_possible_truncation)]
    let bit_shift = (shift % 64) as u32;
    for dst in word_shift..count {
        let src_lo = dst - word_shift;
        let lo = read_sign_extended(lhs, lh_bits, lh_signed, src_lo);
        if bit_shift == 0 {
            out[dst] = lo;
        } else {
            let hi_part = lo << bit_shift;
            let lo_part = if src_lo > 0 {
                read_sign_extended(lhs, lh_bits, lh_signed, src_lo - 1) >> (64 - bit_shift)
            } else {
                0
            };
            out[dst] = hi_part | lo_part;
        }
    }
    mask_in_place(out, dst_bits);
    Ok(())
}

/// Arithmetic integer right shift (`a >> n`, floor division by `2^n`) directly on fixed-count limbs.
pub fn limbs_int_shr(
    lhs: &[u64],
    lh_bits: u16,
    lh_signed: bool,
    rhs: &[u64],
    rh_bits: u16,
    rh_signed: bool,
    dst_bits: u16,
) -> Result<LimbBuf, ShiftError> {
    let mut out = LimbBuf::zeroed(limb_count(dst_bits));
    limbs_int_shr_into(
        lhs, lh_bits, lh_signed, rhs, rh_bits, rh_signed, dst_bits, &mut out,
    )?;
    Ok(out)
}

/// Shift right into exactly the destination's limb count.
pub fn limbs_int_shr_into(
    lhs: &[u64],
    lh_bits: u16,
    lh_signed: bool,
    rhs: &[u64],
    rh_bits: u16,
    rh_signed: bool,
    dst_bits: u16,
    out: &mut [u64],
) -> Result<(), ShiftError> {
    if rh_signed && is_negative_signed(rhs, rh_bits) {
        return Err(ShiftError::NegativeCount);
    }
    let count = limb_count(dst_bits);
    assert_eq!(out.len(), count);
    let neg = lh_signed && is_negative_signed(lhs, lh_bits);
    let Some(shift) = try_nonneg_u64(rhs, rh_bits, rh_signed) else {
        out.fill(if neg { u64::MAX } else { 0 });
        mask_in_place(out, dst_bits);
        return Ok(());
    };
    if shift >= u64::from(lh_bits) {
        out.fill(if neg { u64::MAX } else { 0 });
        mask_in_place(out, dst_bits);
        return Ok(());
    }
    #[allow(clippy::cast_possible_truncation)]
    let word_shift = (shift / 64) as usize;
    #[allow(clippy::cast_possible_truncation)]
    let bit_shift = (shift % 64) as u32;
    for dst in 0..count {
        let src = dst + word_shift;
        let lo = read_sign_extended(lhs, lh_bits, lh_signed, src);
        if bit_shift == 0 {
            out[dst] = lo;
        } else {
            let hi = read_sign_extended(lhs, lh_bits, lh_signed, src + 1);
            out[dst] = (lo >> bit_shift) | (hi << (64 - bit_shift));
        }
    }
    mask_in_place(out, dst_bits);
    Ok(())
}

/// Store a fixed-width limb integer into a narrow `[lo, hi]` `i128` destination range
/// under `policy` (`0` = trapping, `1` = wrapping, `2` = saturating).
///
/// Returns `None` iff `policy == 0` (trapping) and the value falls outside `[lo, hi]`.
#[must_use]
pub fn limbs_narrow_store(
    src: &[u64],
    src_bits: u16,
    src_signed: bool,
    lo: i128,
    hi: i128,
    policy: i32,
) -> Option<i128> {
    if lo > hi {
        return None;
    }
    if let Some(exact) = try_to_i128(src, src_bits, src_signed) {
        if (lo..=hi).contains(&exact) {
            return Some(exact);
        }
        return match policy {
            1 => {
                // `hi - lo + 1` in `u128` handles `i64::MIN..=i64::MAX` and `0..=u64::MAX`.
                let span = hi.abs_diff(lo).checked_add(1)?;
                let offset = if exact >= lo {
                    exact.abs_diff(lo) % span
                } else {
                    let dist = lo.abs_diff(exact) % span;
                    if dist == 0 { 0 } else { span - dist }
                };
                #[allow(clippy::cast_possible_wrap)]
                Some(lo.wrapping_add(offset as i128))
            }
            2 => Some(exact.clamp(lo, hi)),
            _ => None,
        };
    }
    let src_neg = src_signed && is_negative_signed(src, src_bits);
    match policy {
        1 => {
            let span = hi.abs_diff(lo).checked_add(1)?;
            let (_, mag) = abs_magnitude(src, src_bits, src_signed);
            // Compute `src mod span` in `[0, span)`.
            let mag_mod = limbs_rem_u128_unsigned(&mag, span)?;
            let src_mod = if src_neg && mag_mod != 0 {
                span - mag_mod
            } else {
                mag_mod
            };
            // Compute `lo mod span` in `[0, span)`.
            let lo_mod = if lo >= 0 {
                lo.cast_unsigned() % span
            } else {
                let d = lo.unsigned_abs() % span;
                if d == 0 { 0 } else { span - d }
            };
            let offset = if src_mod >= lo_mod {
                src_mod - lo_mod
            } else {
                span - (lo_mod - src_mod)
            };
            #[allow(clippy::cast_possible_wrap)]
            Some(lo.wrapping_add(offset as i128))
        }
        2 => Some(if src_neg { lo } else { hi }),
        _ => None,
    }
}
