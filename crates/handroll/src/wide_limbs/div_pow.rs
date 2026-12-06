//! Multi-limb division, floor remainder, and binary exponentiation over fixed-count `[u64]` limbs.
//!
//! All scratch buffers use [`LimbBuf`] (fixed-capacity inline `[u64; MAX_LIMBS]` on the
//! stack across `1..=65535`, with zero heap allocation). Division uses a single-limb
//! `u128` fast path and Knuth Algorithm D for multi-limb divisors.

use super::arith::try_nonneg_u64;
use super::{
    LimbBuf, MAX_LIMBS, abs_magnitude, is_negative_signed, is_zero, limb_count, mask_in_place,
    negate_in_place, read_sign_extended,
};

/// Failure reason for integer exponentiation on fixed-count limbs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowError {
    /// Exponent was negative.
    NegativeExponent,
    /// The exact result does not fit the destination.
    Overflow,
}

/// Unsigned multi-limb division with remainder (`num / den`, `num % den`).
///
/// Returns `None` when `den` is zero or either slice exceeds `MAX_LIMBS - 1` limbs
/// (reserving one guard limb for Knuth normalization). Uses a single-limb `u128` pass
/// when the divisor fits in one `u64` and Knuth Algorithm D for multi-limb divisors.
#[must_use]
pub fn limbs_div_rem_unsigned(num: &[u64], den: &[u64]) -> Option<(LimbBuf, LimbBuf)> {
    if num.len() >= MAX_LIMBS || den.len() >= MAX_LIMBS {
        return None;
    }
    let mut n = den.len();
    while n > 0 && den[n - 1] == 0 {
        n -= 1;
    }
    if n == 0 {
        return None;
    }
    let mut u_len = num.len();
    while u_len > 0 && num[u_len - 1] == 0 {
        u_len -= 1;
    }
    if u_len == 0 {
        return Some((LimbBuf::try_zeroed(1)?, LimbBuf::try_zeroed(1)?));
    }
    if n == 1 {
        let d = u128::from(den[0]);
        let mut q = LimbBuf::try_zeroed(u_len)?;
        let mut rem: u128 = 0;
        for i in (0..u_len).rev() {
            let cur = (rem << 64) | u128::from(num[i]);
            #[allow(clippy::cast_possible_truncation)]
            {
                q[i] = (cur / d) as u64;
            }
            rem = cur % d;
        }
        let mut r = LimbBuf::try_zeroed(1)?;
        #[allow(clippy::cast_possible_truncation)]
        {
            r[0] = rem as u64;
        }
        return Some((q, r));
    }
    if u_len < n {
        let mut r = LimbBuf::try_zeroed(u_len)?;
        r.copy_from_slice(&num[..u_len]);
        return Some((LimbBuf::try_zeroed(1)?, r));
    }

    // Knuth Algorithm D (TAOCP Vol. 2, §4.3.1), base B = 2^64.
    let m = u_len - n;
    let shift = den[n - 1].leading_zeros();

    let mut vn = LimbBuf::try_zeroed(n)?;
    let mut un = LimbBuf::try_zeroed(u_len + 1)?;
    if shift == 0 {
        vn.copy_from_slice(&den[..n]);
        un[..u_len].copy_from_slice(&num[..u_len]);
    } else {
        let inv = 64 - shift;
        for i in (1..n).rev() {
            vn[i] = (den[i] << shift) | (den[i - 1] >> inv);
        }
        vn[0] = den[0] << shift;

        un[u_len] = num[u_len - 1] >> inv;
        for i in (1..u_len).rev() {
            un[i] = (num[i] << shift) | (num[i - 1] >> inv);
        }
        un[0] = num[0] << shift;
    }

    let v1 = u128::from(vn[n - 1]);
    let v0 = u128::from(vn[n - 2]);
    let mut q = LimbBuf::try_zeroed(m + 1)?;

    for j in (0..=m).rev() {
        let u2 = u128::from(un[j + n]);
        let u1 = u128::from(un[j + n - 1]);
        let u0 = u128::from(un[j + n - 2]);

        let (mut qhat, mut rhat) = if u2 >= v1 {
            (u128::from(u64::MAX), u1 + v1)
        } else {
            let dividend = (u2 << 64) | u1;
            (dividend / v1, dividend % v1)
        };
        while rhat < (1_u128 << 64) && qhat * v0 > ((rhat << 64) | u0) {
            qhat -= 1;
            rhat += v1;
        }

        // Multiply and subtract: `un[j..=j+n] -= qhat * vn[0..n]`.
        let mut mul_carry: u128 = 0;
        let mut sub_borrow: u64 = 0;
        for i in 0..n {
            let prod = qhat * u128::from(vn[i]) + mul_carry;
            mul_carry = prod >> 64;
            #[allow(clippy::cast_possible_truncation)]
            let p_lo = prod as u64;
            let (d1, b1) = un[j + i].overflowing_sub(p_lo);
            let (d2, b2) = d1.overflowing_sub(sub_borrow);
            un[j + i] = d2;
            sub_borrow = u64::from(b1) + u64::from(b2);
        }
        #[allow(clippy::cast_possible_truncation)]
        let (d1, b1) = un[j + n].overflowing_sub(mul_carry as u64);
        let (d2, b2) = d1.overflowing_sub(sub_borrow);
        un[j + n] = d2;

        // Add back if `qhat` was one too large.
        if b1 || b2 {
            qhat -= 1;
            let mut add_carry = false;
            for i in 0..n {
                let (s1, c1) = un[j + i].overflowing_add(vn[i]);
                let (s2, c2) = s1.overflowing_add(u64::from(add_carry));
                un[j + i] = s2;
                add_carry = c1 || c2;
            }
            un[j + n] = un[j + n].wrapping_add(u64::from(add_carry));
        }
        #[allow(clippy::cast_possible_truncation)]
        {
            q[j] = qhat as u64;
        }
    }

    // Unnormalize remainder: `r = un[0..n] >> shift`.
    let mut r = LimbBuf::try_zeroed(n)?;
    if shift == 0 {
        r.copy_from_slice(&un[..n]);
    } else {
        let inv = 64 - shift;
        for i in 0..(n - 1) {
            r[i] = (un[i] >> shift) | (un[i + 1] << inv);
        }
        r[n - 1] = un[n - 1] >> shift;
    }

    Some((q, r))
}

/// Floor division directly on fixed-count limbs, returning `None` on zero divisor.
#[must_use]
pub fn limbs_div_floor(
    lhs: &[u64],
    lh_bits: u16,
    lh_signed: bool,
    rhs: &[u64],
    rh_bits: u16,
    rh_signed: bool,
    dst_bits: u16,
) -> Option<LimbBuf> {
    let (a_neg, a_mag) = abs_magnitude(lhs, lh_bits, lh_signed);
    let (b_neg, b_mag) = abs_magnitude(rhs, rh_bits, rh_signed);
    let (q_mag, r_mag) = limbs_div_rem_unsigned(&a_mag, &b_mag)?;
    let count = limb_count(dst_bits);
    let mut out = LimbBuf::zeroed(count);
    let copy_len = count.min(q_mag.len());
    out[..copy_len].copy_from_slice(&q_mag[..copy_len]);

    let signs_differ = a_neg != b_neg;
    let rem_nonzero = r_mag.iter().any(|&w| w != 0);
    if signs_differ {
        if rem_nonzero {
            let mut carry = true;
            for word in out.iter_mut() {
                let (s, c) = word.overflowing_add(u64::from(carry));
                *word = s;
                carry = c;
            }
        }
        negate_in_place(&mut out);
    }
    mask_in_place(&mut out, dst_bits);
    Some(out)
}

/// Floor remainder directly on fixed-count limbs, returning `None` on zero divisor.
#[must_use]
pub fn limbs_rem_floor(
    lhs: &[u64],
    lh_bits: u16,
    lh_signed: bool,
    rhs: &[u64],
    rh_bits: u16,
    rh_signed: bool,
    dst_bits: u16,
) -> Option<LimbBuf> {
    let (a_neg, a_mag) = abs_magnitude(lhs, lh_bits, lh_signed);
    let (b_neg, b_mag) = abs_magnitude(rhs, rh_bits, rh_signed);
    let (_, r_mag) = limbs_div_rem_unsigned(&a_mag, &b_mag)?;
    let count = limb_count(dst_bits);
    let mut out = LimbBuf::zeroed(count);

    let rem_nonzero = r_mag.iter().any(|&w| w != 0);
    if !rem_nonzero {
        return Some(out);
    }
    if a_neg != b_neg {
        // `out = b_mag - r_mag` (exact since `0 < r_mag < b_mag`).
        let mut borrow = false;
        for i in 0..count {
            let bw = b_mag.get(i).copied().unwrap_or(0);
            let rw = r_mag.get(i).copied().unwrap_or(0);
            let (d1, b1) = bw.overflowing_sub(rw);
            let (d2, b2) = d1.overflowing_sub(u64::from(borrow));
            out[i] = d2;
            borrow = b1 || b2;
        }
    } else {
        let copy_len = count.min(r_mag.len());
        out[..copy_len].copy_from_slice(&r_mag[..copy_len]);
    }
    if b_neg {
        negate_in_place(&mut out);
    }
    mask_in_place(&mut out, dst_bits);
    Some(out)
}

/// Compute `mag % divisor` for an arbitrary unsigned limb slice and `u128` divisor.
///
/// Returns `None` when `divisor == 0`. Uses exact streaming modular reduction so slices
/// of any length succeed without temporary limb buffers or silent fallbacks.
#[must_use]
pub fn limbs_rem_u128_unsigned(mag: &[u64], divisor: u128) -> Option<u128> {
    if divisor == 0 {
        return None;
    }
    if divisor <= u128::from(u64::MAX) {
        let mut rem = 0_u128;
        for &word in mag.iter().rev() {
            rem = ((rem << 64) | u128::from(word)) % divisor;
        }
        return Some(rem);
    }
    let mut rem = 0_u128;
    for &word in mag.iter().rev() {
        for bit in (0..64).rev() {
            let carry = (rem >> 127) != 0;
            rem = (rem << 1) | u128::from((word >> bit) & 1);
            if carry || rem >= divisor {
                rem = rem.wrapping_sub(divisor);
            }
        }
    }
    Some(rem)
}

/// Integer exponentiation (`a ^ e`) directly on fixed-count limbs using binary exponentiation.
///
/// Exact for arbitrary-width exponents on bases `0`, `1`, and `-1` (checking parity from
/// limb 0 without truncating the exponent). For `|a| >= 2`, returns `Err(PowError::Overflow)`
/// when the exact result does not fit the destination width and signedness.
pub fn limbs_int_pow(
    lhs: &[u64],
    lh_bits: u16,
    lh_signed: bool,
    rhs: &[u64],
    rh_bits: u16,
    rh_signed: bool,
    dst_bits: u16,
    dst_signed: bool,
) -> Result<LimbBuf, PowError> {
    if rh_signed && is_negative_signed(rhs, rh_bits) {
        return Err(PowError::NegativeExponent);
    }
    let count = limb_count(dst_bits);
    let mut one = LimbBuf::zeroed(count);
    if let Some(first) = one.first_mut() {
        *first = 1;
    }
    let (a_neg, a_mag) = abs_magnitude(lhs, lh_bits, lh_signed);
    let negative = a_neg && (read_sign_extended(rhs, rh_bits, rh_signed, 0) & 1) != 0;
    let unit = a_mag.first().copied() == Some(1) && a_mag.iter().skip(1).all(|&w| w == 0);
    let mut acc = if is_zero(rhs, rh_bits) || unit {
        one.clone()
    } else if is_zero(lhs, lh_bits) {
        LimbBuf::zeroed(count)
    } else {
        let exp = try_nonneg_u64(rhs, rh_bits, rh_signed).ok_or(PowError::Overflow)?;
        if exp > u64::from(dst_bits) {
            return Err(PowError::Overflow);
        }
        let mut base = LimbBuf::zeroed(count);
        for (i, &word) in a_mag.iter().enumerate() {
            if i >= count {
                if word != 0 {
                    return Err(PowError::Overflow);
                }
            } else {
                base[i] = word;
            }
        }
        let mut result = one;
        let mut e = exp;
        while e > 0 {
            if e & 1 != 0 {
                result = checked_pow_mul(&result, &base, dst_bits)?;
            }
            e >>= 1;
            if e > 0 {
                base = checked_pow_mul(&base, &base, dst_bits)?;
            }
        }
        result
    };
    // The sign bit is available only to negative signed results, and then only
    // for the exact minimum. Negative values never fit an unsigned destination.
    if negative && !dst_signed && !is_zero(rhs, rh_bits) {
        return Err(PowError::Overflow);
    }
    if dst_bits == 0 {
        return Err(PowError::Overflow);
    }
    let sign_index = usize::from(dst_bits - 1);
    let sign_set = acc[sign_index / 64] & (1_u64 << (sign_index % 64)) != 0;
    if dst_signed && sign_set {
        if !negative
            || acc.iter().enumerate().any(|(i, &w)| {
                w != if i == sign_index / 64 {
                    1_u64 << (sign_index % 64)
                } else {
                    0
                }
            })
        {
            return Err(PowError::Overflow);
        }
    }
    if negative && !is_zero(rhs, rh_bits) {
        negate_in_place(&mut acc);
    }
    mask_in_place(&mut acc, dst_bits);
    Ok(acc)
}

// Accumulate the full unsigned product: any discarded nonzero term or carry
// proves overflow, including bits above a non-word-aligned destination width.
fn checked_pow_mul(a: &[u64], b: &[u64], bits: u16) -> Result<LimbBuf, PowError> {
    let n = limb_count(bits);
    let mut out = LimbBuf::zeroed(n);
    for (i, &x) in a.iter().enumerate() {
        let mut carry = 0_u128;
        for (j, &y) in b.iter().enumerate() {
            if i + j >= n {
                if (x != 0 && y != 0) || carry != 0 {
                    return Err(PowError::Overflow);
                }
                continue;
            }
            let v = u128::from(x) * u128::from(y) + u128::from(out[i + j]) + carry;
            out[i + j] = v as u64;
            carry = v >> 64;
        }
        if carry != 0 {
            return Err(PowError::Overflow);
        }
    }
    let remainder = bits % 64;
    if remainder != 0 && out[n - 1] >> remainder != 0 {
        return Err(PowError::Overflow);
    }
    Ok(out)
}
