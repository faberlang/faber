//! Multi-limb division, floor remainder, and binary exponentiation over fixed-count `[u64]` limbs.
//!
//! Division uses width-bounded stack scratch, a single-limb `u128` fast path,
//! and Knuth Algorithm D for multi-limb divisors. The compatibility APIs and
//! exponentiation return inline `LimbBuf` values.

use super::arith::try_nonneg_u64;
use super::{
    LimbBuf, MAX_LIMBS, is_negative_signed, is_zero, limb_count, mask_in_place, negate_in_place,
    read_sign_extended,
};

/// Failure reason for integer exponentiation on fixed-count limbs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PowError {
    /// Exponent was negative.
    NegativeExponent,
    /// The exact result does not fit the destination.
    Overflow,
}

// Scratch slices are sized by the caller. The normalization dividend needs one
// additional word even when the numerator occupies the maximum static width.
fn div_rem_into(
    num: &[u64],
    den: &[u64],
    q: &mut [u64],
    r: &mut [u64],
    vn: &mut [u64],
    un: &mut [u64],
) -> Option<(usize, usize)> {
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
        return Some((1, 1));
    }
    if n == 1 {
        let d = u128::from(den[0]);
        let q = &mut q[..u_len];
        let mut rem: u128 = 0;
        for i in (0..u_len).rev() {
            let cur = (rem << 64) | u128::from(num[i]);
            #[allow(clippy::cast_possible_truncation)]
            {
                q[i] = (cur / d) as u64;
            }
            rem = cur % d;
        }
        let r = &mut r[..1];
        #[allow(clippy::cast_possible_truncation)]
        {
            r[0] = rem as u64;
        }
        return Some((u_len, 1));
    }
    if u_len < n {
        let r = &mut r[..u_len];
        r.copy_from_slice(&num[..u_len]);
        return Some((1, u_len));
    }

    // Knuth Algorithm D (TAOCP Vol. 2, §4.3.1), base B = 2^64.
    let m = u_len - n;
    let shift = den[n - 1].leading_zeros();

    let vn = &mut vn[..n];
    let un = &mut un[..u_len + 1];
    un[u_len] = 0;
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
    let q = &mut q[..m + 1];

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
    let r = &mut r[..n];
    if shift == 0 {
        r.copy_from_slice(&un[..n]);
    } else {
        let inv = 64 - shift;
        for i in 0..(n - 1) {
            r[i] = (un[i] >> shift) | (un[i + 1] << inv);
        }
        r[n - 1] = un[n - 1] >> shift;
    }

    Some((m + 1, n))
}

// Monomorphize the scratch frame by the largest required width. The separate
// guard length permits normalization at the maximum static width on stable Rust.
macro_rules! dispatch_division {
    ($count:expr, $function:ident($($arg:expr),* $(,)?)) => {
        match $count {
            0..=1 => $function::<1, 2, _>($($arg),*),
            2 => $function::<2, 3, _>($($arg),*),
            3..=4 => $function::<4, 5, _>($($arg),*),
            5..=8 => $function::<8, 9, _>($($arg),*),
            9..=16 => $function::<16, 17, _>($($arg),*),
            17..=32 => $function::<32, 33, _>($($arg),*),
            33..=64 => $function::<64, 65, _>($($arg),*),
            65..=128 => $function::<128, 129, _>($($arg),*),
            129..=256 => $function::<256, 257, _>($($arg),*),
            257..=512 => $function::<512, 513, _>($($arg),*),
            513..=1024 => $function::<1024, 1025, _>($($arg),*),
            _ => None,
        }
    };
}

/// Unsigned multi-limb division with remainder. Returns `None` for a zero
/// divisor or slices exceeding the static width limit.
#[must_use]
pub fn limbs_div_rem_unsigned(num: &[u64], den: &[u64]) -> Option<(LimbBuf, LimbBuf)> {
    if num.len() >= MAX_LIMBS || den.len() >= MAX_LIMBS {
        return None;
    }
    let count = num.len().max(den.len());
    dispatch_division!(
        count,
        unsigned_division_scratch(num, den, |q, r| {
            Some((LimbBuf::try_from_slice(q)?, LimbBuf::try_from_slice(r)?))
        })
    )
    .flatten()
}

#[inline(never)]
fn unsigned_division_scratch<const N: usize, const G: usize, R>(
    num: &[u64],
    den: &[u64],
    consume: impl FnOnce(&[u64], &[u64]) -> R,
) -> Option<R> {
    let mut q = [0_u64; N];
    let mut r = [0_u64; N];
    let mut vn = [0_u64; N];
    let mut un = [0_u64; G];
    let (ql, rl) = div_rem_into(num, den, &mut q, &mut r, &mut vn, &mut un)?;
    Some(consume(&q[..ql], &r[..rl]))
}

/// Compute a floor quotient or remainder in width-bounded stack scratch and
/// consume the result before the scratch expires. Returns `None` for a zero
/// divisor. The result is reduced to `dst_bits` after exact sign adjustment.
/// The callback receives the low words and whether higher words must be
/// sign-extended. This keeps operand scratch independent of the output width.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn with_floor_division<R>(
    lhs: &[u64],
    lh_bits: u16,
    lh_signed: bool,
    rhs: &[u64],
    rh_bits: u16,
    rh_signed: bool,
    dst_bits: u16,
    remainder: bool,
    consume: impl FnOnce(&[u64], bool) -> R,
) -> Option<R> {
    let count = limb_count(lh_bits).max(limb_count(rh_bits));
    dispatch_division!(
        count,
        floor_division_scratch(
            lhs, lh_bits, lh_signed, rhs, rh_bits, rh_signed, dst_bits, remainder, consume
        )
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn floor_division_scratch<const N: usize, const G: usize, R>(
    lhs: &[u64],
    lh_bits: u16,
    lh_signed: bool,
    rhs: &[u64],
    rh_bits: u16,
    rh_signed: bool,
    dst_bits: u16,
    remainder: bool,
    consume: impl FnOnce(&[u64], bool) -> R,
) -> Option<R> {
    let a_neg = lh_signed && is_negative_signed(lhs, lh_bits);
    let b_neg = rh_signed && is_negative_signed(rhs, rh_bits);
    let mut a = [0_u64; N];
    let mut b = [0_u64; N];
    let a = &mut a[..limb_count(lh_bits)];
    let b = &mut b[..limb_count(rh_bits)];
    super::extend_into(lhs, lh_bits, lh_signed, a);
    super::extend_into(rhs, rh_bits, rh_signed, b);
    if a_neg {
        negate_in_place(a);
    }
    if b_neg {
        negate_in_place(b);
    }
    mask_in_place(a, lh_bits);
    mask_in_place(b, rh_bits);

    let mut q = [0_u64; N];
    let mut r = [0_u64; N];
    let mut vn = [0_u64; N];
    let mut un = [0_u64; G];
    let (ql, rl) = div_rem_into(a, b, &mut q, &mut r, &mut vn, &mut un)?;
    let r_nonzero = r[..rl].iter().any(|&word| word != 0);
    let negative = if remainder {
        b_neg && r_nonzero
    } else {
        a_neg != b_neg && (r_nonzero || q[..ql].iter().any(|&word| word != 0))
    };
    let count = limb_count(dst_bits).min(N);
    let mut out = [0_u64; N];
    let out = &mut out[..count];
    if remainder {
        if r_nonzero {
            if a_neg != b_neg {
                let mut borrow = false;
                for (i, slot) in out.iter_mut().enumerate() {
                    let bw = b.get(i).copied().unwrap_or(0);
                    let rw = r.get(i).copied().unwrap_or(0);
                    let (d1, b1) = bw.overflowing_sub(rw);
                    let (d2, b2) = d1.overflowing_sub(u64::from(borrow));
                    *slot = d2;
                    borrow = b1 || b2;
                }
            } else {
                let len = count.min(rl);
                out[..len].copy_from_slice(&r[..len]);
            }
            if b_neg {
                negate_in_place(out);
            }
        }
    } else {
        let len = count.min(ql);
        out[..len].copy_from_slice(&q[..len]);
        if a_neg != b_neg {
            if r_nonzero {
                let mut carry = true;
                for word in out.iter_mut() {
                    let (sum, next) = word.overflowing_add(u64::from(carry));
                    *word = sum;
                    carry = next;
                }
            }
            negate_in_place(out);
        }
    }
    mask_in_place(out, dst_bits);
    Some(consume(out, negative))
}

// Materialize the compatibility API's full-width inline result.
pub(super) fn division_result(words: &[u64], negative: bool, bits: u16) -> Option<LimbBuf> {
    let mut out = LimbBuf::try_filled(limb_count(bits), if negative { u64::MAX } else { 0 })?;
    out[..words.len()].copy_from_slice(words);
    mask_in_place(&mut out, bits);
    Some(out)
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
    with_floor_division(
        lhs,
        lh_bits,
        lh_signed,
        rhs,
        rh_bits,
        rh_signed,
        dst_bits,
        false,
        |out, negative| division_result(out, negative, dst_bits),
    )
    .flatten()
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
    with_floor_division(
        lhs,
        lh_bits,
        lh_signed,
        rhs,
        rh_bits,
        rh_signed,
        dst_bits,
        true,
        |out, negative| division_result(out, negative, dst_bits),
    )
    .flatten()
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
    let words = limb_count(lh_bits).max(limb_count(dst_bits));
    macro_rules! run {
        ($words:literal) => {{
            let mut out = LimbBuf::zeroed(limb_count(dst_bits));
            limbs_int_pow_into::<$words>(
                lhs, lh_bits, lh_signed, rhs, rh_bits, rh_signed, dst_bits, dst_signed, &mut out,
            )?;
            Ok(out)
        }};
    }
    match words {
        0..=4 => run!(4),
        5..=8 => run!(8),
        9..=16 => run!(16),
        17..=32 => run!(32),
        33..=64 => run!(64),
        65..=128 => run!(128),
        129..=256 => run!(256),
        257..=512 => run!(512),
        _ => run!(1024),
    }
}

/// Compute an exact power into the destination using bounded reusable scratch.
/// `WORDS` must cover both the base and destination widths.
#[inline(never)]
pub fn limbs_int_pow_into<const WORDS: usize>(
    lhs: &[u64],
    lh_bits: u16,
    lh_signed: bool,
    rhs: &[u64],
    rh_bits: u16,
    rh_signed: bool,
    dst_bits: u16,
    dst_signed: bool,
    out: &mut [u64],
) -> Result<(), PowError> {
    if rh_signed && is_negative_signed(rhs, rh_bits) {
        return Err(PowError::NegativeExponent);
    }
    let count = limb_count(dst_bits);
    let base_count = limb_count(lh_bits);
    assert_eq!(out.len(), count);
    assert!(WORDS >= count.max(base_count));
    out.fill(0);
    if let Some(first) = out.first_mut() {
        *first = 1;
    }
    let a_neg = lh_signed && is_negative_signed(lhs, lh_bits);
    let negative = a_neg && (read_sign_extended(rhs, rh_bits, rh_signed, 0) & 1) != 0;
    let mut base_storage = [0_u64; WORDS];
    let magnitude = &mut base_storage[..base_count];
    super::extend_into(lhs, lh_bits, lh_signed, magnitude);
    if a_neg {
        negate_in_place(magnitude);
    }
    mask_in_place(magnitude, lh_bits);
    let unit = magnitude.first().copied() == Some(1) && magnitude.iter().skip(1).all(|&w| w == 0);
    if !is_zero(rhs, rh_bits) && !unit {
        if is_zero(lhs, lh_bits) {
            out.fill(0);
        } else {
            let mut e = try_nonneg_u64(rhs, rh_bits, rh_signed).ok_or(PowError::Overflow)?;
            if e > u64::from(dst_bits) || magnitude.iter().skip(count).any(|&w| w != 0) {
                return Err(PowError::Overflow);
            }
            // The magnitude has been checked before narrowing to the destination.
            if base_count < count {
                base_storage[base_count..count].fill(0);
            }
            let base = &mut base_storage[..count];
            let mut temp_storage = [0_u64; WORDS];
            let temp = &mut temp_storage[..count];
            while e > 0 {
                if e & 1 != 0 {
                    checked_pow_mul_into(out, base, dst_bits, temp)?;
                    out.copy_from_slice(temp);
                }
                e >>= 1;
                if e > 0 {
                    checked_pow_mul_into(base, base, dst_bits, temp)?;
                    base.copy_from_slice(temp);
                }
            }
        }
    }
    if negative && !dst_signed && !is_zero(rhs, rh_bits) {
        return Err(PowError::Overflow);
    }
    if dst_bits == 0 {
        return Err(PowError::Overflow);
    }
    let sign_index = usize::from(dst_bits - 1);
    let sign_set = out[sign_index / 64] & (1_u64 << (sign_index % 64)) != 0;
    if dst_signed
        && sign_set
        && (!negative
            || out.iter().enumerate().any(|(i, &w)| {
                w != if i == sign_index / 64 {
                    1_u64 << (sign_index % 64)
                } else {
                    0
                }
            }))
    {
        return Err(PowError::Overflow);
    }
    if negative && !is_zero(rhs, rh_bits) {
        negate_in_place(out);
    }
    mask_in_place(out, dst_bits);
    Ok(())
}

fn checked_pow_mul_into(a: &[u64], b: &[u64], bits: u16, out: &mut [u64]) -> Result<(), PowError> {
    let n = limb_count(bits);
    assert_eq!(out.len(), n);
    out.fill(0);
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
            #[allow(clippy::cast_possible_truncation)]
            {
                out[i + j] = v as u64;
            }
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
    Ok(())
}
