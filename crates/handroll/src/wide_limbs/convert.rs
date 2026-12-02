//! Pure fixed-count `[u64]` formatting, parsing, and IEEE-754 binary64 float
//! conversions/comparisons (zero `Magnus` dynamic bignum fallback).

use std::cmp::Ordering;

use super::{
    LimbBuf, abs_magnitude, fits_width, is_zero, limb_count, mask_in_place, negate_in_place,
};
use crate::magnus::Radix;

const DEC_CHUNK_BASE: u128 = 1_000_000_000_000_000_000; // 10^18 < 2^64

/// Bit length of an unsigned limb slice (0 for all zeros).
#[must_use]
pub fn unsigned_bit_len(mag: &[u64]) -> usize {
    for (idx, &word) in mag.iter().enumerate().rev() {
        if word != 0 {
            return idx * 64 + (64 - word.leading_zeros() as usize);
        }
    }
    0
}

/// Format a fixed-width integer (`signed[bits]` or `unsigned[bits]`) in base 10
/// directly from its fixed-count limbs.
#[must_use]
pub fn limbs_format_decimal(limbs: &[u64], bits: u16, signed: bool) -> String {
    let (neg, mut mag) = abs_magnitude(limbs, bits, signed);
    let mut active = mag.len();
    while active > 0 && mag[active - 1] == 0 {
        active -= 1;
    }
    if active == 0 {
        return "0".to_owned();
    }
    let mut chunks: Vec<u64> = Vec::new();
    while active > 0 {
        let mut rem = 0_u128;
        for i in (0..active).rev() {
            let cur = (rem << 64) | u128::from(mag[i]);
            #[allow(clippy::cast_possible_truncation)]
            {
                mag[i] = (cur / DEC_CHUNK_BASE) as u64;
            }
            rem = cur % DEC_CHUNK_BASE;
        }
        #[allow(clippy::cast_possible_truncation)]
        chunks.push(rem as u64);
        while active > 0 && mag[active - 1] == 0 {
            active -= 1;
        }
    }
    let mut out = String::with_capacity(chunks.len() * 18 + usize::from(neg));
    if neg {
        out.push('-');
    }
    if let Some(&most_sig) = chunks.last() {
        out.push_str(&most_sig.to_string());
        for &chunk in chunks[..chunks.len() - 1].iter().rev() {
            let chunk_str = format!("{chunk:018}");
            out.push_str(&chunk_str);
        }
    }
    out
}

/// Format a fixed-width integer (`signed[bits]` or `unsigned[bits]`) in `radix`
/// directly from its fixed-count limbs.
#[must_use]
pub fn limbs_format_radix(limbs: &[u64], bits: u16, signed: bool, radix: Radix) -> String {
    let group_bits: usize = match radix {
        Radix::Dec => return limbs_format_decimal(limbs, bits, signed),
        Radix::Bin => 1,
        Radix::Oct => 3,
        Radix::Hex => 4,
    };
    let (neg, mag) = abs_magnitude(limbs, bits, signed);
    let bit_len = unsigned_bit_len(&mag);
    if bit_len == 0 {
        return "0".to_owned();
    }
    let digit_count = bit_len.div_ceil(group_bits);
    let mut out = String::with_capacity(digit_count + usize::from(neg));
    if neg {
        out.push('-');
    }
    for d in (0..digit_count).rev() {
        let bit_pos = d * group_bits;
        let word_idx = bit_pos / 64;
        let bit_in_word = bit_pos % 64;
        let mut val = mag.get(word_idx).copied().unwrap_or(0) >> bit_in_word;
        if bit_in_word + group_bits > 64 {
            let next = mag.get(word_idx + 1).copied().unwrap_or(0);
            val |= next << (64 - bit_in_word);
        }
        #[allow(clippy::cast_possible_truncation)]
        let digit = (val & ((1_u64 << group_bits) - 1)) as u8;
        let ch = match digit {
            0..=9 => (b'0' + digit) as char,
            _ => (b'a' + (digit - 10)) as char,
        };
        out.push(ch);
    }
    out
}

/// Parse text in `radix` into `signed[bits]` or `unsigned[bits]` limbs directly on
/// fixed-count limbs, returning `None` if malformed or out of range.
#[must_use]
pub fn limbs_parse_radix(text: &str, radix: Radix, bits: u16, signed: bool) -> Option<Box<[u64]>> {
    limbs_parse_radix_buf(text, radix, bits, signed).map(LimbBuf::into_boxed_slice)
}

/// Stack-backed parse of `text` in `radix` into `(bits, signed)`, returning `None` if
/// malformed or out of range.
#[must_use]
pub fn limbs_parse_radix_buf(text: &str, radix: Radix, bits: u16, signed: bool) -> Option<LimbBuf> {
    if bits == 0 || (signed && bits < 2) {
        return None;
    }
    let (neg, digits) = match text.as_bytes().first() {
        Some(b'-') => (true, &text.as_bytes()[1..]),
        Some(b'+') => (false, &text.as_bytes()[1..]),
        _ => (false, text.as_bytes()),
    };
    if digits.is_empty() {
        return None;
    }
    let base: u128 = match radix {
        Radix::Bin => 2,
        Radix::Oct => 8,
        Radix::Dec => 10,
        Radix::Hex => 16,
    };
    let count = limb_count(bits);
    let mut mag = LimbBuf::zeroed(count);
    for &byte in digits {
        let digit = match byte {
            b'0'..=b'9' => u128::from(byte - b'0'),
            b'a'..=b'f' => u128::from(byte - b'a' + 10),
            b'A'..=b'F' => u128::from(byte - b'A' + 10),
            _ => return None,
        };
        if digit >= base {
            return None;
        }
        let mut carry = digit;
        for word in mag.iter_mut() {
            let acc = u128::from(*word) * base + carry;
            #[allow(clippy::cast_possible_truncation)]
            {
                *word = acc as u64;
            }
            carry = acc >> 64;
        }
        if carry != 0 {
            return None;
        }
    }
    let mag_bits = unsigned_bit_len(&mag);
    if !signed {
        if neg && mag_bits > 0 {
            return None;
        }
        if mag_bits > usize::from(bits) {
            return None;
        }
        mask_in_place(&mut mag, bits);
        return Some(mag);
    }
    let limit = usize::from(bits - 1);
    if !neg {
        if mag_bits > limit {
            return None;
        }
        mask_in_place(&mut mag, bits);
        return Some(mag);
    }
    // Negative signed value fits iff `mag <= 2^(bits - 1)`:
    // either `mag_bits <= limit`, or `mag == 2^limit` (exact single bit at `bits - 1`).
    if mag_bits > limit + 1 {
        return None;
    }
    if mag_bits == limit + 1 {
        // Check `mag` has ONLY bit `limit` set.
        let top_word = limit / 64;
        let top_bit = 1_u64 << (limit % 64);
        for (i, &w) in mag.iter().enumerate() {
            let expected = if i == top_word { top_bit } else { 0 };
            if w != expected {
                return None;
            }
        }
    }
    negate_in_place(&mut mag);
    mask_in_place(&mut mag, bits);
    Some(mag)
}

/// Parse validated decimal text (optional leading `-`/`+` followed by one or more ASCII
/// digits) into `bits`-wide two's-complement limbs reduced mod `2^bits`, directly on
/// fixed-count limbs (for constant materialization). Returns `None` on empty or malformed
/// input rather than skipping invalid bytes.
#[must_use]
pub fn limbs_parse_decimal_wrapping(text: &str, bits: u16) -> Option<LimbBuf> {
    let count = limb_count(bits);
    let mut out = LimbBuf::zeroed(count);
    let (neg, digits) = match text.as_bytes().first() {
        Some(b'-') => (true, &text.as_bytes()[1..]),
        Some(b'+') => (false, &text.as_bytes()[1..]),
        _ => (false, text.as_bytes()),
    };
    if digits.is_empty() {
        return None;
    }
    for &byte in digits {
        if !byte.is_ascii_digit() {
            return None;
        }
        let mut carry = u128::from(byte - b'0');
        for word in out.iter_mut() {
            let acc = u128::from(*word) * 10 + carry;
            #[allow(clippy::cast_possible_truncation)]
            {
                *word = acc as u64;
            }
            carry = acc >> 64;
        }
    }
    if neg {
        negate_in_place(&mut out);
    }
    mask_in_place(&mut out, bits);
    Some(out)
}

/// Extract the bit at position `bit` (`0`-indexed) from an unsigned limb slice.
fn read_bit(mag: &[u64], bit: usize) -> u64 {
    let word = mag.get(bit / 64).copied().unwrap_or(0);
    (word >> (bit % 64)) & 1
}

/// Check whether any bit strictly below `below_bit` is nonzero in `mag`.
fn any_bit_below(mag: &[u64], below_bit: usize) -> bool {
    let full_words = below_bit / 64;
    let rem_bits = below_bit % 64;
    for i in 0..full_words {
        if mag.get(i).copied().unwrap_or(0) != 0 {
            return true;
        }
    }
    if rem_bits > 0 {
        let mask = (1_u64 << rem_bits) - 1;
        if (mag.get(full_words).copied().unwrap_or(0) & mask) != 0 {
            return true;
        }
    }
    false
}

/// Convert a fixed-width integer directly to IEEE-754 `f64` using round-to-nearest-even.
#[must_use]
pub fn limbs_to_f64(limbs: &[u64], bits: u16, signed: bool) -> f64 {
    let (neg, mag) = abs_magnitude(limbs, bits, signed);
    let bit_len = unsigned_bit_len(&mag);
    if bit_len == 0 {
        return 0.0;
    }
    let sign_bit = if neg { 1_u64 << 63 } else { 0 };
    if bit_len > 1024 {
        return f64::from_bits(sign_bit | (0x7ff_u64 << 52));
    }
    if bit_len <= 53 {
        #[allow(clippy::cast_precision_loss)]
        let value = mag[0] as f64;
        return if neg { -value } else { value };
    }
    // `bit_len` is in `54..=1024`. Extract top 53 bits (`bit_len - 1` down to `bit_len - 53`).
    let shift = bit_len - 53;
    let lo_word = shift / 64;
    let lo_off = shift % 64;
    let mut sig53 = mag.get(lo_word).copied().unwrap_or(0) >> lo_off;
    if lo_off > 0 && lo_word + 1 < mag.len() {
        sig53 |= mag[lo_word + 1] << (64 - lo_off);
    }
    sig53 &= (1_u64 << 53) - 1;

    let guard = read_bit(&mag, shift - 1);
    let sticky = shift > 1 && any_bit_below(&mag, shift - 1);
    let round_up = guard == 1 && (sticky || (sig53 & 1) == 1);
    let mut rounded = sig53 + u64::from(round_up);
    let mut exp = (bit_len - 1) as u64 + 1023;
    if rounded == (1_u64 << 53) {
        rounded >>= 1;
        exp += 1;
    }
    if exp >= 0x7ff {
        return f64::from_bits(sign_bit | (0x7ff_u64 << 52));
    }
    let frac = rounded & ((1_u64 << 52) - 1);
    f64::from_bits(sign_bit | (exp << 52) | frac)
}

/// Convert a finite integer-valued `f64` directly into `(dst_bits, dst_signed)` limbs,
/// returning `None` if non-finite or out of range.
#[must_use]
pub fn limbs_from_f64(rounded: f64, dst_bits: u16, dst_signed: bool) -> Option<LimbBuf> {
    if !rounded.is_finite() || dst_bits == 0 || (dst_signed && dst_bits < 2) {
        return None;
    }
    let count = limb_count(dst_bits);
    if rounded == 0.0 {
        return Some(LimbBuf::zeroed(count));
    }
    let raw = rounded.to_bits();
    let neg = (raw >> 63) != 0;
    if neg && !dst_signed {
        return None;
    }
    let exp_bits = ((raw >> 52) & 0x7ff) as i32;
    let frac = raw & ((1_u64 << 52) - 1);
    let sig: u64 = (1_u64 << 52) | frac;
    let unbiased_exp = exp_bits - 1023 - 52;

    // Build magnitude into a temporary buffer with 1 extra limb so `fits_width` can
    // check exact signed/unsigned bounds without overflow.
    let mut mag = LimbBuf::try_zeroed(count + 1)?;
    let src_bits: u16;
    if unbiased_exp < 0 {
        let shift = (-unbiased_exp) as u32;
        if shift >= 64 {
            return Some(LimbBuf::zeroed(count));
        }
        mag[0] = sig >> shift;
        src_bits = 64;
    } else {
        let shift = unbiased_exp as usize;
        // Exact bit length of `sig << shift` is `53 + shift`.
        let bit_len = 53 + shift;
        if bit_len > usize::from(dst_bits) {
            return None;
        }
        let word_shift = shift / 64;
        let bit_shift = (shift % 64) as u32;
        if word_shift < mag.len() {
            mag[word_shift] = sig << bit_shift;
        }
        if bit_shift > 0 && word_shift + 1 < mag.len() {
            mag[word_shift + 1] = sig >> (64 - bit_shift);
        }
        src_bits = u16::try_from(bit_len).unwrap_or(dst_bits);
    }

    if !dst_signed {
        if !fits_width(&mag, src_bits, false, dst_bits, false) {
            return None;
        }
        let mut out = LimbBuf::zeroed(count);
        out.copy_from_slice(&mag[..count]);
        mask_in_place(&mut out, dst_bits);
        return Some(out);
    }

    let mag_bits = unsigned_bit_len(&mag);
    let limit = usize::from(dst_bits - 1);
    if !neg {
        if mag_bits > limit {
            return None;
        }
        let mut out = LimbBuf::zeroed(count);
        out.copy_from_slice(&mag[..count]);
        mask_in_place(&mut out, dst_bits);
        return Some(out);
    }
    if mag_bits > limit + 1 {
        return None;
    }
    if mag_bits == limit + 1 {
        let top_word = limit / 64;
        let top_bit = 1_u64 << (limit % 64);
        for (i, &w) in mag.iter().take(count).enumerate() {
            let expected = if i == top_word { top_bit } else { 0 };
            if w != expected {
                return None;
            }
        }
    }
    let mut out = LimbBuf::zeroed(count);
    out.copy_from_slice(&mag[..count]);
    negate_in_place(&mut out);
    mask_in_place(&mut out, dst_bits);
    Some(out)
}

/// Compare a fixed-width integer directly against an IEEE-754 `f64` (`None` for NaN).
#[must_use]
pub fn limbs_cmp_f64(limbs: &[u64], bits: u16, signed: bool, float: f64) -> Option<Ordering> {
    if float.is_nan() {
        return None;
    }
    if float.is_infinite() {
        return Some(if float.is_sign_positive() {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    let (a_neg, a_mag) = abs_magnitude(limbs, bits, signed);
    let a_zero = is_zero(&a_mag, bits);
    if float == 0.0 {
        return Some(if a_zero {
            Ordering::Equal
        } else if a_neg {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    let f_neg = float.is_sign_negative();
    if a_zero {
        return Some(if f_neg {
            Ordering::Greater
        } else {
            Ordering::Less
        });
    }
    if a_neg != f_neg {
        return Some(if a_neg {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }

    // Both nonzero and same sign: compare magnitudes `|a|` vs `|float|`.
    let abs_f = float.abs();
    let trunc_f = abs_f.trunc();
    let frac_nonzero = abs_f > trunc_f;

    let mag_ord = if trunc_f == 0.0 {
        // `0 < |float| < 1` while `|a| >= 1`.
        Ordering::Greater
    } else {
        let raw = trunc_f.to_bits();
        let exp = ((raw >> 52) & 0x7ff) as i32 - 1023;
        let f_bit_len = (exp + 1) as usize;
        let a_bit_len = unsigned_bit_len(&a_mag);
        match a_bit_len.cmp(&f_bit_len) {
            Ordering::Equal => {
                // Compare exact integer bits of `trunc_f` against `a_mag`.
                let frac = raw & ((1_u64 << 52) - 1);
                let sig = (1_u64 << 52) | frac;
                let shift = exp - 52;
                if shift < 0 {
                    let f_val = sig >> (-shift) as u32;
                    a_mag[0].cmp(&f_val)
                } else {
                    let shift_u = shift as usize;
                    let f_word_lo = shift_u / 64;
                    let f_bit_lo = (shift_u % 64) as u32;
                    let f_lo = sig << f_bit_lo;
                    let f_hi = if f_bit_lo > 0 {
                        sig >> (64 - f_bit_lo)
                    } else {
                        0
                    };
                    let max_w = a_mag.len().max(f_word_lo + 2);
                    let mut ord = Ordering::Equal;
                    for i in (0..max_w).rev() {
                        let aw = a_mag.get(i).copied().unwrap_or(0);
                        let fw = if i == f_word_lo {
                            f_lo
                        } else if i == f_word_lo + 1 {
                            f_hi
                        } else {
                            0
                        };
                        ord = aw.cmp(&fw);
                        if ord != Ordering::Equal {
                            break;
                        }
                    }
                    ord
                }
            }
            other => other,
        }
    };

    let final_mag_ord = match mag_ord {
        Ordering::Equal if frac_nonzero => Ordering::Less,
        other => other,
    };
    Some(if a_neg {
        final_mag_ord.reverse()
    } else {
        final_mag_ord
    })
}
