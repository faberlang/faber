//! Shortest round-trip decimal formatting with ties-to-even for recoverable
//! float-store error messages.
//!
//! Matches Go's `strconv.FormatFloat(v, 'g', -1, bits)` (with `+Inf`/`-Inf`
//! spelled `inf`/`-inf`) for both `f32` (`narrow = true`) and `f64`
//! (`narrow = false`).

use std::cmp::Ordering;

/// Format a recoverable float-store failure value in Go `'g'` shortest form:
/// f32-shortest when `narrow` is true, else f64-shortest; switches to exponent
/// form when the shortest-decimal exponent is `< -4` or `>= 6`, and spells
/// infinities `inf`/`-inf`.
pub fn format_float_store_g(value: f64, narrow: bool) -> String {
    if narrow {
        // Intentional f64 -> f32 narrow: matches Go `v := float32(raw); FormatFloat(float64(v), 'g', -1, 32)`.
        #[allow(clippy::cast_possible_truncation)]
        let value32 = value as f32;
        if value32.is_nan() {
            return "NaN".into();
        }
        if value32.is_infinite() {
            return if value32.is_sign_negative() {
                "-inf".into()
            } else {
                "inf".into()
            };
        }
        let sign = if value32.is_sign_negative() { "-" } else { "" };
        if value32 == 0.0 {
            return format!("{sign}0");
        }
        let (digits, exp) = shortest_decimal_f32(value32.abs());
        format_g(sign, &digits, exp)
    } else {
        if value.is_nan() {
            return "NaN".into();
        }
        if value.is_infinite() {
            return if value.is_sign_negative() {
                "-inf".into()
            } else {
                "inf".into()
            };
        }
        let sign = if value.is_sign_negative() { "-" } else { "" };
        if value == 0.0 {
            return format!("{sign}0");
        }
        let (digits, exp) = shortest_decimal_f64(value.abs());
        format_g(sign, &digits, exp)
    }
}

/// Shortest round-trip ASCII digits and base-10 exponent for a positive finite `f32`.
fn shortest_decimal_f32(value: f32) -> (Vec<u8>, i32) {
    debug_assert!(value.is_finite() && value > 0.0);
    let bits = value.to_bits();
    let raw_exp = i32::try_from((bits >> 23) & 0xff).unwrap_or(0);
    let frac = u64::from(bits & 0x007f_ffff);
    let (mantissa, exp2, lower_boundary_is_closer) = if raw_exp == 0 {
        (frac, -149, false)
    } else {
        (
            (1_u64 << 23) | frac,
            raw_exp - 127 - 23,
            frac == 0 && raw_exp > 1,
        )
    };
    dragon4_shortest(mantissa, exp2, lower_boundary_is_closer)
}

/// Shortest round-trip ASCII digits and base-10 exponent for a positive finite `f64`.
fn shortest_decimal_f64(value: f64) -> (Vec<u8>, i32) {
    debug_assert!(value.is_finite() && value > 0.0);
    let bits = value.to_bits();
    let raw_exp = i32::try_from((bits >> 52) & 0x7ff).unwrap_or(0);
    let frac = bits & 0x000f_ffff_ffff_ffff;
    let (mantissa, exp2, lower_boundary_is_closer) = if raw_exp == 0 {
        (frac, -1074, false)
    } else {
        (
            (1_u64 << 52) | frac,
            raw_exp - 1023 - 52,
            frac == 0 && raw_exp > 1,
        )
    };
    dragon4_shortest(mantissa, exp2, lower_boundary_is_closer)
}

/// Burger-Dybvig Dragon4 shortest round-trip decimal digits with ties to even.
///
/// Returns `(digits, exp)` where `digits` are non-empty ASCII bytes `'0'..='9'`
/// without leading or trailing `'0'`, representing `d[0].d[1]... * 10^exp`.
fn dragon4_shortest(mantissa: u64, exp2: i32, lower_boundary_is_closer: bool) -> (Vec<u8>, i32) {
    let accept_bounds = (mantissa & 1) == 0;
    let (value_num, margin_minus_num, margin_plus_num, shift2) = if lower_boundary_is_closer {
        (mantissa * 4, 1_u64, 2_u64, exp2 - 2)
    } else {
        (mantissa * 2, 1_u64, 1_u64, exp2 - 1)
    };

    // Estimate exp10 such that 10^(exp10 - 1) <= v+ < 10^exp10 (or strict on lower
    // bound when !accept_bounds). 78_913 / 2^18 approximates log10(2) within 1e-6.
    let bit_len = i32::try_from(64 - (value_num + margin_plus_num).leading_zeros()).unwrap_or(0);
    let scaled_log = i64::from(shift2 + bit_len - 1) * 78_913;
    let mut exp10 = i32::try_from(scaled_log.div_euclid(1 << 18)).unwrap_or(0) + 1;

    let rem_pow2 = usize::try_from((shift2 - exp10).max(0)).unwrap_or(0);
    let scale_pow2 = usize::try_from((exp10 - shift2).max(0)).unwrap_or(0);
    let rem_pow5 = u32::try_from((-exp10).max(0)).unwrap_or(0);
    let scale_pow5 = u32::try_from(exp10.max(0)).unwrap_or(0);

    let mut rem = BigUint::from_u64(value_num);
    rem.mul_pow5(rem_pow5);
    rem.shl_bits(rem_pow2);

    let mut margin_minus = BigUint::from_u64(margin_minus_num);
    margin_minus.mul_pow5(rem_pow5);
    margin_minus.shl_bits(rem_pow2);

    let mut margin_plus = BigUint::from_u64(margin_plus_num);
    margin_plus.mul_pow5(rem_pow5);
    margin_plus.shl_bits(rem_pow2);

    let mut scale = BigUint::from_u64(1);
    scale.mul_pow5(scale_pow5);
    scale.shl_bits(scale_pow2);

    // Adjust exp10 so that upper = v+ / 10^exp10 satisfies:
    // - accept_bounds:  1/10 <= upper < 1
    // - !accept_bounds: 1/10 <  upper <= 1
    let mut upper = rem.add(&margin_plus);
    while match upper.cmp(&scale) {
        Ordering::Greater => true,
        Ordering::Equal => accept_bounds,
        Ordering::Less => false,
    } {
        scale.mul_small(10);
        exp10 += 1;
    }
    loop {
        let mut upper10 = upper.clone();
        upper10.mul_small(10);
        let too_high = match upper10.cmp(&scale) {
            Ordering::Less => true,
            Ordering::Equal => !accept_bounds,
            Ordering::Greater => false,
        };
        if !too_high {
            break;
        }
        rem.mul_small(10);
        margin_minus.mul_small(10);
        margin_plus.mul_small(10);
        upper = upper10;
        exp10 -= 1;
    }

    let first_exp = exp10 - 1;
    let mut digits = Vec::with_capacity(20);
    loop {
        rem.mul_small(10);
        margin_minus.mul_small(10);
        margin_plus.mul_small(10);

        let mut digit: u8 = 0;
        while rem.cmp(&scale) != Ordering::Less {
            rem.sub_assign(&scale);
            digit += 1;
        }

        let in_low = if accept_bounds {
            rem.cmp(&margin_minus) != Ordering::Greater
        } else {
            rem.cmp(&margin_minus) == Ordering::Less
        };
        let rem_plus_margin = rem.add(&margin_plus);
        let in_high = if accept_bounds {
            rem_plus_margin.cmp(&scale) != Ordering::Less
        } else {
            rem_plus_margin.cmp(&scale) == Ordering::Greater
        };

        match (in_low, in_high) {
            (false, false) => digits.push(b'0' + digit),
            (true, false) => {
                digits.push(b'0' + digit);
                break;
            }
            (false, true) => {
                digits.push(b'0' + digit + 1);
                break;
            }
            (true, true) => {
                let mut twice_rem = rem;
                twice_rem.shl_bits(1);
                let chosen = match twice_rem.cmp(&scale) {
                    Ordering::Less => digit,
                    Ordering::Greater => digit + 1,
                    Ordering::Equal => {
                        if digit.is_multiple_of(2) {
                            digit
                        } else {
                            digit + 1
                        }
                    }
                };
                digits.push(b'0' + chosen);
                break;
            }
        }
    }

    (digits, first_exp)
}

/// Render `(sign, digits, exp)` in Go `'g'` shortest notation (`exp < -4 || exp >= 6`
/// uses scientific notation with a signed at-least-two-digit exponent).
fn format_g(sign: &str, digits: &[u8], exp: i32) -> String {
    debug_assert!(!digits.is_empty());
    let mut out = String::with_capacity(digits.len() + 10);
    out.push_str(sign);
    if !(-4..6).contains(&exp) {
        out.push(char::from(digits[0]));
        if digits.len() > 1 {
            out.push('.');
            for &byte in &digits[1..] {
                out.push(char::from(byte));
            }
        }
        out.push_str(&format!("e{exp:+03}"));
    } else if exp < 0 {
        out.push_str("0.");
        let zeros = usize::try_from(-exp - 1).unwrap_or(0);
        for _ in 0..zeros {
            out.push('0');
        }
        for &byte in digits {
            out.push(char::from(byte));
        }
    } else {
        let int_digits = usize::try_from(exp + 1).unwrap_or(0);
        if int_digits >= digits.len() {
            for &byte in digits {
                out.push(char::from(byte));
            }
            for _ in 0..(int_digits - digits.len()) {
                out.push('0');
            }
        } else {
            for &byte in &digits[..int_digits] {
                out.push(char::from(byte));
            }
            out.push('.');
            for &byte in &digits[int_digits..] {
                out.push(char::from(byte));
            }
        }
    }
    out
}

/// Minimal little-endian base-`2^64` unsigned integer for exact Dragon4 scaling.
#[derive(Clone, Eq, PartialEq)]
struct BigUint {
    limbs: Vec<u64>,
}

impl BigUint {
    fn from_u64(value: u64) -> Self {
        if value == 0 {
            Self { limbs: Vec::new() }
        } else {
            Self { limbs: vec![value] }
        }
    }

    fn trim(&mut self) {
        while self.limbs.last() == Some(&0) {
            self.limbs.pop();
        }
    }

    fn cmp(&self, other: &Self) -> Ordering {
        self.limbs
            .len()
            .cmp(&other.limbs.len())
            .then_with(|| self.limbs.iter().rev().cmp(other.limbs.iter().rev()))
    }

    fn shl_bits(&mut self, bits: usize) {
        if bits == 0 || self.limbs.is_empty() {
            return;
        }
        let word_shift = bits / 64;
        let bit_shift = bits % 64;
        if bit_shift != 0 {
            let mut carry = 0_u64;
            for limb in &mut self.limbs {
                let next_carry = *limb >> (64 - bit_shift);
                *limb = (*limb << bit_shift) | carry;
                carry = next_carry;
            }
            if carry != 0 {
                self.limbs.push(carry);
            }
        }
        if word_shift != 0 {
            self.limbs.splice(0..0, std::iter::repeat_n(0, word_shift));
        }
    }

    fn mul_small(&mut self, factor: u64) {
        if factor == 0 {
            self.limbs.clear();
            return;
        }
        if factor == 1 || self.limbs.is_empty() {
            return;
        }
        let factor_wide = u128::from(factor);
        let mut carry = 0_u128;
        for limb in &mut self.limbs {
            let product = u128::from(*limb) * factor_wide + carry;
            #[allow(clippy::cast_possible_truncation)]
            {
                *limb = product as u64;
            }
            carry = product >> 64;
        }
        if carry != 0 {
            #[allow(clippy::cast_possible_truncation)]
            self.limbs.push(carry as u64);
        }
    }

    fn mul_pow5(&mut self, mut exp: u32) {
        const POW5_27: u64 = 7_450_580_596_923_828_125;
        while exp >= 27 {
            self.mul_small(POW5_27);
            exp -= 27;
        }
        if exp > 0 {
            self.mul_small(5_u64.pow(exp));
        }
    }

    fn add(&self, other: &Self) -> Self {
        let len = self.limbs.len().max(other.limbs.len());
        let mut out = Vec::with_capacity(len + 1);
        let mut carry = false;
        for idx in 0..len {
            let lhs = self.limbs.get(idx).copied().unwrap_or(0);
            let rhs = other.limbs.get(idx).copied().unwrap_or(0);
            let (sum1, carry1) = lhs.overflowing_add(rhs);
            let (sum2, carry2) = sum1.overflowing_add(u64::from(carry));
            out.push(sum2);
            carry = carry1 || carry2;
        }
        if carry {
            out.push(1);
        }
        Self { limbs: out }
    }

    fn sub_assign(&mut self, other: &Self) {
        let mut borrow = false;
        for idx in 0..self.limbs.len() {
            let rhs = other.limbs.get(idx).copied().unwrap_or(0);
            let (diff1, borrow1) = self.limbs[idx].overflowing_sub(rhs);
            let (diff2, borrow2) = diff1.overflowing_sub(u64::from(borrow));
            self.limbs[idx] = diff2;
            borrow = borrow1 || borrow2;
        }
        debug_assert!(!borrow);
        self.trim();
    }
}
