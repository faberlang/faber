//! Parameterized binary floating-point runtime helpers for CLIF-compiled binaries.
//!
//! Bit-exact mirror of `radix_types::FloatFormat` with zero external crate dependencies.
//! A format descriptor is packed into a single `i32` ABI word:
//! `(signed << 16) | (exp_bits << 8) | mant_bits`.

use std::cmp::Ordering;

#[derive(Clone, Copy)]
struct Fmt {
    signed: bool,
    exp_bits: u8,
    mant_bits: u8,
}

impl Fmt {
    fn unpack(packed: i32) -> Option<Self> {
        let raw = packed.cast_unsigned();
        let signed = ((raw >> 16) & 1) != 0;
        let exp_bits = ((raw >> 8) & 0xFF) as u8;
        let mant_bits = (raw & 0xFF) as u8;
        if !(1..=11).contains(&exp_bits) || mant_bits > 52 {
            return None;
        }
        if mant_bits >= 1 && exp_bits < 2 {
            return None;
        }
        if u8::from(signed) + exp_bits + mant_bits > 64 {
            return None;
        }
        Some(Self {
            signed,
            exp_bits,
            mant_bits,
        })
    }

    const fn total_bits(self) -> u8 {
        (if self.signed { 1 } else { 0 }) + self.exp_bits + self.mant_bits
    }

    const fn bias(self) -> i32 {
        (1_i32 << (self.exp_bits - 1)) - 1
    }

    const fn emin(self) -> i32 {
        if self.mant_bits == 0 {
            -self.bias()
        } else {
            1 - self.bias()
        }
    }

    const fn max_exp_field(self) -> u64 {
        (1_u64 << self.exp_bits) - 1
    }

    const fn mant_mask(self) -> u64 {
        if self.mant_bits == 0 {
            0
        } else {
            (1_u64 << self.mant_bits) - 1
        }
    }

    const fn bit_mask(self) -> u64 {
        let bits = self.total_bits();
        if bits >= 64 {
            u64::MAX
        } else {
            (1_u64 << bits) - 1
        }
    }

    const fn canonical_nan_bits(self, negative: bool) -> u64 {
        let sign_bit = if self.signed && negative {
            1_u64 << (self.exp_bits + self.mant_bits)
        } else {
            0
        };
        let exp_bits = self.max_exp_field() << self.mant_bits;
        let payload = if self.mant_bits == 0 {
            0
        } else {
            1_u64 << (self.mant_bits - 1)
        };
        sign_bit | exp_bits | payload
    }

    fn max_finite(self) -> f64 {
        let bits = ((self.max_exp_field() - 1) << self.mant_bits) | self.mant_mask();
        self.decode(bits)
    }

    fn min_positive(self) -> f64 {
        if self.mant_bits == 0 {
            pow2_f64(self.emin())
        } else {
            pow2_f64(self.emin() - i32::from(self.mant_bits))
        }
    }

    fn min_finite(self) -> f64 {
        if self.signed {
            -self.max_finite()
        } else if self.mant_bits == 0 {
            pow2_f64(self.emin())
        } else {
            0.0
        }
    }

    fn decode(self, raw: u64) -> f64 {
        if self.signed && self.exp_bits == 11 && self.mant_bits == 52 {
            return f64::from_bits(raw);
        }
        let bits = raw & self.bit_mask();
        let sign = if self.signed {
            (bits >> (self.exp_bits + self.mant_bits)) & 1
        } else {
            0
        };
        let exp = (bits >> self.mant_bits) & self.max_exp_field();
        let mant = bits & self.mant_mask();
        let max_exp = self.max_exp_field();

        if self.mant_bits == 0 {
            if exp == max_exp {
                return f64::from_bits((sign << 63) | (0x7FF_u64 << 52) | (1_u64 << 51));
            }
            let unbiased = i32::try_from(exp).unwrap_or(0) - self.bias();
            let mag = pow2_f64(unbiased);
            return f64::from_bits((sign << 63) | mag.to_bits());
        }
        if exp == max_exp {
            if mant == 0 {
                return f64::from_bits((sign << 63) | (0x7FF_u64 << 52));
            }
            let shift = 52 - u32::from(self.mant_bits);
            let f64_mant = mant << shift;
            return f64::from_bits((sign << 63) | (0x7FF_u64 << 52) | f64_mant);
        }
        if exp == 0 {
            if mant == 0 {
                return f64::from_bits(sign << 63);
            }
            let msb = 63 - mant.leading_zeros();
            let unbiased =
                (1 - self.bias() - i32::from(self.mant_bits)) + i32::try_from(msb).unwrap_or(0);
            if unbiased < -1022 {
                let shift = 52 - u32::from(self.mant_bits);
                return f64::from_bits((sign << 63) | (mant << shift));
            }
            let norm_mant = mant & !(1_u64 << msb);
            let f64_mant = norm_mant << (52 - msb);
            let f64_exp = u64::try_from(unbiased + 1023).unwrap_or(0) << 52;
            return f64::from_bits((sign << 63) | f64_exp | f64_mant);
        }
        let unbiased = i32::try_from(exp).unwrap_or(0) - self.bias();
        let f64_exp = u64::try_from(unbiased + 1023).unwrap_or(0) << 52;
        let f64_mant = mant << (52 - u32::from(self.mant_bits));
        f64::from_bits((sign << 63) | f64_exp | f64_mant)
    }

    fn encode(self, value: f64) -> u64 {
        let bits = value.to_bits();
        if self.signed && self.exp_bits == 11 && self.mant_bits == 52 {
            return bits;
        }
        let negative = (bits >> 63) != 0;
        let f64_exp = ((bits >> 52) & 0x7FF) as u32;
        let f64_mant = bits & ((1_u64 << 52) - 1);

        if value.is_nan() {
            if self.mant_bits == 0 {
                return self.canonical_nan_bits(negative);
            }
            let sign_out = if self.signed && negative {
                1_u64 << (self.exp_bits + self.mant_bits)
            } else {
                0
            };
            let shift = 52 - u32::from(self.mant_bits);
            let shifted = f64_mant >> shift;
            let payload = if shifted != 0 {
                shifted
            } else {
                1_u64 << (self.mant_bits - 1)
            };
            return sign_out | (self.max_exp_field() << self.mant_bits) | payload;
        }
        if !self.signed && value < 0.0 {
            return self.canonical_nan_bits(false);
        }
        if self.mant_bits == 0 {
            if value == 0.0 || !value.is_finite() {
                return self.canonical_nan_bits(negative);
            }
            let (unbiased_exp, sig_53) = decompose(f64_exp, f64_mant);
            return self.encode_scaled(negative, i128::from(unbiased_exp), sig_53);
        }
        let sign_out = if self.signed && negative {
            1_u64 << (self.exp_bits + self.mant_bits)
        } else {
            0
        };
        if f64_exp == 0x7FF {
            return sign_out | (self.max_exp_field() << self.mant_bits);
        }
        if f64_exp == 0 && f64_mant == 0 {
            return sign_out;
        }
        let (unbiased_exp, sig_53) = decompose(f64_exp, f64_mant);
        self.encode_scaled(negative, i128::from(unbiased_exp), sig_53)
    }

    fn encode_scaled(self, negative: bool, unbiased_exp: i128, sig_53: u64) -> u64 {
        self.encode_scaled_sticky(negative, unbiased_exp, sig_53 << 1, false)
    }

    fn encode_scaled_sticky(
        self,
        negative: bool,
        unbiased_exp: i128,
        sig_54: u64,
        sticky: bool,
    ) -> u64 {
        if !self.signed && negative {
            return self.canonical_nan_bits(false);
        }
        let sign_out = if self.signed && negative {
            1_u64 << (self.exp_bits + self.mant_bits)
        } else {
            0
        };
        let max_exp = i128::from(self.max_exp_field());
        let bias = i128::from(self.bias());

        if self.mant_bits == 0 {
            let e_raw = unbiased_exp.saturating_add(bias);
            let frac_53 = sig_54 & ((1_u64 << 53) - 1);
            let has_frac = frac_53 > 0 || sticky;
            if e_raw < -1 || e_raw >= max_exp || (e_raw == max_exp - 1 && has_frac) {
                return self.canonical_nan_bits(negative);
            }
            if e_raw == -1 {
                return sign_out;
            }
            let e_rounded = match frac_53.cmp(&(1_u64 << 52)) {
                Ordering::Less => e_raw,
                Ordering::Greater => e_raw.saturating_add(1),
                Ordering::Equal => {
                    if sticky || (e_raw & 1) != 0 {
                        e_raw.saturating_add(1)
                    } else {
                        e_raw
                    }
                }
            };
            return sign_out | u64::try_from(e_rounded).unwrap_or(0);
        }

        let mut target_exp = unbiased_exp.saturating_add(bias);
        if target_exp >= max_exp {
            return sign_out | (self.max_exp_field() << self.mant_bits);
        }
        if target_exp >= 1 {
            let drop = 53 - u32::from(self.mant_bits);
            let half = 1_u64 << (drop - 1);
            let rem = sig_54 & ((1_u64 << drop) - 1);
            let mut rounded = sig_54 >> drop;
            if rem > half || (rem == half && (sticky || (rounded & 1) == 1)) {
                rounded += 1;
            }
            if rounded == (1_u64 << (u32::from(self.mant_bits) + 1)) {
                rounded >>= 1;
                target_exp += 1;
            }
            if target_exp >= max_exp {
                return sign_out | (self.max_exp_field() << self.mant_bits);
            }
            let exp_bits = u64::try_from(target_exp).unwrap_or(0);
            let mant_bits = rounded & self.mant_mask();
            return sign_out | (exp_bits << self.mant_bits) | mant_bits;
        }

        let drop = i128::from(53 - i32::from(self.mant_bits)) + (1 - target_exp);
        if drop >= 55 {
            return sign_out;
        }
        let rounded = if drop == 54 {
            u64::from(sig_54 > (1_u64 << 53) || (sig_54 == (1_u64 << 53) && sticky))
        } else {
            let shift = u32::try_from(drop).unwrap_or(0);
            let half = 1_u64 << (shift - 1);
            let rem = sig_54 & ((1_u64 << shift) - 1);
            let mut q = sig_54 >> shift;
            if rem > half || (rem == half && (sticky || (q & 1) == 1)) {
                q += 1;
            }
            q
        };
        if rounded == (1_u64 << self.mant_bits) {
            return sign_out | (1_u64 << self.mant_bits);
        }
        sign_out | rounded
    }

    fn saturating_round(self, value: f64) -> f64 {
        if value.is_nan() {
            return value;
        }
        if !self.signed && value < 0.0 {
            return self.min_finite();
        }
        if self.mant_bits == 0 {
            let neg = self.signed && value.is_sign_negative();
            if value == 0.0 {
                let min_pos = self.min_positive();
                return if neg { -min_pos } else { min_pos };
            }
            if value.is_infinite() {
                let max_val = self.max_finite();
                return if neg { -max_val } else { max_val };
            }
            let encoded = self.encode(value);
            let exp = (encoded >> self.mant_bits) & self.max_exp_field();
            if exp == self.max_exp_field() {
                let clamped = if value.abs() < self.min_positive() {
                    self.min_positive()
                } else {
                    self.max_finite()
                };
                return if neg { -clamped } else { clamped };
            }
            return self.decode(encoded);
        }
        self.decode(self.encode(value))
    }

    fn ldexp(self, x: f64, k: i128) -> f64 {
        if x.is_nan() {
            return self.decode(self.encode(x));
        }
        let bits = x.to_bits();
        let negative = (bits >> 63) != 0;
        if !self.signed && x < 0.0 {
            return self.decode(self.canonical_nan_bits(false));
        }
        if x.is_infinite() || x == 0.0 {
            return self.decode(self.encode(x));
        }
        let f64_exp = ((bits >> 52) & 0x7FF) as u32;
        let f64_mant = bits & ((1_u64 << 52) - 1);
        let (unbiased_exp, sig_53) = decompose(f64_exp, f64_mant);
        let scaled_exp = i128::from(unbiased_exp).saturating_add(k);
        self.decode(self.encode_scaled(negative, scaled_exp, sig_53))
    }

    fn fma(self, a: f64, b: f64, c: f64) -> f64 {
        if self.signed && self.exp_bits == 11 && self.mant_bits == 52 {
            return a.mul_add(b, c);
        }
        if self.signed && self.exp_bits == 8 && self.mant_bits == 23 {
            #[allow(clippy::cast_possible_truncation)]
            return f64::from((a as f32).mul_add(b as f32, c as f32));
        }
        if a.is_nan()
            || b.is_nan()
            || c.is_nan()
            || a.is_infinite()
            || b.is_infinite()
            || c.is_infinite()
            || a == 0.0
            || b == 0.0
        {
            return self.decode(self.encode(a.mul_add(b, c)));
        }

        let (neg_a, exp_a, sig_a) = decompose_full(a);
        let (neg_b, exp_b, sig_b) = decompose_full(b);
        let prod_neg = neg_a ^ neg_b;
        let prod_128 = u128::from(sig_a) * u128::from(sig_b);
        let prod_lsb_exp = i128::from(exp_a) + i128::from(exp_b) - 104;

        let (res_neg, res_256, base_lsb_exp) = if c == 0.0 {
            (prod_neg, U256::from_u128(prod_128), prod_lsb_exp)
        } else {
            let (neg_c, exp_c, sig_c) = decompose_full(c);
            let c_lsb_exp = i128::from(exp_c) - 52;
            let prod_msb_offset = 127 - prod_128.leading_zeros();
            let prod_msb_exp = prod_lsb_exp + i128::from(prod_msb_offset);
            let c_msb_exp = i128::from(exp_c);
            let same_sign = prod_neg == neg_c;

            if prod_msb_exp - c_msb_exp > 120 {
                let shifted = U256::from_u128(prod_128).shl(2);
                let combined = if same_sign {
                    shifted.add_one()
                } else {
                    shifted.sub_one()
                };
                (prod_neg, combined, prod_lsb_exp - 2)
            } else if c_msb_exp - prod_msb_exp > 120 {
                let shifted = U256::from_u128(u128::from(sig_c)).shl(4);
                let combined = if same_sign {
                    shifted.add_one()
                } else {
                    shifted.sub_one()
                };
                (neg_c, combined, c_lsb_exp - 4)
            } else {
                let base = prod_lsb_exp.min(c_lsb_exp);
                let prod_shift = u32::try_from(prod_lsb_exp - base).unwrap_or(0);
                let c_shift = u32::try_from(c_lsb_exp - base).unwrap_or(0);
                let prod_val = U256::from_u128(prod_128).shl(prod_shift);
                let c_val = U256::from_u128(u128::from(sig_c)).shl(c_shift);
                if same_sign {
                    (prod_neg, prod_val.add(c_val), base)
                } else {
                    match prod_val.cmp(&c_val) {
                        Ordering::Equal => return self.decode(self.encode(0.0)),
                        Ordering::Greater => (prod_neg, prod_val.sub(c_val), base),
                        Ordering::Less => (neg_c, c_val.sub(prod_val), base),
                    }
                }
            }
        };

        let Some(msb_pos) = res_256.msb_pos() else {
            return self.decode(self.encode(0.0));
        };
        let unbiased_exp = base_lsb_exp + i128::from(msb_pos);
        let (sig_54, sticky) = if msb_pos <= 53 {
            (res_256.low_u64() << (53 - msb_pos), false)
        } else {
            let shift = msb_pos - 53;
            (
                res_256.shr(shift).low_u64(),
                res_256.low_bits_nonzero(shift),
            )
        };
        self.decode(self.encode_scaled_sticky(res_neg, unbiased_exp, sig_54, sticky))
    }
}

fn decompose_full(value: f64) -> (bool, i32, u64) {
    let bits = value.to_bits();
    let negative = (bits >> 63) != 0;
    let f64_exp = ((bits >> 52) & 0x7FF) as u32;
    let f64_mant = bits & ((1_u64 << 52) - 1);
    let (unbiased_exp, sig_53) = decompose(f64_exp, f64_mant);
    (negative, unbiased_exp, sig_53)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct U256 {
    hi: u128,
    lo: u128,
}

impl U256 {
    const fn from_u128(lo: u128) -> Self {
        Self { hi: 0, lo }
    }

    const fn low_u64(self) -> u64 {
        #[allow(clippy::cast_possible_truncation)]
        {
            self.lo as u64
        }
    }

    const fn shl(self, shift: u32) -> Self {
        if shift == 0 {
            self
        } else if shift < 128 {
            Self {
                hi: (self.hi << shift) | (self.lo >> (128 - shift)),
                lo: self.lo << shift,
            }
        } else if shift < 256 {
            Self {
                hi: self.lo << (shift - 128),
                lo: 0,
            }
        } else {
            Self { hi: 0, lo: 0 }
        }
    }

    const fn shr(self, shift: u32) -> Self {
        if shift == 0 {
            self
        } else if shift < 128 {
            Self {
                hi: self.hi >> shift,
                lo: (self.lo >> shift) | (self.hi << (128 - shift)),
            }
        } else if shift < 256 {
            Self {
                hi: 0,
                lo: self.hi >> (shift - 128),
            }
        } else {
            Self { hi: 0, lo: 0 }
        }
    }

    const fn low_bits_nonzero(self, bits: u32) -> bool {
        if bits == 0 {
            false
        } else if bits < 128 {
            (self.lo & ((1_u128 << bits) - 1)) != 0
        } else if bits == 128 {
            self.lo != 0
        } else if bits < 256 {
            self.lo != 0 || (self.hi & ((1_u128 << (bits - 128)) - 1)) != 0
        } else {
            self.lo != 0 || self.hi != 0
        }
    }

    const fn msb_pos(self) -> Option<u32> {
        if self.hi != 0 {
            Some(255 - self.hi.leading_zeros())
        } else if self.lo != 0 {
            Some(127 - self.lo.leading_zeros())
        } else {
            None
        }
    }

    const fn add(self, rhs: Self) -> Self {
        let (lo, carry) = self.lo.overflowing_add(rhs.lo);
        Self {
            hi: self.hi.wrapping_add(rhs.hi).wrapping_add(carry as u128),
            lo,
        }
    }

    const fn sub(self, rhs: Self) -> Self {
        let (lo, borrow) = self.lo.overflowing_sub(rhs.lo);
        Self {
            hi: self.hi.wrapping_sub(rhs.hi).wrapping_sub(borrow as u128),
            lo,
        }
    }

    const fn add_one(self) -> Self {
        self.add(Self { hi: 0, lo: 1 })
    }

    const fn sub_one(self) -> Self {
        self.sub(Self { hi: 0, lo: 1 })
    }

    fn cmp(&self, other: &Self) -> Ordering {
        self.hi.cmp(&other.hi).then_with(|| self.lo.cmp(&other.lo))
    }
}

fn pow2_f64(exp: i32) -> f64 {
    if exp > 1023 {
        return f64::INFINITY;
    }
    if exp >= -1022 {
        let biased = u64::try_from(exp + 1023).unwrap_or(0);
        return f64::from_bits(biased << 52);
    }
    if exp >= -1074 {
        let shift = u32::try_from(exp + 1074).unwrap_or(0);
        return f64::from_bits(1_u64 << shift);
    }
    0.0
}

fn decompose(f64_exp: u32, f64_mant: u64) -> (i32, u64) {
    if f64_exp > 0 {
        let unbiased = i32::try_from(f64_exp).unwrap_or(0) - 1023;
        (unbiased, (1_u64 << 52) | f64_mant)
    } else {
        let msb = 63 - f64_mant.leading_zeros();
        let shift = 52 - msb;
        let unbiased = -1022 - i32::try_from(shift).unwrap_or(0);
        (unbiased, f64_mant << shift)
    }
}

pub(crate) fn round(value: f64, packed: i32) -> f64 {
    Fmt::unpack(packed).map_or(value, |fmt| fmt.decode(fmt.encode(value)))
}

pub(crate) fn saturating_round(value: f64, packed: i32) -> f64 {
    Fmt::unpack(packed).map_or(value, |fmt| fmt.saturating_round(value))
}

pub(crate) fn to_bits(value: f64, packed: i32) -> i64 {
    Fmt::unpack(packed).map_or(value.to_bits().cast_signed(), |fmt| {
        fmt.encode(value).cast_signed()
    })
}

pub(crate) fn from_bits(pattern: i64, packed: i32) -> f64 {
    Fmt::unpack(packed).map_or(f64::from_bits(pattern.cast_unsigned()), |fmt| {
        fmt.decode(pattern.cast_unsigned())
    })
}

pub(crate) fn ldexp(value: f64, exp: i64, unsigned_exp: i8, packed: i32) -> f64 {
    let k = if unsigned_exp != 0 {
        i128::from(exp.cast_unsigned())
    } else {
        i128::from(exp)
    };
    Fmt::unpack(packed).map_or(value, |fmt| fmt.ldexp(value, k))
}

pub(crate) fn fma(a: f64, b: f64, c: f64, packed: i32) -> f64 {
    Fmt::unpack(packed).map_or_else(|| a.mul_add(b, c), |fmt| fmt.fma(a, b, c))
}

#[cfg(test)]
#[path = "param_float_test.rs"]
mod tests;
