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
        let sign_out = if self.signed && negative {
            1_u64 << (self.exp_bits + self.mant_bits)
        } else {
            0
        };
        let max_exp = i128::from(self.max_exp_field());
        let bias = i128::from(self.bias());

        if self.mant_bits == 0 {
            let e_raw = unbiased_exp.saturating_add(bias);
            let frac_52 = sig_53 & ((1_u64 << 52) - 1);
            if e_raw < -1 || e_raw >= max_exp || (e_raw == max_exp - 1 && frac_52 > 0) {
                return self.canonical_nan_bits(negative);
            }
            if e_raw == -1 {
                return sign_out;
            }
            let e_rounded = match frac_52.cmp(&(1_u64 << 51)) {
                Ordering::Less => e_raw,
                Ordering::Greater => e_raw.saturating_add(1),
                Ordering::Equal => {
                    if (e_raw & 1) != 0 {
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
            let drop = 52 - u32::from(self.mant_bits);
            let mut rounded = if drop == 0 {
                sig_53
            } else {
                let half = 1_u64 << (drop - 1);
                let rem = sig_53 & ((1_u64 << drop) - 1);
                let mut q = sig_53 >> drop;
                if rem > half || (rem == half && (q & 1) == 1) {
                    q += 1;
                }
                q
            };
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

        let drop = i128::from(52 - i32::from(self.mant_bits)) + (1 - target_exp);
        if drop >= 54 {
            return sign_out;
        }
        let rounded = if drop == 53 {
            u64::from(sig_53 > (1_u64 << 52))
        } else {
            let shift = u32::try_from(drop).unwrap_or(0);
            let half = 1_u64 << (shift - 1);
            let rem = sig_53 & ((1_u64 << shift) - 1);
            let mut q = sig_53 >> shift;
            if rem > half || (rem == half && (q & 1) == 1) {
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

#[cfg(test)]
#[path = "param_float_test.rs"]
mod tests;
