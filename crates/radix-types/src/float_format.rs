//! Parameterized binary floating-point formats (`float[E, M]` and `float[S, E, M]`).
//!
//! Every admitted format satisfies:
//! - `exp_bits` in `1..=11` (and `exp_bits >= 2` whenever `mant_bits >= 1`);
//! - `mant_bits` in `0..=52`;
//! - total width `u8::from(signed) + exp_bits + mant_bits <= 64`.
//!
//! These bounds guarantee that every finite value of every admitted format fits
//! losslessly in IEEE-754 `f64`, which serves as the host arithmetic carrier.
//!
//! Encoding rules (operator ruling 2026-11-28):
//! - **`mant_bits >= 1`**: uniform IEEE-754 layout with bias `2^(E - 1) - 1`,
//!   `exp == 0` for zero and subnormals, and `exp == 2^E - 1` for infinity
//!   (`mant == 0`) and NaN (`mant != 0`).
//! - **`mant_bits == 0`**: OCP exponent-only layout with bias `2^(E - 1) - 1`,
//!   `e in 0..=2^E - 2` representing `(-1)^s * 2^(e - bias)`, and `e == 2^E - 1`
//!   representing NaN (exact OCP `UE8M0` for `signed = false, E = 8, M = 0`).

use serde::{Deserialize, Serialize};
use std::cmp::Ordering;

/// Parameterized binary floating-point format `(signed, exp_bits, mant_bits)`.
///
/// Always constructible through [`FloatFormat::new`] so invariants hold; the
/// fields remain private to prevent invalid widths from entering `NumericWidth`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct FloatFormat {
    signed: bool,
    exp_bits: u8,
    mant_bits: u8,
}

impl FloatFormat {
    /// IEEE-754 binary16 (`float[5, 10]`).
    pub const F16: Self = Self {
        signed: true,
        exp_bits: 5,
        mant_bits: 10,
    };

    /// BFloat16 (`float[8, 7]`).
    pub const BF16: Self = Self {
        signed: true,
        exp_bits: 8,
        mant_bits: 7,
    };

    /// IEEE-754 binary32 (`float[8, 23]`).
    pub const F32: Self = Self {
        signed: true,
        exp_bits: 8,
        mant_bits: 23,
    };

    /// IEEE-754 binary64 (`float[11, 52]`).
    pub const F64: Self = Self {
        signed: true,
        exp_bits: 11,
        mant_bits: 52,
    };

    /// Maximum admitted exponent bit count (matches `f64`).
    pub const MAX_EXP_BITS: u8 = 11;

    /// Maximum admitted mantissa bit count (matches `f64`).
    pub const MAX_MANT_BITS: u8 = 52;

    /// Maximum total bit width (`sign + exp_bits + mant_bits`).
    pub const MAX_TOTAL_BITS: u8 = 64;

    /// Construct a validated binary floating-point format, or `None` if out of bounds.
    #[must_use]
    pub const fn new(signed: bool, exp_bits: u8, mant_bits: u8) -> Option<Self> {
        if exp_bits < 1 || exp_bits > Self::MAX_EXP_BITS {
            return None;
        }
        if mant_bits > Self::MAX_MANT_BITS {
            return None;
        }
        if mant_bits >= 1 && exp_bits < 2 {
            return None;
        }
        let sign_bits: u8 = if signed { 1 } else { 0 };
        let Some(total) = sign_bits.checked_add(exp_bits) else {
            return None;
        };
        let Some(total) = total.checked_add(mant_bits) else {
            return None;
        };
        if total > Self::MAX_TOTAL_BITS {
            return None;
        }
        Some(Self {
            signed,
            exp_bits,
            mant_bits,
        })
    }

    /// Whether the format carries a sign bit (`S = 1`).
    #[must_use]
    pub const fn is_signed(self) -> bool {
        self.signed
    }

    /// Sign bit count (`0` or `1`).
    #[must_use]
    pub const fn sign_bits(self) -> u8 {
        if self.signed { 1 } else { 0 }
    }

    /// Number of stored exponent bits `E`.
    #[must_use]
    pub const fn exp_bits(self) -> u8 {
        self.exp_bits
    }

    /// Number of stored mantissa (fraction) bits `M`.
    #[must_use]
    pub const fn mant_bits(self) -> u8 {
        self.mant_bits
    }

    /// Total bit width `S + E + M` (`1..=64`).
    #[must_use]
    pub const fn total_bits(self) -> u8 {
        self.sign_bits() + self.exp_bits + self.mant_bits
    }

    /// Whether this is an OCP exponent-only format (`M == 0`).
    #[must_use]
    pub const fn is_exponent_only(self) -> bool {
        self.mant_bits == 0
    }

    /// Significand precision in bits, including the implicit leading 1 (`M + 1`).
    #[must_use]
    pub const fn precision_bits(self) -> u32 {
        (self.mant_bits as u32) + 1
    }

    /// Exponent bias `2^(E - 1) - 1`.
    #[must_use]
    pub const fn bias(self) -> i32 {
        (1_i32 << (self.exp_bits - 1)) - 1
    }

    /// Minimum unbiased normal exponent (`1 - bias` for `M >= 1`, `-bias` for `M == 0`).
    #[must_use]
    pub const fn emin(self) -> i32 {
        if self.mant_bits == 0 {
            -self.bias()
        } else {
            1 - self.bias()
        }
    }

    /// Maximum unbiased finite exponent (`2^(E - 1) - 1 == bias`).
    #[must_use]
    pub const fn emax(self) -> i32 {
        self.bias()
    }

    /// All-ones exponent field (`2^E - 1`), reserved for Inf/NaN (`M >= 1`) or NaN (`M == 0`).
    #[must_use]
    pub const fn max_exp_field(self) -> u64 {
        (1_u64 << self.exp_bits) - 1
    }

    /// Mask for the stored mantissa field (`2^M - 1`; `0` when `M == 0`).
    #[must_use]
    pub const fn mant_mask(self) -> u64 {
        if self.mant_bits == 0 {
            0
        } else {
            (1_u64 << self.mant_bits) - 1
        }
    }

    /// Mask for the low `total_bits` bits of an encoded pattern.
    #[must_use]
    pub const fn bit_mask(self) -> u64 {
        let bits = self.total_bits();
        if bits >= 64 {
            u64::MAX
        } else {
            (1_u64 << bits) - 1
        }
    }

    /// Canonical source spelling using `head` (`"float"` in `en`, `"fractus"` in `la`).
    ///
    /// Built-in aliases (`f16`, `bf16`, `f32`, `f64`) format as their short aliases;
    /// signed non-alias formats spell `<head>[E, M]`; unsigned formats spell `<head>[0, E, M]`.
    #[must_use]
    pub fn format_spelling(self, head: &str) -> String {
        if self == Self::F16 {
            return "f16".to_owned();
        }
        if self == Self::BF16 {
            return "bf16".to_owned();
        }
        if self == Self::F32 {
            return "f32".to_owned();
        }
        if self == Self::F64 {
            return "f64".to_owned();
        }
        if self.signed {
            format!("{head}[{}, {}]", self.exp_bits, self.mant_bits)
        } else {
            format!("{head}[0, {}, {}]", self.exp_bits, self.mant_bits)
        }
    }

    /// Canonical quiet NaN bit pattern for this format.
    #[must_use]
    pub const fn canonical_nan_bits(self, negative: bool) -> u64 {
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

    /// Bit pattern for `+∞` or `-∞` when `M >= 1`; `None` for exponent-only (`M == 0`)
    /// or negative infinity on an unsigned format.
    #[must_use]
    pub const fn infinity_bits(self, negative: bool) -> Option<u64> {
        if self.mant_bits == 0 {
            return None;
        }
        if negative && !self.signed {
            return None;
        }
        let sign_bit = if negative {
            1_u64 << (self.exp_bits + self.mant_bits)
        } else {
            0
        };
        Some(sign_bit | (self.max_exp_field() << self.mant_bits))
    }

    /// Bit pattern of the largest finite positive value.
    #[must_use]
    pub const fn max_finite_bits(self) -> u64 {
        ((self.max_exp_field() - 1) << self.mant_bits) | self.mant_mask()
    }

    /// Largest finite representable value.
    #[must_use]
    pub fn max_finite(self) -> f64 {
        self.decode_to_f64(self.max_finite_bits())
    }

    /// Smallest finite representable value (`-max_finite()` if signed, `0.0` if unsigned
    /// with `M >= 1`, `2^-bias` if unsigned with `M == 0`).
    #[must_use]
    pub fn min_finite(self) -> f64 {
        if self.signed {
            -self.max_finite()
        } else if self.mant_bits == 0 {
            pow2_f64(self.emin())
        } else {
            0.0
        }
    }

    /// Smallest strictly positive representable value (smallest subnormal for `M >= 1`,
    /// `2^-bias` for `M == 0`).
    #[must_use]
    pub fn min_positive(self) -> f64 {
        if self.mant_bits == 0 {
            pow2_f64(self.emin())
        } else {
            pow2_f64(self.emin() - i32::from(self.mant_bits))
        }
    }

    /// Smallest positive normal representable value (`2^emin`).
    #[must_use]
    pub fn min_positive_normal(self) -> f64 {
        pow2_f64(self.emin())
    }

    /// Machine epsilon (`2^-M`, the gap between `1.0` and the next larger value).
    #[must_use]
    pub fn epsilon(self) -> f64 {
        pow2_f64(-i32::from(self.mant_bits))
    }

    /// Decode an encoded bit pattern (in the low `total_bits` bits of `raw`) to exact `f64`.
    #[must_use]
    pub fn decode_to_f64(self, raw: u64) -> f64 {
        if self == Self::F64 {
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
                let nan_bits = (sign << 63) | (0x7FF_u64 << 52) | (1_u64 << 51);
                return f64::from_bits(nan_bits);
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
            // Subnormal: value = mant * 2^(1 - bias - M).
            let msb = 63 - mant.leading_zeros();
            let unbiased =
                (1 - self.bias() - i32::from(self.mant_bits)) + i32::try_from(msb).unwrap_or(0);
            if unbiased < -1022 {
                // Only reachable when E == 11 (bias == 1023), where emin matches f64 (-1022).
                let shift = 52 - u32::from(self.mant_bits);
                return f64::from_bits((sign << 63) | (mant << shift));
            }
            let norm_mant = mant & !(1_u64 << msb);
            let f64_mant = norm_mant << (52 - msb);
            let f64_exp = u64::try_from(unbiased + 1023).unwrap_or(0) << 52;
            return f64::from_bits((sign << 63) | f64_exp | f64_mant);
        }

        // Normal: 1 <= exp < max_exp, unbiased >= -1022 so always normal in f64.
        let unbiased = i32::try_from(exp).unwrap_or(0) - self.bias();
        let f64_exp = u64::try_from(unbiased + 1023).unwrap_or(0) << 52;
        let f64_mant = mant << (52 - u32::from(self.mant_bits));
        f64::from_bits((sign << 63) | f64_exp | f64_mant)
    }

    /// Encode `value` into this format's bit pattern (low `total_bits` bits), using
    /// single-step round-to-nearest ties-to-even (bare IEEE/OCP non-trapping rules).
    #[must_use]
    pub fn encode_f64(self, value: f64) -> u64 {
        let bits = value.to_bits();
        if self == Self::F64 {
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
            let (unbiased_exp, sig_53) = decompose_nonzero_finite_f64(f64_exp, f64_mant);
            return self.encode_scaled_significand(negative, i128::from(unbiased_exp), sig_53);
        }

        // M >= 1
        let sign_out = if self.signed && negative {
            1_u64 << (self.exp_bits + self.mant_bits)
        } else {
            0
        };
        if f64_exp == 0x7FF {
            // Must be ±∞ (NaN handled above).
            return sign_out | (self.max_exp_field() << self.mant_bits);
        }
        if f64_exp == 0 && f64_mant == 0 {
            return sign_out;
        }
        let (unbiased_exp, sig_53) = decompose_nonzero_finite_f64(f64_exp, f64_mant);
        self.encode_scaled_significand(negative, i128::from(unbiased_exp), sig_53)
    }

    /// Round `value` once into this format and return the exact widened `f64`.
    #[must_use]
    pub fn round_f64(self, value: f64) -> f64 {
        self.decode_to_f64(self.encode_f64(value))
    }

    /// Whether storing `value` into a `trapping<self>` cell must trap.
    #[must_use]
    pub fn trapping_store_fails(self, value: f64) -> bool {
        if !value.is_finite() {
            return true;
        }
        if !self.signed && value < 0.0 {
            return true;
        }
        if self.mant_bits == 0 && value == 0.0 {
            return true;
        }
        let encoded = self.encode_f64(value);
        let exp = (encoded >> self.mant_bits) & self.max_exp_field();
        exp == self.max_exp_field()
    }

    /// Round `value` for a width-precision float cell before a range policy applies.
    ///
    /// - Signed `M >= 1` (including canonical `f16`/`bf16`/`f32`/`f64`) keeps IEEE `±∞` and `NaN`
    ///   without clamping finite overflow; finite clamping uses [`Self::finite_saturating_round_f64`]
    ///   or ranged `saturating<W, lo … hi>`.
    /// - Unsigned formats (`S == 0`) clamp strictly negative values (and `-∞`), which have no
    ///   non-NaN encoding in the format, to `min_finite()` (`0.0` for `M >= 1`, `2^-bias` for `M == 0`).
    /// - Exponent-only (`M == 0`), which has no zero or infinity encoding, clamps finite/infinite
    ///   overflow to `±max_finite()` and zero/underflow to `±min_positive()` (keeping `NaN` as `NaN`).
    #[must_use]
    pub fn saturating_round_f64(self, value: f64) -> f64 {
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
            let encoded = self.encode_f64(value);
            let exp = (encoded >> self.mant_bits) & self.max_exp_field();
            if exp == self.max_exp_field() {
                let clamped = if value.abs() < self.min_positive() {
                    self.min_positive()
                } else {
                    self.max_finite()
                };
                return if neg { -clamped } else { clamped };
            }
            return self.decode_to_f64(encoded);
        }
        self.round_f64(value)
    }

    /// Round to a finite endpoint on overflow, preserving NaN for the caller to reject.
    ///
    /// This is the unranged `saturating<W, W.min_finite … W.max_finite>` width rounding: signed
    /// `M >= 1` overflow clamps to `±max_finite()`, while unsigned and exponent-only formats keep
    /// their domain clamps from [`Self::saturating_round_f64`]. This helper does not enforce a
    /// store policy; callers must separately trap on NaN.
    #[must_use]
    pub fn finite_saturating_round_f64(self, value: f64) -> f64 {
        let rounded = self.saturating_round_f64(value);
        if rounded.is_infinite() {
            let max = self.max_finite();
            if rounded.is_sign_negative() {
                -max
            } else {
                max
            }
        } else {
            rounded
        }
    }

    /// Compute exact single-rounded `x * 2^k` in this format for any integer exponent `k`.
    ///
    /// Never narrows or wraps `k`: extreme positive or negative exponents saturate cleanly
    /// to overflow or underflow in this format without double rounding.
    #[must_use]
    pub fn ldexp(self, x: f64, k: i128) -> f64 {
        if x.is_nan() {
            return self.round_f64(x);
        }
        let bits = x.to_bits();
        let negative = (bits >> 63) != 0;
        if !self.signed && x < 0.0 {
            return self.decode_to_f64(self.canonical_nan_bits(false));
        }
        if x.is_infinite() || x == 0.0 {
            return self.round_f64(x);
        }
        let f64_exp = ((bits >> 52) & 0x7FF) as u32;
        let f64_mant = bits & ((1_u64 << 52) - 1);
        let (unbiased_exp, sig_53) = decompose_nonzero_finite_f64(f64_exp, f64_mant);
        let scaled_exp = i128::from(unbiased_exp).saturating_add(k);
        let encoded = self.encode_scaled_significand(negative, scaled_exp, sig_53);
        self.decode_to_f64(encoded)
    }

    /// Compute exact single-rounded fused multiply-add `a * b + c` in this format.
    ///
    /// Never expands to a separately rounded multiply followed by an add: `f64` and `f32`
    /// dispatch directly to IEEE 754 `mul_add`, and all other binary float formats (`f16`,
    /// `bf16`, parameterized `float[S, E, M]`) form the exact unrounded sum in 256-bit fixed
    /// point with sticky tracking before performing a single round-to-nearest ties-to-even step.
    #[must_use]
    pub fn fma(self, a: f64, b: f64, c: f64) -> f64 {
        if self == Self::F64 {
            return a.mul_add(b, c);
        }
        if self == Self::F32 {
            #[allow(clippy::cast_possible_truncation)]
            return f64::from((a as f32).mul_add(b as f32, c as f32));
        }
        self.fma_exact(a, b, c)
    }

    /// General single-rounded FMA over any [`FloatFormat`] (`exp_bits <= 11`, `mant_bits <= 52`).
    ///
    /// Exposed to unit tests so the exact 256-bit path can be cross-checked bit-for-bit against
    /// `f32::mul_add` and `f64::mul_add` in addition to narrower formats.
    #[must_use]
    pub(crate) fn fma_exact(self, a: f64, b: f64, c: f64) -> f64 {
        if a.is_nan()
            || b.is_nan()
            || c.is_nan()
            || a.is_infinite()
            || b.is_infinite()
            || c.is_infinite()
            || a == 0.0
            || b == 0.0
        {
            return self.round_f64(a.mul_add(b, c));
        }

        let (neg_a, exp_a, sig_a) = decompose_f64(a);
        let (neg_b, exp_b, sig_b) = decompose_f64(b);
        let prod_neg = neg_a ^ neg_b;
        let prod_128 = u128::from(sig_a) * u128::from(sig_b);
        let prod_lsb_exp = i128::from(exp_a) + i128::from(exp_b) - 104;

        let (res_neg, res_256, base_lsb_exp) = if c == 0.0 {
            (prod_neg, U256::from_u128(prod_128), prod_lsb_exp)
        } else {
            let (neg_c, exp_c, sig_c) = decompose_f64(c);
            let c_lsb_exp = i128::from(exp_c) - 52;
            let prod_msb_offset = 127 - prod_128.leading_zeros();
            let prod_msb_exp = prod_lsb_exp + i128::from(prod_msb_offset);
            let c_msb_exp = i128::from(exp_c);
            let same_sign = prod_neg == neg_c;

            if prod_msb_exp - c_msb_exp > 120 {
                // `prod` dominates `c` by >120 bits (>14 bits below `prod`'s LSB): fold `c` into
                // a single sticky bit below `prod << 2`.
                let shifted = U256::from_u128(prod_128).shl(2);
                let combined = if same_sign {
                    shifted.add_one()
                } else {
                    shifted.sub_one()
                };
                (prod_neg, combined, prod_lsb_exp - 2)
            } else if c_msb_exp - prod_msb_exp > 120 {
                // `c` dominates `prod` by >120 bits: fold `prod` into a sticky bit below `c << 4`.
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
                        Ordering::Equal => return self.round_f64(0.0),
                        Ordering::Greater => (prod_neg, prod_val.sub(c_val), base),
                        Ordering::Less => (neg_c, c_val.sub(prod_val), base),
                    }
                }
            }
        };

        let Some(msb_pos) = res_256.msb_pos() else {
            return self.round_f64(0.0);
        };
        let unbiased_exp = base_lsb_exp + i128::from(msb_pos);
        let (sig_54, sticky) = if msb_pos <= 53 {
            let shifted = res_256.low_u64() << (53 - msb_pos);
            (shifted, false)
        } else {
            let shift = msb_pos - 53;
            let sig = res_256.shr(shift).low_u64();
            let sticky = res_256.low_bits_nonzero(shift);
            (sig, sticky)
        };
        let encoded = self.encode_scaled_significand_sticky(res_neg, unbiased_exp, sig_54, sticky);
        self.decode_to_f64(encoded)
    }

    /// Next strictly smaller representable finite value below `hi` (for half-open `‥hi` ranges).
    ///
    /// Returns `None` when no smaller finite value exists in this format.
    #[must_use]
    pub fn next_below(self, hi: f64) -> Option<f64> {
        if hi.is_nan() {
            return None;
        }
        if hi == f64::INFINITY {
            return Some(self.max_finite());
        }
        if hi == f64::NEG_INFINITY {
            return None;
        }
        if self.mant_bits == 0 {
            if hi <= self.min_finite() {
                return None;
            }
            if hi > self.max_finite() {
                return Some(self.max_finite());
            }
            let sign_shift = u32::from(self.exp_bits);
            if hi == 0.0 {
                return self.signed.then(|| -self.min_positive());
            }
            let bits = hi.abs().to_bits();
            let f64_exp = ((bits >> 52) & 0x7FF) as u32;
            let f64_mant = bits & ((1_u64 << 52) - 1);
            let (unbiased_exp, sig_53) = decompose_nonzero_finite_f64(f64_exp, f64_mant);
            let frac_52 = sig_53 & ((1_u64 << 52) - 1);
            if hi > 0.0 {
                if hi <= self.min_positive() {
                    return self.signed.then(|| -self.min_positive());
                }
                let e_raw = unbiased_exp + self.bias();
                let target = if frac_52 > 0 { e_raw } else { e_raw - 1 };
                return Some(self.decode_to_f64(u64::try_from(target).unwrap_or(0)));
            }
            // hi < 0.0 (signed, with min_finite < hi < 0.0): stepping downward increases magnitude.
            if hi.abs() < self.min_positive() {
                return Some(-self.min_positive());
            }
            let next_e = u64::try_from(unbiased_exp + self.bias() + 1).unwrap_or(0);
            if next_e < self.max_exp_field() {
                return Some(self.decode_to_f64((1_u64 << sign_shift) | next_e));
            }
            return None;
        }

        // M >= 1
        if hi <= self.min_finite() {
            return None;
        }
        if hi > self.max_finite() {
            return Some(self.max_finite());
        }
        let sign_bit = 1_u64 << (self.exp_bits + self.mant_bits);
        if hi == 0.0 {
            // Smallest negative subnormal if signed; unsigned has nothing below 0.0.
            return self.signed.then(|| self.decode_to_f64(sign_bit | 1));
        }
        let encoded = self.encode_f64(hi);
        let decoded = self.decode_to_f64(encoded);
        if decoded < hi {
            return Some(decoded);
        }
        let mag_bits = encoded & (sign_bit - 1);
        if hi > 0.0 {
            Some(self.decode_to_f64(mag_bits - 1))
        } else {
            // Negative (`decoded >= hi`, so `|decoded| <= |hi| < max_finite`):
            // next more-negative value has `mag_bits + 1`.
            let max_mag = self.max_finite_bits();
            if mag_bits < max_mag {
                Some(self.decode_to_f64(sign_bit | (mag_bits + 1)))
            } else {
                None
            }
        }
    }

    /// Whether an exact finite `f64` magnitude rounds to overflow in this format.
    #[must_use]
    pub fn overflows_f64(self, value: f64) -> bool {
        if !value.is_finite() {
            return false;
        }
        if self.mant_bits == 0 {
            return value.abs() > self.max_finite();
        }
        let encoded = self.encode_f64(value.abs());
        let exp = (encoded >> self.mant_bits) & self.max_exp_field();
        exp == self.max_exp_field()
    }

    /// Single-rounding encoder for `(-1)^negative * sig_53 * 2^(unbiased_exp - 52)`,
    /// where `2^52 <= sig_53 < 2^53`.
    fn encode_scaled_significand(self, negative: bool, unbiased_exp: i128, sig_53: u64) -> u64 {
        self.encode_scaled_significand_sticky(negative, unbiased_exp, sig_53 << 1, false)
    }

    /// Single-rounding encoder for `(-1)^negative * (sig_54 + eps) * 2^(unbiased_exp - 53)`,
    /// where `2^53 <= sig_54 < 2^54` and `eps` is in `(0, 1)` iff `sticky` is true.
    fn encode_scaled_significand_sticky(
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
            // Apply the ruled M == 0 domain limits before rounding:
            // underflow strictly below `2^(-bias - 1)` and overflow strictly past `2^emax`
            // both yield NaN; `[2^(-bias - 1), 2^(-bias))` encodes to the minimum power `2^(-bias)`.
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
            let exp_bits = u64::try_from(e_rounded).unwrap_or(0);
            return sign_out | exp_bits;
        }

        // M >= 1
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

        // Subnormal / underflow: target_exp <= 0.
        let drop = i128::from(53 - i32::from(self.mant_bits)) + (1 - target_exp);
        if drop >= 55 {
            return sign_out;
        }
        let rounded = if drop == 54 {
            // Midpoint is 2^53; quotient is 0 (even), so round up only strictly above half.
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
}

/// Decompose a finite non-zero `f64` into `(negative, unbiased_exp, sig_53)`.
fn decompose_f64(value: f64) -> (bool, i32, u64) {
    let bits = value.to_bits();
    let negative = (bits >> 63) != 0;
    let f64_exp = ((bits >> 52) & 0x7FF) as u32;
    let f64_mant = bits & ((1_u64 << 52) - 1);
    let (unbiased_exp, sig_53) = decompose_nonzero_finite_f64(f64_exp, f64_mant);
    (negative, unbiased_exp, sig_53)
}

/// Minimal unsigned 256-bit integer for exact FMA significand alignment.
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

/// Exact power of two `2^exp` in `f64` for `exp in -1074..=1023` (underflows to `0.0`,
/// overflows to `+∞` outside that range).
#[must_use]
pub fn pow2_f64(exp: i32) -> f64 {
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

/// Decompose a finite non-zero `f64` into `(unbiased_exp, sig_53)` with `2^52 <= sig_53 < 2^53`
/// such that `|x| == sig_53 * 2^(unbiased_exp - 52)`.
fn decompose_nonzero_finite_f64(f64_exp: u32, f64_mant: u64) -> (i32, u64) {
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

#[cfg(test)]
#[path = "float_format_test.rs"]
mod tests;
