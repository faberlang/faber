//! The reference meaning of `d64` kernel arithmetic ([`crate::ir::DecimalOp`]).
//!
//! A stored `d64` is an `i64` mantissa at scale 10^-8. An expression value is
//! a [`Decimal`]: a 128-bit two's-complement mantissa, the scale it is at and
//! a sticky `bad` flag. This is the host's exact decimal form with a **fixed
//! 128-bit carrier**: a device kernel keeps the carrier bound (operator
//! ruling 2026-11-20), so an operation whose exact result leaves it sets
//! `bad` instead of widening, and a zero divisor sets it too. Nothing
//! faults inside an operation. The `bad` flag is carried to the store (or a
//! comparison, or a conversion to an integer), where a kernel's lowering
//! tests it with [`DecimalOp::IsBad`](crate::ir::DecimalOp::IsBad) and takes
//! its fatal arithmetic fault; the value of a `bad` decimal is unspecified.
//!
//! Arithmetic is exact until the store, as for integers:
//!
//! * `+` and `-` align both sides to the larger scale (exactly) and add;
//! * `*` multiplies the mantissas and adds the scales;
//! * `/` scales the numerator to the larger operand scale and rounds the
//!   quotient half-even there;
//! * every sum, difference, product and quotient is normalized the way the
//!   host normalizes: trailing decimal zeros are stripped while the scale is
//!   above 8, so the scale a later `/` sees is the value's own and not an
//!   artifact of the expression's shape;
//! * [`store`] rounds half-even to scale 8 and sets `bad` for a value outside
//!   `i64`;
//! * [`compare`] aligns to the larger scale and, like the host, lets an
//!   operand too large to align decide by its sign.
//!
//! A decimal is 24 bytes in memory ([`crate::types::DECIMAL128_BYTES`]): the
//! mantissa's low and high words, the scale as a `u32` at byte 16 and the
//! `bad` flag as a `u32` at byte 20 ([`Decimal::to_bytes`]).
//!
//! These functions are the oracle a printer is checked against; the Cranelift
//! printer links them as its runtime.

use crate::ir::CompareOp;
use std::cmp::Ordering;

/// The scale of a stored `d64`.
pub const STORED_SCALE: u32 = 8;

/// The greatest power of ten the 128-bit carrier holds (10^38).
const MAX_POWER: u32 = 38;

/// The rounding mode of a decimal to integer conversion.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
pub enum DecimalRounding {
    /// Toward zero.
    Trunc,
    /// Toward negative infinity.
    Floor,
    /// Toward positive infinity.
    Ceil,
    /// To the nearest integer, ties to even.
    HalfEven,
}

impl DecimalRounding {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Trunc => "trunc",
            Self::Floor => "floor",
            Self::Ceil => "ceil",
            Self::HalfEven => "half_even",
        }
    }

    /// The mode word the device helpers take: 0 trunc, 1 floor, 2 ceil,
    /// 3 half-even.
    pub const fn code(self) -> u32 {
        match self {
            Self::Trunc => 0,
            Self::Floor => 1,
            Self::Ceil => 2,
            Self::HalfEven => 3,
        }
    }

    /// The mode of a helper word, if it names one.
    pub const fn from_code(code: u32) -> Option<Self> {
        Some(match code {
            0 => Self::Trunc,
            1 => Self::Floor,
            2 => Self::Ceil,
            3 => Self::HalfEven,
            _ => return None,
        })
    }
}

/// A decimal expression value: mantissa, scale and the sticky `bad` flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Decimal {
    pub value: i128,
    pub scale: u32,
    pub bad: bool,
}

impl Decimal {
    const fn ok(value: i128, scale: u32) -> Self {
        Self {
            value,
            scale,
            bad: false,
        }
    }

    const fn bad(scale: u32) -> Self {
        Self {
            value: 0,
            scale,
            bad: true,
        }
    }

    /// The 24 bytes of a decimal in memory (little endian).
    pub fn to_bytes(self) -> [u8; 24] {
        let mut bytes = [0u8; 24];
        bytes[..16].copy_from_slice(&self.value.to_le_bytes());
        bytes[16..20].copy_from_slice(&self.scale.to_le_bytes());
        bytes[20..24].copy_from_slice(&u32::from(self.bad).to_le_bytes());
        bytes
    }

    /// A decimal from its 24 bytes.
    pub fn from_bytes(bytes: [u8; 24]) -> Self {
        let word = |at: usize| {
            let mut word = [0u8; 4];
            word.copy_from_slice(&bytes[at..at + 4]);
            u32::from_le_bytes(word)
        };
        let mut value = [0u8; 16];
        value.copy_from_slice(&bytes[..16]);
        Self {
            value: i128::from_le_bytes(value),
            scale: word(16),
            bad: word(20) != 0,
        }
    }
}

fn pow10(k: u32) -> Option<i128> {
    (k <= MAX_POWER).then(|| 10i128.pow(k))
}

/// `a` times 10^`k`, the scale raised by `k`. A factor past the carrier, or a
/// product that leaves it, is `bad`; zero stays zero at any scale. A scale
/// that leaves `u32` is `bad` too.
fn mulk(a: Decimal, k: u32) -> Decimal {
    let Some(scale) = a.scale.checked_add(k) else {
        return Decimal::bad(u32::MAX);
    };
    if a.value == 0 {
        return Decimal { scale, ..a };
    }
    let Some(factor) = pow10(k) else {
        return Decimal {
            scale,
            bad: true,
            ..a
        };
    };
    match a.value.checked_mul(factor) {
        Some(value) => Decimal { value, scale, ..a },
        None => Decimal {
            value: a.value.wrapping_mul(factor),
            scale,
            bad: true,
        },
    }
}

/// Strip trailing decimal zeros while the scale is above 8.
fn normalize(a: Decimal) -> Decimal {
    if a.bad || a.scale <= STORED_SCALE {
        return a;
    }
    if a.value == 0 {
        return Decimal::ok(0, STORED_SCALE);
    }
    let (mut value, mut scale) = (a.value, a.scale);
    while scale > STORED_SCALE && value % 10 == 0 {
        value /= 10;
        scale -= 1;
    }
    Decimal::ok(value, scale)
}

/// A stored `d64` widened to an expression value (scale 8).
pub fn widen(stored: i64) -> Decimal {
    Decimal::ok(i128::from(stored), STORED_SCALE)
}

/// An integer converted to a decimal at scale 8 (`int ↦ d64`).
pub fn from_integer(value: i128) -> Decimal {
    mulk(Decimal::ok(value, 0), STORED_SCALE)
}

fn align(a: Decimal, b: Decimal) -> (Decimal, Decimal, u32) {
    let scale = a.scale.max(b.scale);
    (mulk(a, scale - a.scale), mulk(b, scale - b.scale), scale)
}

pub fn add(a: Decimal, b: Decimal) -> Decimal {
    let (x, y, scale) = align(a, b);
    let bad = a.bad || b.bad || x.bad || y.bad;
    match x.value.checked_add(y.value) {
        Some(value) if !bad => normalize(Decimal::ok(value, scale)),
        _ => Decimal::bad(scale),
    }
}

pub fn sub(a: Decimal, b: Decimal) -> Decimal {
    let (x, y, scale) = align(a, b);
    let bad = a.bad || b.bad || x.bad || y.bad;
    match x.value.checked_sub(y.value) {
        Some(value) if !bad => normalize(Decimal::ok(value, scale)),
        _ => Decimal::bad(scale),
    }
}

pub fn mul(a: Decimal, b: Decimal) -> Decimal {
    let Some(scale) = a.scale.checked_add(b.scale) else {
        return Decimal::bad(u32::MAX);
    };
    match a.value.checked_mul(b.value) {
        Some(value) if !a.bad && !b.bad => normalize(Decimal::ok(value, scale)),
        _ => Decimal::bad(scale),
    }
}

/// The quotient of two magnitudes rounded half-even, as a signed mantissa;
/// `None` when it leaves the carrier.
fn round_half_even(
    negative: bool,
    quotient: u128,
    remainder: u128,
    denominator: u128,
) -> Option<i128> {
    let mut q = quotient;
    if remainder != 0 {
        let rest = denominator - remainder;
        if remainder > rest || (remainder == rest && q & 1 == 1) {
            q += 1;
        }
    }
    if negative {
        (q <= 1u128 << 127).then(|| 0i128.wrapping_sub_unsigned(q))
    } else {
        i128::try_from(q).ok()
    }
}

pub fn div(a: Decimal, b: Decimal) -> Decimal {
    let scale = a.scale.max(b.scale);
    if b.value == 0 {
        return Decimal::bad(scale);
    }
    // The numerator's scale lift; one that leaves `u32` is `bad` in `mulk`.
    let lift = u32::try_from(u64::from(scale) + u64::from(b.scale) - u64::from(a.scale))
        .unwrap_or(u32::MAX);
    let numerator = mulk(a, lift);
    if a.bad || b.bad || numerator.bad {
        return Decimal::bad(scale);
    }
    let (n, d) = (numerator.value.unsigned_abs(), b.value.unsigned_abs());
    let negative = (numerator.value < 0) != (b.value < 0);
    match round_half_even(negative, n / d, n % d, d) {
        Some(value) => normalize(Decimal::ok(value, scale)),
        None => Decimal::bad(scale),
    }
}

/// Square root rounded half-even at the operand's scale. Intermediate squares
/// are held as decimal digits so the radicand need not fit the carrier.
pub fn sqrt(a: Decimal) -> Decimal {
    if a.bad || a.value < 0 {
        return Decimal::bad(a.scale);
    }
    if a.value == 0 {
        return Decimal::ok(0, a.scale);
    }
    // Even the smallest nonzero mantissa produces a root above i128::MAX.
    if a.scale >= 77 {
        return Decimal::bad(a.scale);
    }
    // Little-endian decimal digits; a nonzero result fitting i128 has a
    // radicand of at most 77 digits. Extra digits also represent overflow.
    let mut n = [0u8; 116];
    let mut v = a.value as u128;
    let mut i = a.scale as usize;
    while v != 0 {
        n[i] = (v % 10) as u8;
        v /= 10;
        i += 1;
    }
    fn square(x: u128) -> [u8; 116] {
        let mut digits = [0u8; 39];
        let mut v = x;
        for digit in &mut digits {
            *digit = (v % 10) as u8;
            v /= 10;
        }
        let mut product = [0u32; 116];
        for i in 0..39 {
            for j in 0..39 {
                product[i + j] += u32::from(digits[i]) * u32::from(digits[j]);
            }
        }
        let mut result = [0u8; 116];
        for i in 0..115 {
            product[i + 1] += product[i] / 10;
            result[i] = (product[i] % 10) as u8;
        }
        result[115] = product[115] as u8;
        result
    }
    fn cmp(a: &[u8; 116], b: &[u8; 116]) -> Ordering {
        a.iter().rev().cmp(b.iter().rev())
    }
    let mut lo = 0u128;
    let mut hi = i128::MAX as u128;
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if cmp(&square(mid), &n) != Ordering::Greater {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    // For integral N, sqrt(N) rounds up exactly when N > lo² + lo.
    // There is no exact half-way case because (lo + 1/2)² is fractional.
    let mut threshold = square(lo);
    let mut carry = lo;
    for digit in &mut threshold {
        carry += u128::from(*digit);
        *digit = (carry % 10) as u8;
        carry /= 10;
    }
    if cmp(&n, &threshold) == Ordering::Greater {
        if lo == i128::MAX as u128 {
            return Decimal::bad(a.scale);
        }
        lo += 1;
    }
    Decimal::ok(lo as i128, a.scale)
}

pub fn neg(a: Decimal) -> Decimal {
    Decimal {
        value: a.value.wrapping_neg(),
        bad: a.bad || a.value == i128::MIN,
        ..a
    }
}

/// The order of two decimals, aligned to the larger scale. An operand too
/// large to align decides by its sign. The operands' own `bad` flags are not
/// consulted here: see [`is_bad`].
pub fn compare(a: Decimal, b: Decimal) -> Ordering {
    let scale = a.scale.max(b.scale);
    let x = mulk(Decimal { bad: false, ..a }, scale - a.scale);
    let y = mulk(Decimal { bad: false, ..b }, scale - b.scale);
    if x.bad {
        return if a.value < 0 {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    }
    if y.bad {
        return if b.value < 0 {
            Ordering::Greater
        } else {
            Ordering::Less
        };
    }
    x.value.cmp(&y.value)
}

/// Whether `op` holds between `a` and `b` ([`compare`]).
pub fn holds(op: CompareOp, a: Decimal, b: Decimal) -> bool {
    let order = compare(a, b);
    match op {
        CompareOp::Eq => order == Ordering::Equal,
        CompareOp::Ne => order != Ordering::Equal,
        CompareOp::Lt => order == Ordering::Less,
        CompareOp::Le => order != Ordering::Greater,
        CompareOp::Gt => order == Ordering::Greater,
        CompareOp::Ge => order != Ordering::Less,
    }
}

pub const fn is_bad(a: Decimal) -> bool {
    a.bad
}

/// The value rounded half-even to scale 8, `bad` when it leaves `i64`: what a
/// store into a `d64` cell writes.
pub fn store(a: Decimal) -> Decimal {
    let rounded = if a.scale > STORED_SCALE {
        let k = a.scale - STORED_SCALE;
        match pow10(k) {
            // The mantissa is under 10^39 / 5, so the value is below half a
            // unit of scale 8 and rounds to zero.
            None => Decimal::ok(0, STORED_SCALE),
            Some(den) => {
                let d = den.unsigned_abs();
                let n = a.value.unsigned_abs();
                match round_half_even(a.value < 0, n / d, n % d, d) {
                    Some(value) => Decimal::ok(value, STORED_SCALE),
                    None => Decimal::bad(STORED_SCALE),
                }
            }
        }
    } else if a.scale < STORED_SCALE {
        mulk(a, STORED_SCALE - a.scale)
    } else {
        a
    };
    let fits = i64::try_from(rounded.value).is_ok();
    Decimal {
        bad: a.bad || rounded.bad || !fits,
        ..rounded
    }
}

/// The low 64 bits of the mantissa, as the stored word of a scale-8 decimal.
pub const fn mantissa(a: Decimal) -> u64 {
    a.value as u64
}

/// The decimal rounded to an integer (scale 0), `bad` when the integer does
/// not fit `i64` (`unsigned` false) or `u64` (`unsigned` true).
pub fn to_integer(a: Decimal, mode: DecimalRounding, unsigned: bool) -> Decimal {
    let integer = to_scale_zero(a, mode);
    let fits = if unsigned {
        u64::try_from(integer.value).is_ok()
    } else {
        i64::try_from(integer.value).is_ok()
    };
    Decimal {
        bad: integer.bad || !fits,
        ..integer
    }
}

fn to_scale_zero(a: Decimal, mode: DecimalRounding) -> Decimal {
    if a.scale == 0 {
        return a;
    }
    let Some(den) = pow10(a.scale) else {
        // The mantissa is under 10^39 / 5: the quotient is zero with a
        // remainder exactly when the value is not zero, so only a directed
        // mode moves away from zero.
        let value = match mode {
            DecimalRounding::Floor if a.value < 0 => -1,
            DecimalRounding::Ceil if a.value > 0 => 1,
            _ => 0,
        };
        return Decimal {
            bad: a.bad,
            ..Decimal::ok(value, 0)
        };
    };
    let magnitude = a.value.unsigned_abs();
    let d = den.unsigned_abs();
    let (q, r) = (magnitude / d, magnitude % d);
    let negative = a.value < 0;
    if mode == DecimalRounding::HalfEven {
        return match round_half_even(negative, q, r, d) {
            Some(value) => Decimal {
                bad: a.bad,
                ..Decimal::ok(value, 0)
            },
            None => Decimal::bad(0),
        };
    }
    let Ok(q) = i128::try_from(q) else {
        return Decimal::bad(0);
    };
    let remainder = r != 0;
    let value = match (negative, mode) {
        (true, DecimalRounding::Floor) if remainder => -q - 1,
        (true, _) => -q,
        (false, DecimalRounding::Ceil) if remainder => q + 1,
        (false, _) => q,
    };
    Decimal {
        bad: a.bad,
        ..Decimal::ok(value, 0)
    }
}

#[cfg(test)]
#[path = "decimal_test.rs"]
mod tests;
