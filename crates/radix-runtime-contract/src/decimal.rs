//! Pure decimal carrier square-root math shared by compiler and runtime crates.
//!
//! Computes the nearest-integer (equivalently round-half-even) square root of a
//! scaled decimal carrier `carrier * 10^-scale` at the operand's own `scale`,
//! without binary floating-point intermediates. Because `(r + 1/2)^2 = r^2 + r + 1/4`
//! is never an integer, an integer radicand has no exact half-way tie and
//! `remainder > root` decides rounding without overflowing `4 * radicand`.
//!
//! Callers check negativity before calling and fall back to arbitrary-precision
//! `Magnus` math when `carrier * 10^scale` exceeds `u128`.

/// Scale of a stored `d64` carrier (`10^8`).
const D64_STORED_SCALE: u32 = 8;

/// Nearest-integer (and half-even) square root of a nonnegative `u128`.
///
/// Never overflows: `u128::MAX.isqrt() == 2^64 - 1`, so `root + 1 <= 2^64`.
#[must_use]
pub fn sqrt_u128_rounded(value: u128) -> u128 {
    let root = value.isqrt();
    let remainder = value - root * root;
    root + u128::from(remainder > root)
}

/// Nearest-integer square root carrier of `carrier * 10^-scale` at `scale`,
/// returning `None` only when `carrier * 10^scale` exceeds `u128`.
///
/// A zero carrier returns `Some(0)` for any `scale`, even when `10^scale`
/// itself exceeds `u128`.
#[must_use]
pub fn sqrt_scaled_u128(carrier: u128, scale: u32) -> Option<u128> {
    if carrier == 0 {
        return Some(0);
    }
    let factor = 10_u128.checked_pow(scale)?;
    let scaled = carrier.checked_mul(factor)?;
    Some(sqrt_u128_rounded(scaled))
}

/// Square root of a stored `d64` carrier (scale 8), rounded to the nearest
/// carrier unit (ties to even). Returns `None` for negative carriers.
#[must_use]
pub fn sqrt_d64_carrier(carrier: i64) -> Option<i64> {
    let magnitude = u128::try_from(carrier).ok()?;
    let root = sqrt_scaled_u128(magnitude, D64_STORED_SCALE)?;
    i64::try_from(root).ok()
}

#[cfg(test)]
#[path = "decimal_test.rs"]
mod tests;
