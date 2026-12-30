//! Exact nonnegative counts for space metrics and ordinal arithmetic.
//!
//! Values through `u128::MAX` stay inline. Larger values use `Magnus`; every
//! constructor and operation normalizes back to the inline representation when possible.
//! Arithmetic is exact and has no allocation or work budget; callers expanding symbolic
//! expressions must apply their own limits before performing these operations.

use std::fmt;
use std::ops::{Add, Mul};
use std::str::FromStr;

use handroll::Magnus;
use serde::{Deserialize, Deserializer, Serialize, Serializer, de};

/// An exact, concrete, nonnegative count. Symbolic and deferred counts belong in
/// their own carriers; neither is represented by a sentinel value here.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SpaceCount(Repr);

// Variant order is numeric order because Wide always exceeds u128::MAX.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Repr {
    Small(u128),
    Wide(Magnus),
}

impl SpaceCount {
    /// Zero, without allocation.
    pub const ZERO: Self = Self(Repr::Small(0));
    /// One, without allocation.
    pub const ONE: Self = Self(Repr::Small(1));

    /// Construct a count from a nonnegative integer, rejecting negative values.
    #[must_use]
    pub fn from_magnus(value: Magnus) -> Option<Self> {
        if value.is_negative() {
            return None;
        }
        Some(Self::normalize(value))
    }

    fn normalize(value: Magnus) -> Self {
        match value.to_u128() {
            Some(value) => Self(Repr::Small(value)),
            None => Self(Repr::Wide(value)),
        }
    }

    /// Convert to the shared arbitrary-precision integer representation.
    #[must_use]
    pub fn to_magnus(&self) -> Magnus {
        match &self.0 {
            Repr::Small(value) => Magnus::from_u128(*value),
            Repr::Wide(value) => value.clone(),
        }
    }

    /// Return the value if it fits in `u128`.
    #[must_use]
    pub const fn to_u128(&self) -> Option<u128> {
        match &self.0 {
            Repr::Small(value) => Some(*value),
            Repr::Wide(_) => None,
        }
    }

    /// Number of bits needed for the magnitude; zero needs zero bits.
    #[must_use]
    pub fn bit_len(&self) -> u64 {
        match &self.0 {
            Repr::Small(value) => u64::from(u128::BITS - value.leading_zeros()),
            Repr::Wide(value) => value.bit_len(),
        }
    }

    /// Return quotient and remainder, or `None` for a zero divisor.
    #[must_use]
    pub fn div_rem(&self, divisor: &Self) -> Option<(Self, Self)> {
        if let (Repr::Small(a), Repr::Small(b)) = (&self.0, &divisor.0) {
            return Some((Self::from(a.checked_div(*b)?), Self::from(a % b)));
        }
        let (q, r) = self.to_magnus().div_mod_floor(&divisor.to_magnus()).ok()?;
        Some((Self::normalize(q), Self::normalize(r)))
    }

    /// Subtract if the result is nonnegative.
    #[must_use]
    pub fn checked_sub(&self, rhs: &Self) -> Option<Self> {
        if self < rhs {
            return None;
        }
        if let (Repr::Small(a), Repr::Small(b)) = (&self.0, &rhs.0) {
            return Some(Self::from(a - b));
        }
        Some(Self::normalize(self.to_magnus() - rhs.to_magnus()))
    }
}

impl From<u128> for SpaceCount {
    fn from(value: u128) -> Self {
        Self(Repr::Small(value))
    }
}

impl Add for &SpaceCount {
    type Output = SpaceCount;
    fn add(self, rhs: Self) -> Self::Output {
        if let (Repr::Small(a), Repr::Small(b)) = (&self.0, &rhs.0) {
            if let Some(value) = a.checked_add(*b) {
                return SpaceCount::from(value);
            }
        }
        SpaceCount::normalize(self.to_magnus() + rhs.to_magnus())
    }
}

impl Mul for &SpaceCount {
    type Output = SpaceCount;
    fn mul(self, rhs: Self) -> Self::Output {
        // Zero stays exact and inline even when the other operand is wide.
        if self == &SpaceCount::ZERO || rhs == &SpaceCount::ZERO {
            return SpaceCount::ZERO;
        }
        if let (Repr::Small(a), Repr::Small(b)) = (&self.0, &rhs.0) {
            if let Some(value) = a.checked_mul(*b) {
                return SpaceCount::from(value);
            }
        }
        SpaceCount::normalize(self.to_magnus() * rhs.to_magnus())
    }
}

impl fmt::Display for SpaceCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Repr::Small(value) => value.fmt(f),
            Repr::Wide(value) => value.fmt(f),
        }
    }
}

impl FromStr for SpaceCount {
    type Err = &'static str;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let value = Magnus::parse_decimal(value).map_err(|_| "invalid count")?;
        Self::from_magnus(value).ok_or("negative count")
    }
}

// A decimal string avoids serializer-specific integer widths and preserves exact values.
impl Serialize for SpaceCount {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for SpaceCount {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = String::deserialize(deserializer)?;
        text.parse().map_err(de::Error::custom)
    }
}

#[cfg(test)]
#[path = "space_count_test.rs"]
mod tests;
