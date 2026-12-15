//! Immutable, reduced fractions over arbitrary-precision integers.

use crate::{Magnus, MagnusError};

/// An exact fraction in lowest terms, with a positive denominator and unique zero `0/1`.
///
/// Construction is unbounded, like [`Magnus::gcd`]; callers requiring a resource budget must
/// enforce one separately. Binary conversions are provided by `binary_rational`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Rational {
    numerator: Magnus,
    denominator: Magnus,
}

impl Rational {
    /// Convert an exact decimal carrier at the given base-10 scale into a reduced pair.
    ///
    /// Like integer construction, this is unbounded; callers must budget large scales.
    #[must_use]
    pub fn from_scaled_decimal(carrier: i128, scale: u32) -> Self {
        let denominator = Magnus::from_i64(10)
            .potentia(&Magnus::from_u64(u64::from(scale)))
            .unwrap_or_else(|err| std::panic::panic_any(err));
        Self::new(Magnus::from_i128(carrier), denominator)
            .unwrap_or_else(|err| std::panic::panic_any(err))
    }

    /// Quantize to a signed 64-bit decimal carrier at the given base-10 scale.
    /// Rounding is nearest-even, before checking the carrier range. Returns `None` on overflow.
    /// Like integer construction, this is unbounded; callers must budget large scales.
    #[must_use]
    pub fn to_scaled_i64(&self, scale: u32) -> Option<i64> {
        let factor = Magnus::from_i64(10)
            .potentia(&Magnus::from_u64(u64::from(scale)))
            .unwrap_or_else(|err| std::panic::panic_any(err));
        let scaled = Self {
            numerator: &self.numerator * &factor,
            denominator: self.denominator.clone(),
        };
        scaled.round_ties_even().to_i64()
    }

    /// Reduce a pair of integers, moving the denominator's sign to the numerator.
    ///
    /// # Errors
    /// Returns [`MagnusError::DivisionByZero`] if `denominator` is zero, including for `0/0`.
    pub fn new(numerator: Magnus, denominator: Magnus) -> Result<Self, MagnusError> {
        if denominator.is_zero() {
            return Err(MagnusError::DivisionByZero);
        }
        let divisor = numerator.gcd(&denominator);
        let numerator = numerator.div_floor(&divisor)?;
        let denominator = denominator.div_floor(&divisor)?;
        let (numerator, denominator) = if denominator.is_negative() {
            (-numerator, -denominator)
        } else {
            (numerator, denominator)
        };
        Ok(Self {
            numerator,
            denominator,
        })
    }

    /// Parse an integer, a signed integer pair separated by `/`, or decimal text.
    ///
    /// Decimal mantissas accept a point and an optional signed `e`/`E` exponent;
    /// at least one ASCII digit is required. Whitespace and separators are rejected.
    /// Like construction, this is unbounded; callers should enforce resource limits.
    ///
    /// # Errors
    /// Returns [`MagnusError::Malformed`] for invalid text or a zero denominator, and
    /// [`MagnusError::Unrepresentable`] for an unrepresentable decimal scale.
    pub fn parse(text: &str) -> Result<Self, MagnusError> {
        if let Some((numerator, denominator)) = text.split_once('/') {
            let numerator = Magnus::parse_decimal(numerator)?;
            let denominator = Magnus::parse_decimal(denominator)?;
            return Self::new(numerator, denominator).map_err(|_| MagnusError::Malformed);
        }
        let (negative, unsigned) = match text.as_bytes().first() {
            Some(b'-') => (true, &text[1..]),
            Some(b'+') => (false, &text[1..]),
            _ => (false, text),
        };
        let (mantissa, exponent) = match unsigned.find(['e', 'E']) {
            Some(at) => (&unsigned[..at], Some(&unsigned[at + 1..])),
            None => (unsigned, None),
        };
        let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let digits = format!("{whole}{fraction}");
        if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
            return Err(MagnusError::Malformed);
        }
        let exponent: i64 = match exponent {
            Some(e) => e.parse().map_err(|_| MagnusError::Malformed)?,
            None => 0,
        };
        let scale = exponent
            .checked_sub(i64::try_from(fraction.len()).map_err(|_| MagnusError::Unrepresentable)?)
            .ok_or(MagnusError::Unrepresentable)?;
        let magnitude = Magnus::parse_decimal(&digits)?;
        let numerator = if negative { -magnitude } else { magnitude };
        let power = Magnus::from_u64(10).potentia(&Magnus::from_u64(scale.unsigned_abs()))?;
        if scale >= 0 {
            Self::new(&numerator * &power, Magnus::one())
        } else {
            Self::new(numerator, power)
        }
    }

    /// Absolute value, retaining the reduced denominator.
    #[must_use]
    pub fn abs(&self) -> Self {
        Self {
            numerator: self.numerator.abs(),
            denominator: self.denominator.clone(),
        }
    }

    /// Return -1, 0, or 1 according to the numerator's sign.
    #[must_use]
    pub fn sign(&self) -> i8 {
        self.numerator.signum()
    }

    /// Return the reciprocal in lowest terms.
    ///
    /// # Errors
    /// Returns [`MagnusError::DivisionByZero`] for zero.
    pub fn reciprocal(&self) -> Result<Self, MagnusError> {
        Self::new(self.denominator.clone(), self.numerator.clone())
    }

    // The denominator is positive by construction.
    fn floor_parts(&self) -> (Magnus, Magnus) {
        self.numerator
            .div_mod_floor(&self.denominator)
            .unwrap_or_else(|_| {
                // A zero denominator cannot be constructed through the public API.
                std::process::abort()
            })
    }

    /// Round toward negative infinity.
    #[must_use]
    pub fn floor(&self) -> Magnus {
        self.floor_parts().0
    }

    /// Round toward positive infinity.
    #[must_use]
    pub fn ceil(&self) -> Magnus {
        let (q, r) = self.floor_parts();
        if r.is_zero() { q } else { &q + &Magnus::one() }
    }

    /// Round toward zero.
    #[must_use]
    pub fn trunc(&self) -> Magnus {
        let (q, r) = self.floor_parts();
        if self.numerator.is_negative() && !r.is_zero() {
            &q + &Magnus::one()
        } else {
            q
        }
    }

    /// Round to the nearest integer, resolving ties toward the even integer.
    #[must_use]
    pub fn round_ties_even(&self) -> Magnus {
        let (q, r) = self.floor_parts();
        let twice = &r + &r;
        if twice > self.denominator || (twice == self.denominator && q.is_odd()) {
            &q + &Magnus::one()
        } else {
            q
        }
    }

    // All divisors here are nonzero gcds or positive denominators, and divide exactly.
    fn exact(a: &Magnus, b: &Magnus) -> Magnus {
        a.div_floor(b)
            .unwrap_or_else(|err| std::panic::panic_any(err))
    }

    fn sum(&self, rhs: &Self, subtract: bool) -> Self {
        let g = self.denominator.gcd(&rhs.denominator);
        let left_scale = Self::exact(&rhs.denominator, &g);
        let right_scale = Self::exact(&self.denominator, &g);
        let left = &self.numerator * &left_scale;
        let right = &rhs.numerator * &right_scale;
        let n = if subtract {
            &left - &right
        } else {
            &left + &right
        };
        let cancel = n.gcd(&g);
        Self {
            numerator: Self::exact(&n, &cancel),
            denominator: &right_scale * &Self::exact(&rhs.denominator, &cancel),
        }
    }

    fn product(&self, rhs: &Self) -> Self {
        let g1 = self.numerator.gcd(&rhs.denominator);
        let g2 = rhs.numerator.gcd(&self.denominator);
        Self {
            numerator: &Self::exact(&self.numerator, &g1) * &Self::exact(&rhs.numerator, &g2),
            denominator: &Self::exact(&self.denominator, &g2) * &Self::exact(&rhs.denominator, &g1),
        }
    }

    /// Exact rational division, cancelling cross factors before multiplication.
    ///
    /// # Errors
    /// Returns [`MagnusError::DivisionByZero`] if the divisor is zero.
    pub fn div_exact(&self, rhs: &Self) -> Result<Self, MagnusError> {
        if rhs.numerator.is_zero() {
            return Err(MagnusError::DivisionByZero);
        }
        let g1 = self.numerator.gcd(&rhs.numerator);
        let g2 = self.denominator.gcd(&rhs.denominator);
        let n = &Self::exact(&self.numerator, &g1) * &Self::exact(&rhs.denominator, &g2);
        let d = &Self::exact(&self.denominator, &g2) * &Self::exact(&rhs.numerator, &g1);
        if d.is_negative() {
            Ok(Self {
                numerator: -n,
                denominator: -d,
            })
        } else {
            Ok(Self {
                numerator: n,
                denominator: d,
            })
        }
    }

    /// Raise this fraction to a signed integer power, with an inclusive bit ceiling
    /// on each result component. The ceiling does not bound temporary allocations.
    ///
    /// # Errors
    /// Returns [`MagnusError::DivisionByZero`] for zero to a negative power,
    /// [`MagnusError::CeilingExceeded`] if a result component exceeds the ceiling,
    /// or [`MagnusError::Unrepresentable`] if a nontrivial component has an
    /// exponent magnitude exceeding `u64`.
    pub fn potentia_within(&self, exp: &Magnus, ceiling_bits: u64) -> Result<Self, MagnusError> {
        if exp.is_negative() && self.numerator.is_zero() {
            return Err(MagnusError::DivisionByZero);
        }
        let magnitude = exp.abs();
        let n = self.numerator.potentia_within(&magnitude, ceiling_bits)?;
        let d = self.denominator.potentia_within(&magnitude, ceiling_bits)?;
        // Magnus's small-base fast paths deliberately do not enforce the ceiling.
        if n.bit_len() > ceiling_bits || d.bit_len() > ceiling_bits {
            return Err(MagnusError::CeilingExceeded);
        }
        if exp.is_negative() {
            if n.is_negative() {
                Ok(Self {
                    numerator: -d,
                    denominator: -n,
                })
            } else {
                Ok(Self {
                    numerator: d,
                    denominator: n,
                })
            }
        } else {
            Ok(Self {
                numerator: n,
                denominator: d,
            })
        }
    }

    /// Raise this fraction to a signed integer power without a configured bit ceiling.
    ///
    /// # Errors
    /// Returns the errors described by [`Rational::potentia_within`].
    pub fn potentia(&self, exp: &Magnus) -> Result<Self, MagnusError> {
        self.potentia_within(exp, u64::MAX)
    }

    /// Floor quotient and rational remainder, with the remainder having the divisor's sign.
    ///
    /// # Errors
    /// Returns [`MagnusError::DivisionByZero`] if the divisor is zero.
    pub fn div_mod_floor(&self, rhs: &Self) -> Result<(Magnus, Self), MagnusError> {
        let ratio = self.div_exact(rhs)?;
        let q = ratio.numerator.div_floor(&ratio.denominator)?;
        let integer = Self {
            numerator: q.clone(),
            denominator: Magnus::one(),
        };
        let remainder = self - &(&integer * rhs);
        Ok((q, remainder))
    }

    /// Floor quotient.
    ///
    /// # Errors
    /// Returns [`MagnusError::DivisionByZero`] if the divisor is zero.
    pub fn div_floor(&self, rhs: &Self) -> Result<Magnus, MagnusError> {
        self.div_mod_floor(rhs).map(|(q, _)| q)
    }

    /// Floor remainder.
    ///
    /// # Errors
    /// Returns [`MagnusError::DivisionByZero`] if the divisor is zero.
    pub fn mod_floor(&self, rhs: &Self) -> Result<Self, MagnusError> {
        self.div_mod_floor(rhs).map(|(_, r)| r)
    }

    /// Compare with a relative tolerance of one part in a billion, exactly.
    ///
    /// Zero is close only to zero. This does not affect equality or key identity.
    #[must_use]
    pub fn is_close(&self, rhs: &Self) -> bool {
        let left = &self.numerator * &rhs.denominator;
        let right = &rhs.numerator * &self.denominator;
        let difference = (&left - &right).abs();
        &difference * &Magnus::from_i64(1_000_000_000) <= left.abs().max(right.abs())
    }

    /// The signed numerator in lowest terms.
    #[must_use]
    pub fn numerator(&self) -> &Magnus {
        &self.numerator
    }

    /// The strictly positive denominator in lowest terms.
    #[must_use]
    pub fn denominator(&self) -> &Magnus {
        &self.denominator
    }
}

impl Ord for Rational {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        (&self.numerator * &other.denominator).cmp(&(&other.numerator * &self.denominator))
    }
}

impl PartialOrd for Rational {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl std::str::FromStr for Rational {
    type Err = MagnusError;

    fn from_str(text: &str) -> Result<Self, Self::Err> {
        Self::parse(text)
    }
}

impl std::fmt::Display for Rational {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}/{}", self.numerator, self.denominator)
    }
}

macro_rules! rational_binop {
    ($trait:ident, $method:ident, $body:expr) => {
        impl std::ops::$trait<&Rational> for &Rational {
            type Output = Rational;
            fn $method(self, rhs: &Rational) -> Rational {
                $body(self, rhs)
            }
        }
        impl std::ops::$trait<Rational> for Rational {
            type Output = Rational;
            fn $method(self, rhs: Rational) -> Rational {
                (&self).$method(&rhs)
            }
        }
        impl std::ops::$trait<&Rational> for Rational {
            type Output = Rational;
            fn $method(self, rhs: &Rational) -> Rational {
                (&self).$method(rhs)
            }
        }
        impl std::ops::$trait<Rational> for &Rational {
            type Output = Rational;
            fn $method(self, rhs: Rational) -> Rational {
                self.$method(&rhs)
            }
        }
    };
}

rational_binop!(Add, add, |a: &Rational, b: &Rational| a.sum(b, false));
rational_binop!(Sub, sub, |a: &Rational, b: &Rational| a.sum(b, true));
rational_binop!(Mul, mul, |a: &Rational, b: &Rational| a.product(b));

impl std::ops::Neg for &Rational {
    type Output = Rational;
    fn neg(self) -> Rational {
        Rational {
            numerator: -&self.numerator,
            denominator: self.denominator.clone(),
        }
    }
}

impl std::ops::Neg for Rational {
    type Output = Rational;
    fn neg(self) -> Rational {
        Rational {
            numerator: -self.numerator,
            denominator: self.denominator,
        }
    }
}

#[cfg(test)]
#[path = "rational_test.rs"]
mod tests;
