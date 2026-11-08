//! Shared exact summation of binary floating-point values for collection sums, reductions, and scans.
//!
//! Terms are accumulated as signed significands in exponent bins measured in units of 2^-1074.
//! The bins combine through the runner's arbitrary-precision integer carrier, then convert once
//! with round-to-nearest, ties-to-even. Integer terms first convert to binary64, preserving the
//! mixed-carrier collection-sum rule. This module performs no host I/O or control-flow execution.

use crate::RunnerError;
use crate::value::Value;
use radix_lexer::Span;

/// Exact accumulator for binary floating-point values, expressed in units of the least positive
/// binary64 subnormal. Each exponent bin holds signed significands; bins are combined as one
/// arbitrary-precision integer and rounded only when `total` is requested. Nonfinite inputs follow
/// IEEE sum rules. This is shared by collection sums, reductions, grouped sums, and scans.
#[derive(Clone, Debug, Default)]
pub(super) struct FloatSum {
    bins: std::collections::BTreeMap<u16, i128>,
    saw_nan: bool,
    saw_positive_infinity: bool,
    saw_negative_infinity: bool,
}

impl FloatSum {
    /// Add a float carrier or integer converted to binary64. `None` denotes a nonnumeric carrier
    /// or a practically unreachable exponent-bin coefficient overflow. Integer-to-float conversion
    /// intentionally applies binary64 rounding before exact accumulation, matching source coercion.
    #[allow(clippy::cast_precision_loss)]
    pub(super) fn add(&mut self, value: &Value) -> Option<()> {
        let value = match value {
            Value::Int(value) => *value as f64,
            Value::UInt(value) => *value as f64,
            Value::Float(value) => *value,
            _ => return None,
        };
        if value.is_nan() {
            self.saw_nan = true;
            return Some(());
        }
        if value == f64::INFINITY {
            self.saw_positive_infinity = true;
            return Some(());
        }
        if value == f64::NEG_INFINITY {
            self.saw_negative_infinity = true;
            return Some(());
        }
        let bits = value.to_bits();
        let exponent = ((bits >> 52) & 0x7ff) as u16;
        let fraction = bits & ((1_u64 << 52) - 1);
        let (shift, significand) = if exponent == 0 {
            (0, fraction)
        } else {
            (exponent - 1, (1_u64 << 52) | fraction)
        };
        if significand != 0 {
            let signed = if bits >> 63 == 0 {
                i128::from(significand)
            } else {
                -i128::from(significand)
            };
            let bin = self.bins.entry(shift).or_default();
            *bin = bin.checked_add(signed)?;
        }
        Some(())
    }

    /// Convert the exact dyadic sum to binary64 with one round-to-nearest, ties-to-even step.
    pub(super) fn total(&self) -> Option<f64> {
        if self.saw_nan || (self.saw_positive_infinity && self.saw_negative_infinity) {
            return Some(f64::NAN);
        }
        if self.saw_positive_infinity {
            return Some(f64::INFINITY);
        }
        if self.saw_negative_infinity {
            return Some(f64::NEG_INFINITY);
        }
        let mut exact = handroll::Magnus::zero();
        for (shift, coefficient) in &self.bins {
            if *coefficient == 0 {
                continue;
            }
            let term = handroll::Magnus::from_i128(*coefficient)
                .shl(u64::from(*shift))
                .ok()?;
            exact = &exact + &term;
        }
        exact_float_sum_to_f64(&exact)
    }
}

/// Round an exact signed integer measured in units of 2^-1074 to binary64. The retained 53-bit
/// significand and discarded remainder implement round-to-nearest, ties-to-even; overflow becomes
/// infinity. Values below the normal range are already integer multiples of the least subnormal.
#[allow(clippy::cast_precision_loss)] // This cast is the final binary64 rounding step.
fn exact_float_sum_to_f64(value: &handroll::Magnus) -> Option<f64> {
    if value.is_zero() {
        return Some(0.0);
    }
    let negative = value.is_negative();
    let magnitude = value.abs();
    let bit_len = magnitude.bit_len();
    if bit_len <= 52 {
        let bits = magnitude.to_u64()?;
        let subnormal = f64::from_bits(bits);
        return Some(if negative { -subnormal } else { subnormal });
    }

    let mut shift = bit_len.checked_sub(53)?;
    let mut significand = magnitude.shr(shift).to_u64()?;
    if shift != 0 {
        let retained = handroll::Magnus::from_u64(significand).shl(shift).ok()?;
        let remainder = &magnitude - &retained;
        let halfway = handroll::Magnus::from_u64(1).shl(shift - 1).ok()?;
        if remainder > halfway || (remainder == halfway && significand & 1 == 1) {
            significand = significand.checked_add(1)?;
        }
    }
    if significand == 1_u64 << 53 {
        significand >>= 1;
        shift = shift.checked_add(1)?;
    }
    let exponent = i32::try_from(shift).ok()?.checked_sub(1074)?;
    let rounded = (significand as f64) * 2.0_f64.powi(exponent);
    Some(if negative { -rounded } else { rounded })
}

/// Sum Int/UInt/Float values exactly as dyadic values and round once to binary64. Integer inputs
/// first convert to binary64, matching the existing mixed-carrier collection-sum behavior.
pub(super) fn sum_float_values(
    values: impl IntoIterator<Item = Value>,
    span: Span,
) -> Result<f64, RunnerError> {
    let mut sum = FloatSum::default();
    for value in values {
        sum.add(&value)
            .ok_or_else(|| RunnerError::internal(span, "sum element type mismatch"))?;
    }
    sum.total()
        .ok_or_else(|| RunnerError::internal(span, "sum float accumulator overflow"))
}
