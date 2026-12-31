//! Shared exact summation of binary floating-point values for collection sums, reductions, and scans.
//!
//! The law itself is `radix_mir_core::ExactF64Sum`, shared with the native device backends. This
//! wrapper adds the interpreter's carriers: integer terms first convert to binary64, preserving
//! the mixed-carrier collection-sum rule. This module performs no host I/O or control-flow
//! execution.

use crate::RunnerError;
use crate::value::Value;
use radix_lexer::Span;
use radix_mir_core::ExactF64Sum;

/// Exact accumulator over the interpreter's numeric carriers (see `radix_mir_core::ExactF64Sum`).
#[derive(Clone, Debug, Default)]
pub struct FloatSum(ExactF64Sum);

impl FloatSum {
    /// Add a float carrier or integer converted to binary64. `None` denotes a nonnumeric carrier
    /// or a practically unreachable exponent-bin coefficient overflow. Integer-to-float conversion
    /// intentionally applies binary64 rounding before exact accumulation, matching source coercion.
    #[allow(clippy::cast_precision_loss)]
    pub fn add(&mut self, value: &Value) -> Option<()> {
        let value = match value {
            Value::Int(value) => *value as f64,
            Value::UInt(value) => *value as f64,
            Value::Float(value) => *value,
            _ => return None,
        };
        self.0.add(value)
    }

    /// Convert the exact dyadic sum to binary64 with one round-to-nearest, ties-to-even step.
    pub fn total(&self) -> Option<f64> {
        self.0.total()
    }
}

/// Sum Int/UInt/Float values exactly as dyadic values and round once to binary64. Integer inputs
/// first convert to binary64, matching the existing mixed-carrier collection-sum behavior.
///
/// # Errors
///
/// Returns an internal error for a nonnumeric carrier or an accumulator overflow.
pub fn sum_float_values(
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

/// [`sum_float_values`] over plain binary64 terms: the identical exact accumulator, error
/// identities, and single rounding, without boxed carriers to convert.
///
/// # Errors
///
/// The same errors as [`sum_float_values`]: an exponent-bin coefficient overflow reports as
/// `sum element type mismatch`, and the final rounding overflow as
/// `sum float accumulator overflow`.
pub fn sum_f64_values(values: &[f64], span: Span) -> Result<f64, RunnerError> {
    let mut sum = FloatSum::default();
    for value in values {
        sum.0
            .add(*value)
            .ok_or_else(|| RunnerError::internal(span, "sum element type mismatch"))?;
    }
    sum.total()
        .ok_or_else(|| RunnerError::internal(span, "sum float accumulator overflow"))
}
