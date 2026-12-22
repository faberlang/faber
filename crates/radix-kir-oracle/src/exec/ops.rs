//! Pure numeric, bitwise, float-bit, vector, decimal, comparison, and math
//! operations shared by direct and resumable KIR expression evaluation.

use super::lane::{int_of, mismatch};
use super::unsupported::{impossible, not_yet};
use super::{FaultKind, OracleError, Stop};
use crate::memory::{AccessError, Value};
use radix_kir::decimal;
use radix_kir::ir::{
    ArithOp, CompareOp, Constant, DecimalOp, FloatBits, MathFn, Rounding, StorePolicy,
    StorePolicyKind, UnaryOp, WordOp,
};
use radix_kir::semantics::{self, Number, NumericError};
use radix_kir::types::ScalarType;
use std::cmp::Ordering;

/// A buffer access failure as a stop: a trapping store that does not fit is a
/// fault; every other failure is an error of the run.
pub(super) fn access_stop(
    buffer: &str,
    error: AccessError,
    policy: StorePolicy,
    what: &str,
) -> Stop {
    match error {
        AccessError::OutOfBounds { index, len } => Stop::Error(OracleError::OutOfBounds {
            buffer: buffer.to_owned(),
            index,
            len,
        }),
        AccessError::Unsupported(reason) => Stop::Error(not_yet(reason)),
        AccessError::Mismatch { elem, value } => {
            mismatch(format!("a {what} of {value} into `{buffer}` ({elem})"))
        }
        AccessError::Numeric(error) => {
            numeric_stop(error, policy, &format!("{what} into `{buffer}`"))
        }
    }
}

/// A trapping numeric refusal is a fault of the lane; anything else is an
/// error of the run (a `Plain` store that did not fit broke its own
/// statement).
pub(super) fn numeric_stop(error: NumericError, policy: StorePolicy, context: &str) -> Stop {
    if policy.kind() == StorePolicyKind::Trapping
        && matches!(
            error,
            NumericError::OutOfRange { .. } | NumericError::NonFinite { .. }
        )
    {
        Stop::Fault(FaultKind::Trap(error))
    } else {
        Stop::Error(OracleError::Numeric {
            context: context.to_owned(),
            error,
        })
    }
}

/// A float value widened to `f64` (`f32` widens exactly); anything else is a
/// type mismatch.
pub(super) fn reference_float_f64(value: &Value, context: &str) -> Result<f64, Stop> {
    match value {
        Value::F64(x) => Ok(*x),
        Value::F32(x) => Ok(f64::from(*x)),
        other => Err(mismatch(format!(
            "{context} of {} into a float cell",
            other.kind()
        ))),
    }
}

/// A float value as the reference `Value::F64` (`f32` widens exactly);
/// anything else is a type mismatch.
pub(super) fn reference_float(value: &Value, context: &str) -> Result<Value, Stop> {
    reference_float_f64(value, context).map(Value::F64)
}

/// Evaluate a KIR constant in exact or reference mode.
pub(super) fn eval_const(constant: &Constant, reference: bool) -> Value {
    match constant {
        Constant::Bool(flag) => Value::Bool(*flag),
        Constant::Int { ty, value } => match semantics::bits_width(*ty) {
            Some(width) => Value::Bits {
                width,
                value: u64::try_from(*value & i128::from(semantics::bits_mask(width))).unwrap_or(0),
            },
            None => Value::Int(*value),
        },
        Constant::Float {
            ty: ScalarType::F32,
            value,
        } if !reference => Value::F32(semantics::f64_to_f32(*value, Rounding::NearestEven)),
        Constant::Float { value, .. } => Value::F64(*value),
    }
}

/// The correctly rounded `f64` of the exact sum of `values` (Shewchuk's
/// non-overlapping partials, as in Python's `math.fsum`), so the result does
/// not depend on the order. A non-finite input gives the IEEE result.
///
/// Finite values whose running sum passes `f64::MAX` are summed again scaled
/// down by a power of two (exact for every value but the tiniest subnormal
/// ones, which cannot matter next to a sum that large): the answer is the
/// correctly rounded exact sum, `+inf` or `-inf` only when that sum itself
/// rounds past `f64::MAX`.
pub(super) fn exact_sum(values: &[f64]) -> f64 {
    if values.iter().any(|v| !v.is_finite()) {
        return values.iter().sum();
    }
    if let Some(sum) = exact_sum_in_range(values) {
        return sum;
    }
    // 2^k > 2n: no prefix of the scaled values can reach `f64::MAX`.
    let k = usize::BITS - values.len().leading_zeros() + 1;
    let down = 2f64.powi(-(k as i32));
    let scaled: Vec<f64> = values.iter().map(|v| v * down).collect();
    exact_sum_in_range(&scaled).map_or(f64::NAN, |sum| sum * 2f64.powi(k as i32))
}

/// The exact sum of finite `values`, or `None` when a partial sum overflows.
fn exact_sum_in_range(values: &[f64]) -> Option<f64> {
    let partials = shewchuk::accumulate_partials(values)?;
    shewchuk::round_partials(&partials)
}

#[allow(
    clippy::float_cmp,
    reason = "Shewchuk two-sum and rounding test exact floating-point identities, not approximate equality"
)]
mod shewchuk {
    pub(super) fn accumulate_partials(values: &[f64]) -> Option<Vec<f64>> {
        let mut partials: Vec<f64> = Vec::new();
        for &value in values {
            let mut x = value;
            let mut kept = 0;
            for i in 0..partials.len() {
                let mut y = partials[i];
                if x.abs() < y.abs() {
                    std::mem::swap(&mut x, &mut y);
                }
                let high = x + y;
                if !high.is_finite() {
                    return None;
                }
                let low = y - (high - x);
                if low != 0.0 {
                    partials[kept] = low;
                    kept += 1;
                }
                x = high;
            }
            partials.truncate(kept);
            partials.push(x);
        }
        Some(partials)
    }

    pub(super) fn round_partials(partials: &[f64]) -> Option<f64> {
        // Sum the partials from the top, stopping at the first inexact step, then
        // make round-half-even work across the remaining partials.
        let Some(&top) = partials.last() else {
            return Some(0.0);
        };
        let mut total = top;
        let mut rest = partials.len() - 1;
        let mut low = 0.0;
        while rest > 0 {
            rest -= 1;
            let y = partials[rest];
            let sum = total + y;
            if !sum.is_finite() {
                return None;
            }
            low = y - (sum - total);
            total = sum;
            if low != 0.0 {
                break;
            }
        }
        if rest > 0
            && ((low < 0.0 && partials[rest - 1] < 0.0) || (low > 0.0 && partials[rest - 1] > 0.0))
        {
            let doubled = low * 2.0;
            let corrected = total + doubled;
            if doubled == corrected - total {
                total = corrected;
            }
        }
        Some(total)
    }
}

fn number_of(value: &Value, context: &str) -> Result<Number, Stop> {
    match value {
        Value::Int(x) => Ok(Number::Int(*x)),
        Value::F32(x) => Ok(Number::F32(*x)),
        Value::F64(x) => Ok(Number::F64(*x)),
        Value::Bits { width, value } => Ok(Number::Bits {
            width: *width,
            value: *value,
        }),
        other => Err(mismatch(format!(
            "{context} needs a number, got {}",
            other.kind()
        ))),
    }
}

fn value_of(number: Number) -> Result<Value, Stop> {
    match number {
        Number::Int(x) => Ok(Value::Int(x)),
        Number::F32(x) => Ok(Value::F32(x)),
        Number::F64(x) => Ok(Value::F64(x)),
        Number::Bits { width, value } => Ok(Value::Bits { width, value }),
        // language: f16 and bf16 are storage only
        Number::F16(_) => Err(Stop::Error(impossible("f16 values (f16 is storage only)"))),
        Number::Bf16(_) => Err(Stop::Error(impossible(
            "bf16 values (bf16 is storage only)",
        ))),
    }
}

/// Fit `value` into a typed local or cell of type `ty` under `policy`.
pub(super) fn fit(
    value: &Value,
    ty: ScalarType,
    policy: StorePolicy,
    context: &str,
) -> Result<Value, Stop> {
    match (value, ty) {
        (Value::Bool(_), ScalarType::Bool) => Ok(value.clone()),
        (Value::Vector(_), _) => Err(mismatch(format!("{context} of a vector into {ty}"))),
        (Value::Decimal(_), _) => Err(mismatch(format!("{context} of a decimal128 into {ty}"))),
        (_, ScalarType::Bool) => Err(mismatch(format!("{context} of {} into bool", value.kind()))),
        (Value::Bool(_), _) => Err(mismatch(format!("{context} of a bool into {ty}"))),
        _ => {
            let number = number_of(value, context)?;
            let stored = semantics::store(number, ty, policy)
                .map_err(|error| numeric_stop(error, policy, context))?;
            value_of(stored)
        }
    }
}

pub(super) fn convert(
    value: &Value,
    to: ScalarType,
    policy: StorePolicy,
    rounding: Rounding,
) -> Result<Value, Stop> {
    let number = number_of(value, "a conversion")?;
    let converted = semantics::convert(number, to, policy, rounding)
        .map_err(|error| numeric_stop(error, policy, "conversion"))?;
    value_of(converted)
}

/// Evaluate `Expr::Convert`, preserving `f64` precision in reference mode.
pub(super) fn eval_convert(
    value: &Value,
    to: ScalarType,
    policy: StorePolicy,
    rounding: Rounding,
    reference: bool,
) -> Result<Value, Stop> {
    // Reference mode never rounds to `f32`: a float result stays `f64`.
    let target = if reference && matches!(to, ScalarType::F32) {
        ScalarType::F64
    } else {
        to
    };
    convert(value, target, policy, rounding)
}

pub(super) fn unary(op: UnaryOp, a: Value) -> Result<Value, Stop> {
    match (op, a) {
        (UnaryOp::Neg, Value::Int(x)) => {
            let negated = x.checked_neg().ok_or_else(|| overflow("negation"))?;
            in_envelope(negated).map(Value::Int)
        }
        (UnaryOp::Neg, Value::F32(x)) => Ok(Value::F32(-x)),
        (UnaryOp::Neg, Value::F64(x)) => Ok(Value::F64(-x)),
        (UnaryOp::Not, Value::Bool(x)) => Ok(Value::Bool(!x)),
        // `∼ x` on a number is `-x - 1` on infinite two's complement.
        (UnaryOp::BitNot, Value::Int(x)) => in_envelope(!x).map(Value::Int),
        (UnaryOp::BitNot, Value::Bits { width, value }) => Ok(Value::Bits {
            width,
            value: semantics::bits_not(width, value),
        }),
        (op, a) => Err(mismatch(format!("{} of {}", op.name(), a.kind()))),
    }
}

pub(super) fn numeric_error(context: &str, error: NumericError) -> Stop {
    Stop::Error(OracleError::Numeric {
        context: context.into(),
        error,
    })
}

/// A negative shift count is a fault of the lane, as on a device.
fn negative_shift(count: i128) -> Result<(), Stop> {
    if count < 0 {
        Err(Stop::Fault(FaultKind::Trap(NumericError::NegativeShift {
            count,
        })))
    } else {
        Ok(())
    }
}

pub(super) fn overflow(what: &str) -> Stop {
    Stop::Error(OracleError::Overflow {
        context: what.to_owned(),
    })
}

/// Ruling 17: an exact integer intermediate is exact inside
/// [`semantics::INTEGER_ENVELOPE`] and traps outside it, as a device does.
/// Width limits stay at the store or conversion.
pub(super) fn in_envelope(value: i128) -> Result<i128, Stop> {
    if semantics::in_integer_envelope(value) {
        Ok(value)
    } else {
        Err(Stop::Fault(FaultKind::Trap(
            NumericError::OutsideEnvelope {
                value: value.to_string(),
            },
        )))
    }
}

/// Evaluate binary arithmetic and enforce the legalized integer carrier when present.
pub(super) fn eval_arith_checked(
    op: ArithOp,
    a: Value,
    b: Value,
    carrier: Option<ScalarType>,
) -> Result<Value, Stop> {
    let result = arith(op, a, b)?;
    if let (Some(carrier), Value::Int(value)) = (carrier, &result)
        && let Some((low, high)) = semantics::integer_range(carrier)
        && !(low..=high).contains(value)
    {
        return Err(Stop::Error(OracleError::CarrierOverflow { carrier }));
    }
    Ok(result)
}

pub(super) fn arith(op: ArithOp, a: Value, b: Value) -> Result<Value, Stop> {
    match (a, b) {
        (Value::Int(x), Value::Int(y)) => int_arith(op, x, y),
        (Value::F32(x), Value::F32(y)) => float_arith_f32(op, x, y),
        (Value::F64(x), Value::F64(y)) => float_arith_f64(op, x, y),
        (Value::Bool(x), Value::Bool(y)) => match op {
            ArithOp::And => Ok(Value::Bool(x && y)),
            ArithOp::Or => Ok(Value::Bool(x || y)),
            other => Err(mismatch(format!("bool {}", other.name()))),
        },
        (
            Value::Bits {
                width: wa,
                value: x,
            },
            Value::Bits {
                width: wb,
                value: y,
            },
        ) if wa == wb => bits_arith(op, wa, x, y),
        (Value::Bits { width, value }, Value::Int(count)) => bits_shift(op, width, value, count),
        (a, b) => Err(mismatch(format!(
            "{} of {} and {}",
            op.name(),
            a.kind(),
            b.kind()
        ))),
    }
}

fn float_arith_f32(op: ArithOp, x: f32, y: f32) -> Result<Value, Stop> {
    let value = match op {
        ArithOp::Add => x + y,
        ArithOp::Sub => x - y,
        ArithOp::Mul => x * y,
        ArithOp::Div => x / y,
        other => return Err(mismatch(format!("f32 {}", other.name()))),
    };
    Ok(Value::F32(value))
}

fn float_arith_f64(op: ArithOp, x: f64, y: f64) -> Result<Value, Stop> {
    let value = match op {
        ArithOp::Add => x + y,
        ArithOp::Sub => x - y,
        ArithOp::Mul => x * y,
        ArithOp::Div => x / y,
        other => return Err(mismatch(format!("f64 {}", other.name()))),
    };
    Ok(Value::F64(value))
}

fn bits_arith(op: ArithOp, width: u32, x: u64, y: u64) -> Result<Value, Stop> {
    let value = match op {
        ArithOp::BitAnd => semantics::bits_and(width, x, y),
        ArithOp::BitOr => semantics::bits_or(width, x, y),
        ArithOp::BitXor => semantics::bits_xor(width, x, y),
        other => {
            return Err(mismatch(format!(
                "raw bits have no {} (and a shift takes a number count)",
                other.name()
            )));
        }
    };
    Ok(Value::Bits { width, value })
}

fn bits_shift(op: ArithOp, width: u32, value: u64, count: i128) -> Result<Value, Stop> {
    // A raw-bits shift by a negative count is an error of the run
    // (the raw-bits ruling), not a fault of the lane.
    match op {
        ArithOp::Shl => semantics::bits_shl(width, value, count)
            .map(|value| Value::Bits { width, value })
            .map_err(|error| numeric_error("shift", error)),
        ArithOp::Shr => semantics::bits_shr(width, value, count)
            .map(|value| Value::Bits { width, value })
            .map_err(|error| numeric_error("shift", error)),
        other => Err(mismatch(format!("raw bits {} a number", other.name()))),
    }
}

/// Exact integer arithmetic: no per-operation clamping or wrapping; a zero
/// divisor is a fault; `/` and `%` are floor division and the matching
/// remainder (the divisor's sign). A result outside ruling 17's envelope
/// ([`semantics::INTEGER_ENVELOPE`]) traps, so a printer that wraps instead is
/// caught.
pub(super) fn int_arith(op: ArithOp, x: i128, y: i128) -> Result<Value, Stop> {
    let value = match op {
        ArithOp::Add => x.checked_add(y).ok_or_else(|| overflow("add"))?,
        ArithOp::Sub => x.checked_sub(y).ok_or_else(|| overflow("sub"))?,
        ArithOp::Mul => x.checked_mul(y).ok_or_else(|| overflow("mul"))?,
        ArithOp::Div => int_div_floor(x, y)?,
        ArithOp::Rem => int_rem_floor(x, y)?,
        ArithOp::BitAnd => x & y,
        ArithOp::BitOr => x | y,
        ArithOp::BitXor => x ^ y,
        // The ring operations reduce the exact result to a signed 64-bit word.
        ArithOp::WrapAdd => wrap64(x.wrapping_add(y)),
        ArithOp::WrapSub => wrap64(x.wrapping_sub(y)),
        ArithOp::WrapMul => wrap64(x.wrapping_mul(y)),
        ArithOp::WrapShl => int_wrap_shl(x, y)?,
        ArithOp::Shl => int_shl_exact(x, y)?,
        ArithOp::Shr => {
            negative_shift(y)?;
            // An arithmetic shift is the floor of x / 2^n.
            let count = u32::try_from(y).unwrap_or(u32::MAX).min(127);
            x >> count
        }
        ArithOp::And | ArithOp::Or => return Err(mismatch(format!("integer {}", op.name()))),
    };
    in_envelope(value).map(Value::Int)
}

fn int_div_floor(x: i128, y: i128) -> Result<i128, Stop> {
    if y == 0 {
        return Err(Stop::Fault(FaultKind::DivideByZero));
    }
    let quotient = x.checked_div_euclid(y).ok_or_else(|| overflow("div"))?;
    // Euclidean division rounds toward the sign that keeps the remainder
    // non-negative; floor division keeps the divisor's sign. They agree
    // for a positive divisor; adjust for a negative one.
    if y < 0 && x.rem_euclid(y) != 0 {
        Ok(quotient - 1)
    } else {
        Ok(quotient)
    }
}

fn int_rem_floor(x: i128, y: i128) -> Result<i128, Stop> {
    if y == 0 {
        return Err(Stop::Fault(FaultKind::DivideByZero));
    }
    // The remainder is the divisor's sign. From the non-negative
    // Euclidean remainder `r`, a negative divisor gives `r + y` (and
    // zero stays zero): no product `y * floor` is formed, which would
    // leave `i128` at its edges. `i128::MIN % -1` has no `i128`
    // quotient, and its remainder is zero.
    Ok(match x.checked_rem_euclid(y) {
        None | Some(0) => 0,
        Some(r) if y < 0 => r + y,
        Some(r) => r,
    })
}

fn int_wrap_shl(x: i128, y: i128) -> Result<i128, Stop> {
    negative_shift(y)?;
    if y >= 64 {
        return Ok(0);
    }
    Ok(wrap64(x.wrapping_shl(u32::try_from(y).unwrap_or(63))))
}

fn int_shl_exact(x: i128, y: i128) -> Result<i128, Stop> {
    negative_shift(y)?;
    // Exact: zero stays zero whatever the count, and a result past the
    // 128-bit range is an overflow, not a wrapped value.
    if x == 0 {
        return Ok(0);
    }
    let count = u32::try_from(y)
        .ok()
        .filter(|count| *count < 128)
        .ok_or_else(|| overflow("shl"))?;
    let shifted = x << count;
    if shifted >> count != x {
        return Err(overflow("shl"));
    }
    Ok(shifted)
}

/// The signed 64-bit word congruent to `value` modulo 2^64.
fn wrap64(value: i128) -> i128 {
    i128::from(value as i64)
}

/// Fused multiply-add over scalar floats, packed float vectors, or a scalar
/// multiplicand broadcast across float vector lanes.
pub(super) fn eval_fma(a: Value, b: Value, c: Value) -> Result<Value, Stop> {
    match (a, b, c) {
        // The fused operation: one rounding.
        (Value::F32(a), Value::F32(b), Value::F32(c)) => Ok(Value::F32(a.mul_add(b, c))),
        (Value::F64(a), Value::F64(b), Value::F64(c)) => Ok(Value::F64(a.mul_add(b, c))),
        // Four lanes in one value: the same fused operation per lane,
        // so a packed vector's bits equal four scalar lanes'.
        (Value::Vector(a), Value::Vector(b), Value::Vector(c))
            if a.len() == b.len() && a.len() == c.len() && !a.is_empty() =>
        {
            fma_vector_lanes(a, b, c)
        }
        // A scalar multiplicand broadcasts across the addends' lanes:
        // one fused operation per lane, the same bits each.
        (Value::F32(a), Value::Vector(b), Value::Vector(c)) if b.len() == c.len() => {
            fma_broadcast_f32(a, b, c)
        }
        (Value::F64(a), Value::Vector(b), Value::Vector(c)) if b.len() == c.len() => {
            fma_broadcast_f64(a, b, c)
        }
        (a, b, c) => Err(mismatch(format!(
            "fma needs three floats of one type, got {}, {}, {}",
            a.kind(),
            b.kind(),
            c.kind()
        ))),
    }
}

fn fma_vector_lanes(a: Vec<Value>, b: Vec<Value>, c: Vec<Value>) -> Result<Value, Stop> {
    let mut lanes = Vec::with_capacity(a.len());
    for ((a, b), c) in a.into_iter().zip(b).zip(c) {
        lanes.push(match (a, b, c) {
            (Value::F32(a), Value::F32(b), Value::F32(c)) => Value::F32(a.mul_add(b, c)),
            (Value::F64(a), Value::F64(b), Value::F64(c)) => Value::F64(a.mul_add(b, c)),
            (a, b, c) => {
                return Err(mismatch(format!(
                    "fma needs three floats of one type per lane, got {}, {}, {}",
                    a.kind(),
                    b.kind(),
                    c.kind()
                )));
            }
        });
    }
    Ok(Value::Vector(lanes))
}

fn fma_broadcast_f32(a: f32, b: Vec<Value>, c: Vec<Value>) -> Result<Value, Stop> {
    let mut lanes = Vec::with_capacity(b.len());
    for (b, c) in b.into_iter().zip(c) {
        match (b, c) {
            (Value::F32(b), Value::F32(c)) => lanes.push(Value::F32(a.mul_add(b, c))),
            (b, c) => {
                return Err(mismatch(format!(
                    "fma needs two f32 vectors beside a f32 multiplicand, got {} and {}",
                    b.kind(),
                    c.kind()
                )));
            }
        }
    }
    Ok(Value::Vector(lanes))
}

fn fma_broadcast_f64(a: f64, b: Vec<Value>, c: Vec<Value>) -> Result<Value, Stop> {
    let mut lanes = Vec::with_capacity(b.len());
    for (b, c) in b.into_iter().zip(c) {
        match (b, c) {
            (Value::F64(b), Value::F64(c)) => lanes.push(Value::F64(a.mul_add(b, c))),
            (b, c) => {
                return Err(mismatch(format!(
                    "fma needs two f64 vectors beside a f64 multiplicand, got {} and {}",
                    b.kind(),
                    c.kind()
                )));
            }
        }
    }
    Ok(Value::Vector(lanes))
}

pub(super) fn eval_int_dot(
    a: &Value,
    b: &Value,
    acc: &Value,
    a_signed: bool,
    b_signed: bool,
) -> Result<Value, Stop> {
    let a = u32_word(a, "an signed dot operand")?;
    let b = u32_word(b, "an signed dot operand")?;
    let acc = i32_word(acc, "an signed dot accumulator")?;
    Ok(eval_int_dot_words(a, b, acc, a_signed, b_signed))
}

pub(super) fn eval_int_dot_words(
    a: u32,
    b: u32,
    acc: i32,
    a_signed: bool,
    b_signed: bool,
) -> Value {
    Value::Int(semantics::int_dot(a, b, acc, a_signed, b_signed))
}

pub(super) fn u32_word(value: &Value, what: &str) -> Result<u32, Stop> {
    u32::try_from(int_of(value, what)?).map_err(|_| mismatch(format!("{what} is not a u32 word")))
}

pub(super) fn i32_word(value: &Value, what: &str) -> Result<i32, Stop> {
    i32::try_from(int_of(value, what)?).map_err(|_| mismatch(format!("{what} that is not an i32")))
}

pub(super) fn eval_bitcast(value: Value, to: ScalarType, reference: bool) -> Result<Value, Stop> {
    match (value, to) {
        (Value::F32(x), ScalarType::U32) => Ok(Value::Int(i128::from(x.to_bits()))),
        // Reference mode holds an `f32` as an `f64` that is exact in `f32`.
        (Value::F64(x), ScalarType::U32) if reference => {
            Ok(Value::Int(i128::from((x as f32).to_bits())))
        }
        (Value::F64(x), ScalarType::U64) => Ok(Value::Int(i128::from(x.to_bits()))),
        (Value::Int(x), ScalarType::F32) => u32::try_from(x)
            .map(|bits| {
                let value = f32::from_bits(bits);
                if reference {
                    Value::F64(f64::from(value))
                } else {
                    Value::F32(value)
                }
            })
            .map_err(|_| mismatch("a bitcast to f32 needs a u32 word")),
        (Value::Int(x), ScalarType::F64) => u64::try_from(x)
            .map(|bits| Value::F64(f64::from_bits(bits)))
            .map_err(|_| mismatch("a bitcast to f64 needs a u64 word")),
        (other, _) => Err(mismatch(format!("a bitcast of {} to {to}", other.kind()))),
    }
}

pub(super) fn eval_float_from_bits(
    bits: &Value,
    format: FloatBits,
    reference: bool,
) -> Result<Value, Stop> {
    let bits = u32::try_from(int_of(bits, "float from bits")?)
        .map_err(|_| mismatch("float from bits needs a u32 word"))?;
    let value = semantics::float_from_bits(bits, format);
    Ok(if reference {
        Value::F64(f64::from(value))
    } else {
        Value::F32(value)
    })
}

pub(super) fn eval_float_to_bits(
    value: Value,
    format: FloatBits,
    reference: bool,
) -> Result<Value, Stop> {
    let value = match value {
        Value::F32(x) => x,
        Value::F64(x) if reference => {
            #[allow(
                clippy::cast_possible_truncation,
                reason = "reference mode holds an f32 in an f64"
            )]
            {
                x as f32
            }
        }
        other => {
            return Err(mismatch(format!(
                "float to bits needs an f32, got {}",
                other.kind()
            )));
        }
    };
    Ok(Value::Int(i128::from(semantics::float_to_bits(
        value, format,
    ))))
}

pub(super) fn eval_extract(vector: Value, lane: u8) -> Result<Value, Stop> {
    match vector {
        Value::Vector(lanes) => lanes
            .get(usize::from(lane))
            .cloned()
            .ok_or_else(|| mismatch(format!("lane {lane} is outside the vector"))),
        other => Err(mismatch(format!(
            "extract needs a vector, got {}",
            other.kind()
        ))),
    }
}

pub(super) fn eval_dot(a: Value, b: Value) -> Result<Value, Stop> {
    // Ascending lane order: one of the orders a native dot may take.
    let (Value::Vector(a), Value::Vector(b)) = (a, b) else {
        return Err(mismatch("dot needs two vectors of one width"));
    };
    if a.len() != b.len() || a.is_empty() {
        return Err(mismatch("dot needs two vectors of one width"));
    }
    let mut lanes = a.into_iter().zip(b);
    let (x, y) = lanes.next().ok_or_else(|| mismatch("a dot of no lanes"))?;
    let mut sum = arith(ArithOp::Mul, x, y)?;
    for (x, y) in lanes {
        sum = arith(ArithOp::Add, sum, arith(ArithOp::Mul, x, y)?)?;
    }
    Ok(sum)
}

pub(super) fn eval_mul_hi(x: &Value, y: &Value) -> Result<Value, Stop> {
    let x = int_of(x, "mul-hi")?;
    let y = int_of(y, "mul-hi")?;
    eval_mul_hi_ints(x, y)
}

pub(super) fn eval_mul_hi_ints(x: i128, y: i128) -> Result<Value, Stop> {
    let hi = if x >= 0 && y >= 0 {
        let prod = u128::try_from(x)
            .ok()
            .zip(u128::try_from(y).ok())
            .and_then(|(x, y)| x.checked_mul(y))
            .ok_or_else(|| overflow("mul-hi"))?;
        i128::try_from(prod >> 64).map_err(|_| overflow("mul-hi"))?
    } else {
        x.checked_mul(y).ok_or_else(|| overflow("mul-hi"))? >> 64
    };
    Ok(Value::Int(hi))
}

pub(super) fn eval_word(
    op: WordOp,
    carrier: ScalarType,
    x: &Value,
    y: &Value,
) -> Result<Value, Stop> {
    let x = int_of(x, "word")?;
    let y = int_of(y, "word")?;
    eval_word_ints(op, carrier, x, y)
}

pub(super) fn eval_word_ints(
    op: WordOp,
    carrier: ScalarType,
    x: i128,
    y: i128,
) -> Result<Value, Stop> {
    let result = semantics::word(op, carrier, x, y).map_err(|error| word_error("word", error))?;
    Ok(Value::Int(result))
}

pub(super) fn eval_overflows(
    op: WordOp,
    carrier: ScalarType,
    x: &Value,
    y: &Value,
) -> Result<Value, Stop> {
    let x = int_of(x, "overflows")?;
    let y = int_of(y, "overflows")?;
    eval_overflows_ints(op, carrier, x, y)
}

pub(super) fn eval_overflows_ints(
    op: WordOp,
    carrier: ScalarType,
    x: i128,
    y: i128,
) -> Result<Value, Stop> {
    let overflows =
        semantics::overflows(op, carrier, x, y).map_err(|error| word_error("overflows", error))?;
    Ok(Value::Bool(overflows))
}

fn word_error(context: &str, error: NumericError) -> Stop {
    // A negative shift count is a fault of the lane, as on a
    // device; anything else stops the run by name.
    match &error {
        NumericError::NegativeShift { .. } => Stop::Fault(FaultKind::Trap(error)),
        _ => numeric_error(context, error),
    }
}

pub(super) fn eval_decimal(op: DecimalOp, args: &[Value]) -> Result<Value, Stop> {
    match op {
        DecimalOp::Widen => {
            let raw = int_of(&args[0], "decimal widen")?;
            let raw =
                i64::try_from(raw).map_err(|_| mismatch("decimal widen needs an i64 mantissa"))?;
            Ok(Value::Decimal(decimal::widen(raw)))
        }
        DecimalOp::FromInt => {
            let raw = int_of(&args[0], "decimal from_int")?;
            Ok(Value::Decimal(decimal::from_integer(raw)))
        }
        DecimalOp::Add => Ok(Value::Decimal(decimal::add(
            dec_arg(&args[0])?,
            dec_arg(&args[1])?,
        ))),
        DecimalOp::Sub => Ok(Value::Decimal(decimal::sub(
            dec_arg(&args[0])?,
            dec_arg(&args[1])?,
        ))),
        DecimalOp::Mul => Ok(Value::Decimal(decimal::mul(
            dec_arg(&args[0])?,
            dec_arg(&args[1])?,
        ))),
        DecimalOp::Div => Ok(Value::Decimal(decimal::div(
            dec_arg(&args[0])?,
            dec_arg(&args[1])?,
        ))),
        DecimalOp::Neg => Ok(Value::Decimal(decimal::neg(dec_arg(&args[0])?))),
        DecimalOp::Sqrt => Ok(Value::Decimal(decimal::sqrt(dec_arg(&args[0])?))),
        DecimalOp::Compare(cmp) => Ok(Value::Bool(decimal::holds(
            cmp,
            dec_arg(&args[0])?,
            dec_arg(&args[1])?,
        ))),
        DecimalOp::IsBad => Ok(Value::Bool(decimal::is_bad(dec_arg(&args[0])?))),
        DecimalOp::Store => Ok(Value::Decimal(decimal::store(dec_arg(&args[0])?))),
        DecimalOp::ToInt { mode, to } => Ok(Value::Decimal(decimal::to_integer(
            dec_arg(&args[0])?,
            mode,
            to == ScalarType::U64,
        ))),
        DecimalOp::Mantissa(to) => {
            let raw = decimal::mantissa(dec_arg(&args[0])?);
            if to == ScalarType::I64 {
                Ok(Value::Int(i128::from(raw.cast_signed())))
            } else {
                Ok(Value::Int(i128::from(raw)))
            }
        }
    }
}

fn dec_arg(value: &Value) -> Result<decimal::Decimal, Stop> {
    match value {
        Value::Decimal(d) => Ok(*d),
        other => Err(mismatch(format!(
            "decimal operation expected decimal128, got {}",
            other.kind()
        ))),
    }
}

pub(super) fn compare(op: CompareOp, a: &Value, b: &Value) -> Result<bool, Stop> {
    let ordering = match (a, b) {
        (Value::Int(x), Value::Int(y)) => Some(x.cmp(y)),
        (Value::F32(x), Value::F32(y)) => x.partial_cmp(y),
        (Value::F64(x), Value::F64(y)) => x.partial_cmp(y),
        (
            Value::Bits {
                width: wa,
                value: x,
            },
            Value::Bits {
                width: wb,
                value: y,
            },
        ) if wa == wb => Some(semantics::bits_compare(*wa, *x, *y)),
        (Value::Bool(x), Value::Bool(y)) => {
            return match op {
                CompareOp::Eq => Ok(x == y),
                CompareOp::Ne => Ok(x != y),
                other => Err(mismatch(format!("bool {}", other.symbol()))),
            };
        }
        (a, b) => {
            return Err(mismatch(format!(
                "comparison of {} and {}",
                a.kind(),
                b.kind()
            )));
        }
    };
    // IEEE: with a NaN operand every comparison is false except `!=`.
    Ok(match ordering {
        None => op == CompareOp::Ne,
        Some(Ordering::Less) => matches!(op, CompareOp::Lt | CompareOp::Le | CompareOp::Ne),
        Some(Ordering::Equal) => matches!(op, CompareOp::Eq | CompareOp::Le | CompareOp::Ge),
        Some(Ordering::Greater) => matches!(op, CompareOp::Gt | CompareOp::Ge | CompareOp::Ne),
    })
}

/// Math through the host's `std`. The result is the reference for default-tier
/// tolerance (a result within the published bound of the exact value), **not**
/// a bit-exact claim: a device's `exp` or `sin` may differ in the last place.
pub(super) fn math(func: MathFn, args: &[Value]) -> Result<Value, Stop> {
    if args.len() != func.arity() {
        return Err(mismatch(format!(
            "{} takes {} arguments, got {}",
            func.name(),
            func.arity(),
            args.len()
        )));
    }
    if func == MathFn::PointwiseExtremum {
        return Ok(args[0].clone());
    }
    match args {
        [Value::F32(x)] if func == MathFn::SinCos => {
            let (sin, cos) = f64::from(*x).sin_cos();
            Ok(Value::Vector(vec![
                Value::F32(sin as f32),
                Value::F32(cos as f32),
            ]))
        }
        [Value::F64(x)] if func == MathFn::SinCos => {
            let (sin, cos) = x.sin_cos();
            Ok(Value::Vector(vec![Value::F64(sin), Value::F64(cos)]))
        }
        [Value::F32(x)] => math1_f32(func, *x).map(Value::F32),
        [Value::F64(x)] => math1_f64(func, *x).map(Value::F64),
        [Value::F32(x), Value::F32(y)] if func == MathFn::Pow => Ok(Value::F32(x.powf(*y))),
        [Value::F64(x), Value::F64(y)] if func == MathFn::Pow => Ok(Value::F64(x.powf(*y))),
        // `atan2(y, x)`: a binary32 pair is widened, as the host's scalar math
        // does, and the result rounded once.
        [Value::F32(y), Value::F32(x)] if func == MathFn::Atan2 => {
            Ok(Value::F32(f64::from(*y).atan2(f64::from(*x)) as f32))
        }
        [Value::F64(y), Value::F64(x)] if func == MathFn::Atan2 => Ok(Value::F64(y.atan2(*x))),
        // `hypot(y, x)`: a binary32 pair is widened, as the host's scalar math
        // does, and the result rounded once.
        [Value::F32(y), Value::F32(x)] if func == MathFn::Hypot => {
            Ok(Value::F32(f64::from(*y).hypot(f64::from(*x)) as f32))
        }
        [Value::F64(y), Value::F64(x)] if func == MathFn::Hypot => Ok(Value::F64(y.hypot(*x))),
        [Value::F32(x), Value::F32(y)] if func == MathFn::Fmod => Ok(Value::F32(x % y)),
        [Value::F64(x), Value::F64(y)] if func == MathFn::Fmod => Ok(Value::F64(x % y)),
        [Value::F32(x), Value::Int(k)] if func == MathFn::Ldexp => {
            let clamped = (*k).clamp(-4096, 4096) as std::ffi::c_int;
            // SAFETY: libm `ldexpf` is a pure scalar math function.
            Ok(Value::F32(unsafe { ldexpf(*x, clamped) }))
        }
        [Value::F64(x), Value::Int(k)] if func == MathFn::Ldexp => {
            let clamped = (*k).clamp(-4096, 4096) as std::ffi::c_int;
            // SAFETY: libm `ldexp` is a pure scalar math function.
            Ok(Value::F64(unsafe { ldexp(*x, clamped) }))
        }
        [Value::Int(x)] if func == MathFn::Abs => {
            let absolute = x.checked_abs().ok_or_else(|| overflow("abs"))?;
            in_envelope(absolute).map(Value::Int)
        }
        _ => Err(mismatch(format!(
            "{} of {}",
            func.name(),
            args.iter()
                .map(Value::kind)
                .collect::<Vec<_>>()
                .join(" and ")
        ))),
    }
}

unsafe extern "C" {
    fn erf(x: f64) -> f64;
    fn erff(x: f32) -> f32;
    fn ldexp(x: f64, exp: std::ffi::c_int) -> f64;
    fn ldexpf(x: f32, exp: std::ffi::c_int) -> f32;
}

macro_rules! math1_float {
    ($name:ident, $ty:ty, $erf:ident) => {
        fn $name(func: MathFn, x: $ty) -> Result<$ty, Stop> {
            Ok(match func {
                MathFn::Abs => x.abs(),
                MathFn::Floor => x.floor(),
                MathFn::Ceil => x.ceil(),
                MathFn::Trunc => x.trunc(),
                MathFn::Sqrt => x.sqrt(),
                MathFn::Rsqrt => 1.0 / x.sqrt(),
                MathFn::Exp => x.exp(),
                MathFn::Exp2 => x.exp2(),
                MathFn::Log => x.ln(),
                MathFn::Log2 => x.log2(),
                MathFn::Sin => x.sin(),
                MathFn::Cos => x.cos(),
                MathFn::Tanh => x.tanh(),
                // SAFETY: libm `erf` / `erff` are pure scalar math functions.
                MathFn::Erf => unsafe { $erf(x) },
                MathFn::PointwiseExtremum
                | MathFn::SinCos
                | MathFn::Pow
                | MathFn::Fmod
                | MathFn::Atan2
                | MathFn::Hypot
                | MathFn::Ldexp => {
                    return Err(Stop::Error(not_yet(format!("math {}", func.name()))));
                }
            })
        }
    };
}

math1_float!(math1_f32, f32, erff);
math1_float!(math1_f64, f64, erf);

#[cfg(test)]
#[path = "ops_test.rs"]
mod tests;
