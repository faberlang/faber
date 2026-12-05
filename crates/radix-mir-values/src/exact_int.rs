//! Exact bounded-integer evaluation and mixed numeric ordering for the MIR interpreter.
//!
//! Arithmetic entry points accept evaluated runner `Value`s, a MIR operator/result width, and a
//! source span. Bounded `Int`/`UInt` operands are widened to `i128`, then results are admitted only
//! in `[-2^63, 2^64 - 1]`. The width chooses the read carrier, not a second narrow range check;
//! slot conversion and policy enforcement belong to `store.rs` and the place-writing paths in
//! `lib.rs`/`value.rs`. An `Inf` width or a `Magnus` operand delegates to `inf.rs` before bounded
//! arithmetic, including that module's resource-ceiling failures.
//!
//! Division floors, remainder follows the divisor's sign, and nonnegative shift counts are not
//! masked. Signed bit operations use the infinite two's-complement interpretation embedded in
//! `i128`. Float and decimal comparisons avoid rounding an integer to binary64; decimal comparison
//! requires its positive power-of-ten scale from `decimal.rs`.
//!
//! `None` on the arithmetic dispatch APIs means an operand is outside the integer family, allowing
//! the caller to try another numeric path; `Some(Err(_))` means an applicable operation trapped.
//! NaN ordering also returns `None`, as documented on the comparison helpers. Failures carry
//! `RunnerError` and the supplied span; this module performs no I/O and emits no diagnostics itself.
//! Low-level floor helpers have stricter arithmetic preconditions than the dispatch APIs.

use super::RunnerError;
use crate::inf;
use crate::value::Value;
use radix_lexer::Span;
use radix_mir::MirBinOp;
use radix_runtime_contract::trap::text as trap_text;
use radix_types::NumericWidth;

/// Inclusive lower bound of bounded exact evaluation; unbounded `Magnus` values are exempt.
pub const EXACT_MIN: i128 = i64::MIN as i128;
/// Inclusive upper bound shared by bounded signed and unsigned expression results.
pub const EXACT_MAX: i128 = u64::MAX as i128;

/// Trap text for a zero divisor in an applicable integer operation.
const DIVISION: &str = trap_text::NUMERUS_DIVISION_FAILED;
/// Trap text for a shift count below zero; oversized positive counts use the rules below.
const NEGATIVE_SHIFT: &str = trap_text::NEGATIVE_SHIFT_COUNT;

/// Magnitude guard at `2^127`, beyond bounded integer carriers and the positive `i128` endpoint.
/// This also bounds float-to-integer casts in decimal comparison; the negative `i128` endpoint
/// itself is not strictly inside the guarded interval.
const F64_EXACT_LIMIT: f64 = 170_141_183_460_469_231_731_687_303_715_884_105_728.0;

/// Widen a bounded `Int` or `UInt` without loss; `None` includes `Magnus`, floats, and decimals.
pub fn int_value(value: &Value) -> Option<i128> {
    match value {
        Value::Int(v) => Some(i128::from(*v)),
        Value::UInt(v) => Some(i128::from(*v)),
        _ => None,
    }
}

/// Choose a bounded runner carrier, or `None` outside `EXACT_MIN` through `EXACT_MAX`.
///
/// Negative values always use `Int`, even with `U64` width. Nonnegative `U64` results use `UInt`;
/// other widths prefer `Int` and use `UInt` above `i64::MAX`. Narrow widths do not constrain the
/// mathematical value here, and `Inf` does not bypass this helper's bounded range check.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // value is in 0..=u64::MAX here
pub fn exact_carrier(value: i128, width: NumericWidth) -> Option<Value> {
    if !(EXACT_MIN..=EXACT_MAX).contains(&value) {
        return None;
    }
    Some(match i64::try_from(value) {
        Ok(v) if v < 0 || width != NumericWidth::U64 => Value::Int(v),
        _ => Value::UInt(value as u64),
    })
}

/// Choose a bounded runner carrier when `value` fits `[i64::MIN, u64::MAX]`,
/// or canonical `Value::Magnus` when it overflows the 64-bit carrier range (#5622).
pub fn exact_carrier_or_magnus(value: i128, width: NumericWidth) -> Value {
    if let Some(carrier) = exact_carrier(value, width) {
        carrier
    } else {
        inf::from_magnus(handroll::Magnus::from_i128(value))
    }
}

/// Divide toward negative infinity rather than Rust's truncation toward zero.
///
/// # Panics
///
/// Panics for a zero divisor or `i128::MIN / -1`. Bounded runner carriers cannot reach the latter;
/// wider callers must establish that the quotient is representable.
pub fn floor_div(a: i128, b: i128) -> i128 {
    let quotient = a / b;
    if a % b != 0 && ((a < 0) != (b < 0)) {
        quotient - 1
    } else {
        quotient
    }
}

/// Compute the divisor-signed remainder as `a - b * floor_div(a, b)`.
///
/// Callers must ensure the quotient, product, and subtraction fit `i128`. Bounded runner operands
/// satisfy the intermediate-size requirement; arbitrary decimal intermediates need more care.
///
/// # Panics
///
/// Panics for a zero divisor or an unrepresentable quotient; intermediate overflow also panics
/// when overflow checks are enabled. Use `floor_rem_checked` when the product could overflow.
pub fn floor_rem(a: i128, b: i128) -> i128 {
    a - b * floor_div(a, b)
}

/// Floor remainder without the `b * floor_div` product: safe for any `i128`
/// operands (`MIN % -1` is `0`). Callers must supply nonzero `b`; this is not validated, and a zero
/// divisor currently produces the fallback zero rather than an error.
pub fn floor_rem_checked(a: i128, b: i128) -> i128 {
    let r = a.checked_rem(b).unwrap_or(0);
    if r != 0 && ((r < 0) != (b < 0)) {
        r + b
    } else {
        r
    }
}

/// Apply Rust's float remainder, then add the divisor once when the remainder signs disagree.
///
/// A zero remainder receives the divisor's sign. This helper does not reject zero or infinite
/// divisors, NaNs, or non-finite dividends; it returns the result of the remainder and correction
/// operations, not a `RunnerError`. Callers that require a trap must check inputs separately.
pub fn float_floor_rem(a: f64, b: f64) -> f64 {
    let r = a % b;
    if r == 0.0 {
        0.0_f64.copysign(b)
    } else if (r < 0.0) != (b < 0.0) {
        r + b
    } else {
        r
    }
}

/// Multiply by `2^count` for nonnegative counts; `None` for an overflowing intermediate or a
/// nonzero operand shifted by more than 64. Final bounded-range admission happens separately.
/// Zero remains zero for any count; the caller rejects negative counts before reaching this.
fn shift_left(value: i128, count: i128) -> Option<i128> {
    if value == 0 {
        return Some(0);
    }
    if count > 64 {
        return None;
    }
    value.checked_mul(1i128 << count)
}

/// Arithmetic right shift for a nonnegative count, saturating to the sign extension at 127 bits.
/// Avoids Rust's oversized-shift behavior while retaining floor division by powers of two.
fn shift_right(value: i128, count: i128) -> i128 {
    if count >= 127 {
        if value < 0 { -1 } else { 0 }
    } else {
        value >> count
    }
}

/// Evaluate bounded operands in the wider intermediate domain, before final range admission.
/// `Ok(None)` means the intermediate cannot be represented or a nonzero left shift is too large;
/// `Ok(Some(_))` can still lie outside the bounded exact range. Zero division, negative shifts,
/// and non-integer operators return `RunnerError`. Inputs must originate as bounded carriers.
/// This helper is used only after dispatch has widened `Int`/`UInt`: that bound makes floor
/// division and its remainder product fit `i128`, even though a result can exceed `EXACT_MAX`.
fn exact_op(op: MirBinOp, a: i128, b: i128, span: Span) -> Result<Option<i128>, RunnerError> {
    let division = || RunnerError::internal(span, DIVISION);
    let value = match op {
        MirBinOp::Add => a.checked_add(b),
        MirBinOp::Sub => a.checked_sub(b),
        MirBinOp::Mul => a.checked_mul(b),
        MirBinOp::Div | MirBinOp::Mod if b == 0 => return Err(division()),
        MirBinOp::Div => Some(floor_div(a, b)),
        MirBinOp::Mod => Some(floor_rem(a, b)),
        MirBinOp::BitAnd => Some(a & b),
        MirBinOp::BitOr => Some(a | b),
        MirBinOp::BitXor => Some(a ^ b),
        MirBinOp::Shl | MirBinOp::Shr if b < 0 => {
            return Err(RunnerError::internal(span, NEGATIVE_SHIFT));
        }
        MirBinOp::Shl => shift_left(a, b),
        MirBinOp::Shr => Some(shift_right(a, b)),
        _ => return Err(RunnerError::internal(span, "invalid integer operator")),
    };
    Ok(value)
}

/// Execute one exact integer binary operation on two integer carriers.
///
/// `None` when either operand is not an integer carrier, so the caller can try float/decimal
/// handling. `Inf` width or either `Magnus` operand selects bignum evaluation, whose result may
/// canonicalize back to a small carrier. Otherwise success proves bounded exact-range admission,
/// not that a narrow destination slot can store the result.
///
/// # Errors
///
/// An applicable operation returns `Some(Err(_))` for bounded overflow, division by zero, a negative
/// shift, an invalid operator, or a delegated bignum resource failure. Errors use `span`.
pub fn exact_int_binop(
    left: &Value,
    right: &Value,
    op: MirBinOp,
    width: NumericWidth,
    span: Span,
) -> Option<Result<Value, RunnerError>> {
    if width == NumericWidth::Inf
        || width.is_wide_int()
        || matches!((left, right), (Value::Magnus(_), _) | (_, Value::Magnus(_)))
    {
        return Some(inf::binop(
            op,
            &inf::to_magnus(left)?,
            &inf::to_magnus(right)?,
            span,
        ));
    }
    let (a, b) = (int_value(left)?, int_value(right)?);
    Some(match exact_op(op, a, b, span) {
        Err(err) => Err(err),
        Ok(Some(value)) => Ok(exact_carrier_or_magnus(value, width)),
        Ok(None) => inf::binop(
            op,
            &handroll::Magnus::from_i128(a),
            &handroll::Magnus::from_i128(b),
            span,
        ),
    })
}

/// Negate an integer exactly across arbitrary static widths (#5622).
/// `None` means a non-integer carrier; overflow beyond 64 bits promotes to `Magnus`
/// until the destination store enforces width/policy.
pub fn exact_neg(
    value: &Value,
    width: NumericWidth,
    _span: Span,
) -> Option<Result<Value, RunnerError>> {
    if width == NumericWidth::Inf || width.is_wide_int() || matches!(value, Value::Magnus(_)) {
        return Some(Ok(inf::neg(&inf::to_magnus(value)?)));
    }
    let a = int_value(value)?;
    Some(Ok(exact_carrier_or_magnus(-a, width)))
}

/// Compute infinite two's-complement complement as `-x - 1` across arbitrary widths (#5622).
/// `None` means a non-integer carrier; overflow beyond 64 bits promotes to `Magnus`
/// until the destination store enforces width/policy.
pub fn exact_bitnot(
    value: &Value,
    width: NumericWidth,
    _span: Span,
) -> Option<Result<Value, RunnerError>> {
    if width == NumericWidth::Inf || width.is_wide_int() || matches!(value, Value::Magnus(_)) {
        return Some(Ok(inf::bit_not(&inf::to_magnus(value)?)));
    }
    let a = int_value(value)?;
    Some(Ok(exact_carrier_or_magnus(-a - 1, width)))
}

/// Compare a bounded runner integer with binary64 without first rounding the integer.
///
/// The `i128` input is a widened bounded carrier, not an arbitrary full-range `i128`; in particular
/// the magnitude guard assumes it is strictly greater than `-2^127`. `None` means NaN. Infinities
/// sort outside all admitted integers, and fractional parts break ties with the float's integral
/// part, preserving distinctions above binary64's exact-integer precision.
pub fn cmp_int_float(int: i128, float: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering;
    if float.is_nan() {
        return None;
    }
    if float >= F64_EXACT_LIMIT {
        return Some(Ordering::Less);
    }
    if float <= -F64_EXACT_LIMIT {
        return Some(Ordering::Greater);
    }
    let whole = float.trunc();
    // `whole` is integral and inside the i128 range, so the cast is exact.
    #[allow(clippy::cast_possible_truncation)]
    let whole_int = whole as i128;
    match int.cmp(&whole_int) {
        Ordering::Equal => {
            let fraction = float - whole;
            Some(if fraction > 0.0 {
                Ordering::Less
            } else if fraction < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            })
        }
        other => Some(other),
    }
}

/// Compare bounded integers, bignums, and floats without lossy integer-to-float coercion.
/// `None` means a NaN or an unsupported carrier, including decimals; callers handle decimal
/// scaling separately. Equal-family pairs are supported as well as mixed pairs.
pub fn cmp_numeric(left: &Value, right: &Value) -> Option<std::cmp::Ordering> {
    match (left, right) {
        // Route bignums before bounded extraction, which intentionally does not accept Magnus.
        (Value::Magnus(a), Value::Float(b)) => inf::cmp_magnus_float(a, *b),
        (Value::Float(a), Value::Magnus(b)) => {
            inf::cmp_magnus_float(b, *a).map(std::cmp::Ordering::reverse)
        }
        (Value::Magnus(_), _) | (_, Value::Magnus(_)) => {
            Some(inf::to_magnus(left)?.cmp(&inf::to_magnus(right)?))
        }
        (Value::Float(a), Value::Float(b)) => a.partial_cmp(b),
        (Value::Float(a), other) => {
            cmp_int_float(int_value(other)?, *a).map(std::cmp::Ordering::reverse)
        }
        (other, Value::Float(b)) => cmp_int_float(int_value(other)?, *b),
        (a, b) => Some(int_value(a)?.cmp(&int_value(b)?)),
    }
}

/// Compare decimal `scaled / scale` with binary64 without converting the decimal to float.
///
/// `scale` must be a positive power of ten fitting `i128`; floor-remainder intermediates must also
/// fit `i128` as required by `floor_rem`. Callers obtain the scale from `decimal::pow10`.
/// `None` means NaN. Matching integral parts are resolved by an exact binary-fraction comparison,
/// using a two-word product only when bit-length bounds show it is necessary. The magnitude guard
/// treats all floats at or below `-2^127` as strictly smaller, so exact endpoint equality with
/// `scaled == i128::MIN` and `scale == 1` is not represented. The `decimal_comparison` caller in
/// `lib.rs` passes intermediates without checking the floor-remainder product's range. Reachability
/// of every problematic full-range intermediate from validated source is not verified.
///
/// # Panics
///
/// A zero scale panics in division; overflowing floor-remainder intermediates can panic with
/// overflow checks enabled. Scale validity is an input invariant, not checked here.
pub fn cmp_scaled_float(scaled: i128, scale: i128, float: f64) -> Option<std::cmp::Ordering> {
    use std::cmp::Ordering;
    if float.is_nan() {
        return None;
    }
    if float >= F64_EXACT_LIMIT {
        return Some(Ordering::Less);
    }
    if float <= -F64_EXACT_LIMIT {
        return Some(Ordering::Greater);
    }
    // `float - floor` is exact only for a non-negative float, so a negative
    // comparison runs mirrored.
    if float < 0.0
        && let Some(negated) = scaled.checked_neg()
    {
        return cmp_scaled_float(negated, scale, -float).map(std::cmp::Ordering::reverse);
    }
    let floor = float.floor();
    let fraction = float - floor; // exact, in [0, 1)
    #[allow(clippy::cast_possible_truncation)]
    // `floor` is bounded by the F64_EXACT_LIMIT guard above
    let whole = floor as i128;
    let (quotient, remainder) = (floor_div(scaled, scale), floor_rem(scaled, scale));
    match quotient.cmp(&whole) {
        Ordering::Equal => {}
        other => return Some(other),
    }
    // Same integer part: compare remainder / scale with the float's fraction.
    if fraction == 0.0 {
        return Some(if remainder == 0 {
            Ordering::Equal
        } else {
            Ordering::Greater
        });
    }
    if remainder == 0 {
        return Some(Ordering::Less);
    }
    // fraction = mantissa * 2^-shift exactly, with mantissa < 2^53.
    let bits = fraction.to_bits();
    let exponent = i32::try_from((bits >> 52) & 0x7ff).unwrap_or(0);
    let (mantissa, shift) = if exponent == 0 {
        (u128::from(bits & ((1 << 52) - 1)), 1074_u32)
    } else {
        (
            u128::from((bits & ((1 << 52) - 1)) | (1 << 52)),
            u32::try_from(1075 - exponent).unwrap_or(0),
        )
    };
    // remainder * 2^shift against mantissa * scale, both positive.
    let remainder = remainder.unsigned_abs();
    let scale = scale.unsigned_abs();
    let left_bits = (128 - remainder.leading_zeros()) + shift;
    let right_bits = (128 - mantissa.leading_zeros()) + (128 - scale.leading_zeros());
    // The product has `right_bits` or `right_bits - 1` bits.
    if left_bits > right_bits {
        return Some(Ordering::Greater);
    }
    if left_bits + 1 < right_bits {
        return Some(Ordering::Less);
    }
    // Within one bit of each other, both fit 256 bits.
    Some(wide_shl(remainder, shift).cmp(&wide_mul(mantissa, scale)))
}

/// `value << shift` as a 256-bit `(high, low)` pair, ordered lexicographically as unsigned words.
/// The caller guarantees the result fits, including that a shift above 128 leaves at most 128
/// high-word bits. This is a comparison intermediate, not another runtime integer carrier.
fn wide_shl(value: u128, shift: u32) -> (u128, u128) {
    match shift {
        0 => (0, value),
        1..=127 => (value >> (128 - shift), value << shift),
        128 => (value, 0),
        _ => (value << (shift - 128), 0),
    }
}

/// `a * b` as a 256-bit `(high, low)` pair, without discarding the cross-product carries.
fn wide_mul(a: u128, b: u128) -> (u128, u128) {
    // Splitting at 64 bits keeps each partial product in u128. A carry from adding cross products
    // contributes at bit 192; the later low-word carry contributes at bit 128.
    const MASK: u128 = u64::MAX as u128;
    let (a_hi, a_lo) = (a >> 64, a & MASK);
    let (b_hi, b_lo) = (b >> 64, b & MASK);
    let low = a_lo * b_lo;
    let mid1 = a_hi * b_lo;
    let mid2 = a_lo * b_hi;
    let high = a_hi * b_hi;
    let (mid, carry) = mid1.overflowing_add(mid2);
    let (low_sum, carry_low) = low.overflowing_add(mid << 64);
    let high = high + (mid >> 64) + (u128::from(carry) << 64) + u128::from(carry_low);
    (high, low_sum)
}
