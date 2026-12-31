//! Exact unbounded-integer arithmetic and carrier normalization for the MIR runner.
//!
//! `exact_int` selects these operations from MIR numeric widths; conversion code in
//! `conversio/inf.rs` and `conversio/scalar.rs` handles text, bytes and explicit conversions.
//! This module receives owned or borrowed `Magnus` integers, not MIR arenas. Results normalized
//! by `from_magnus` use [`Value::Int`] when they fit `i64`, then [`Value::UInt`] when they fit
//! `u64`, and otherwise [`Value::BigInt`]. That preference is not a rule for all runner integers:
//! width-specific wrapping/saturating helpers below retain their word carriers instead.
//! `from_magnus` normalizes representation but does not enforce a size limit.
//!
//! Addition and subtraction check result size after computing it; multiplication and left shift
//! use bounded `Magnus` operations, with a separate schoolbook-work check for multiplication.
//! Other helpers do not all check these ceilings. The text-conversion path and MIR `inf`
//! constants (literal evaluation and switch-case comparison) use the separate digit ceiling
//! exported here. These are runner resource policies, not numeric-width limits
//! or a guarantee that every allocation failure becomes a diagnostic.
//!
//! Fallible helpers return [`RunnerError`] at the supplied source span for invalid operations,
//! zero divisors, negative shift counts or detected resource exhaustion. They do not report
//! diagnostics directly, perform I/O or mutate interpreter frames. Comparison and conversion
//! helpers below preserve exact integer information until a float result is explicitly requested.
//! A `Value::Int` can also hold a scaled decimal elsewhere in the interpreter; callers must use
//! semantic type information before treating any such carrier as an ordinary integer here.

use crate::RunnerError;
use crate::exact_int::int_value;
use crate::value::Value;
use handroll::{Magnus, MagnusError};
use radix_lexer::Span;
use radix_mir_core::MirBinOp;
use radix_runtime_contract::trap::text as trap_text;
use radix_types::NumericWidth;
use std::cmp::Ordering;
use std::rc::Rc;

/// Maximum magnitude bit length accepted by the size-checked arithmetic paths.
///
/// Equality with this ceiling is allowed. `2^31` bits occupy 256 MiB of magnitude storage before
/// allocation overhead and intermediate values; this is not a bound on total process memory.
/// Helpers such as `from_magnus` do not apply this check. Refusals use
/// [`RUNNER_ISSUE_INF_SIZE_EXHAUSTED`], not a bounded-integer overflow issue.
pub const RUNNER_INF_BIT_CEILING: u64 = 1 << 31;

/// Maximum product of operand limb counts accepted by `binop` multiplication.
///
/// Each limb is 32 magnitude bits. The check uses saturating multiplication and refuses work
/// strictly above this value before invoking `Magnus::mul_within`, even if the result would fit
/// the bit ceiling. This is an operation-count policy, not a measured execution-time guarantee.
pub const RUNNER_INF_MUL_WORK_CEILING: u64 = 1 << 27;

/// Maximum sign-stripped token byte length accepted by the text-to-`inf` conversion path.
///
/// That path removes one leading sign and checks this limit before parsing, for every supported
/// radix. For valid ASCII decimal input, bytes equal digits. Decimal parsing repeatedly multiplies
/// a growing magnitude, so the bit ceiling alone would permit excessive quadratic work. The
/// compile-time assertion below checks a decimal-work estimate against
/// [`RUNNER_INF_MUL_WORK_CEILING`]; it does not time the parser.
pub const RUNNER_INF_PARSE_DIGIT_CEILING: usize = 1 << 17;

/// Estimate decimal parsing work for the compile-time digit-ceiling assertion.
///
/// There is one multiply per nine-digit chunk; the magnitude grows toward
/// `digits * log2(10) / 32` limbs. Half the final length approximates average work, with 3.33
/// bounding `log2(10)`. This is an estimate of limb work for decimal chunk parsing, not a bound
/// covering every parser implementation or radix. Only the small configured ceiling is passed
/// here; arbitrary `u64` inputs could overflow the unchecked products.
const fn parse_work(digits: u64) -> u64 {
    let chunks = digits.div_ceil(9);
    let limbs = (digits * 333).div_ceil(100 * 32);
    chunks * limbs / 2
}

const _: () =
    assert!(parse_work(RUNNER_INF_PARSE_DIGIT_CEILING as u64) <= RUNNER_INF_MUL_WORK_CEILING);

/// Stable `RunnerError::issue` used for detected integer size, work and parse-length exhaustion.
///
/// Such errors carry an `operation` argument identifying the refused work. Domain errors such
/// as division by zero use the ordinary arithmetic error path instead.
pub const RUNNER_ISSUE_INF_SIZE_EXHAUSTED: &str = "runner_inf_size_exhausted";

// Keep arithmetic domain failures separate from resource exhaustion: callers use the latter's
// structured issue to refuse work rather than treating it as an ordinary conversion failure.
const DIVISION: &str = trap_text::NUMERUS_DIVISION_FAILED;
const NEGATIVE_SHIFT: &str = trap_text::NEGATIVE_SHIFT_COUNT;

/// Construct a bit-size/addressability fault with the caller's span and operation argument.
///
/// This only constructs an error; it neither emits a diagnostic nor attempts allocation recovery.
pub fn exhausted(span: Span, operation: &str) -> RunnerError {
    let mut error = RunnerError::internal_with_issue(
        span,
        format!(
            "inf size exhausted in {operation}: the value would exceed the runner ceiling of \
             {RUNNER_INF_BIT_CEILING} bits"
        ),
        RUNNER_ISSUE_INF_SIZE_EXHAUSTED,
    );
    error
        .args
        .push(("operation".to_owned(), operation.to_owned()));
    error
}

/// Construct a multiplication-work fault, preserving the size-fault issue identity.
///
/// Distinct text explains why a product can be refused even below the bit ceiling.
fn exhausted_work(span: Span) -> RunnerError {
    let mut error = RunnerError::internal_with_issue(
        span,
        format!(
            "inf size exhausted in multiplication: the work exceeds the runner ceiling of \
             {RUNNER_INF_MUL_WORK_CEILING} limb products"
        ),
        RUNNER_ISSUE_INF_SIZE_EXHAUSTED,
    );
    error
        .args
        .push(("operation".to_owned(), "multiplication".to_owned()));
    error
}

/// Copy any integer carrier into an owned exact integer; return `None` for every other value.
///
/// A large carrier's magnitude is cloned, not shared. No type-table lookup or resource check is
/// performed, so the caller decides whether a decimal or other carrier is semantically an integer.
pub fn to_magnus(value: &Value) -> Option<Magnus> {
    match value {
        Value::Int(v) => Some(Magnus::from_i64(*v)),
        Value::UInt(v) => Some(Magnus::from_u64(*v)),
        Value::BigInt(v) => Some((**v).clone()),
        _ => None,
    }
}

/// Consume an exact integer and choose its canonical runner carrier, signed before unsigned.
///
/// Values outside both 64-bit ranges are wrapped in `Rc`. Zero and positive values through
/// `i64::MAX` therefore use the signed carrier, regardless of an input's previous representation.
/// This does not check a resource ceiling; a size-limited producer must check before calling it.
pub fn from_magnus(value: Magnus) -> Value {
    if let Some(v) = value.to_i64() {
        return Value::Int(v);
    }
    if let Some(v) = value.to_u64() {
        return Value::UInt(v);
    }
    Value::BigInt(Rc::new(value))
}

/// Translate arithmetic domain errors and resource failures without losing their source span.
///
/// Only ceiling/addressability failures receive the resource issue and `operation` argument;
/// the remaining `Magnus` errors become ordinary runner errors with class-specific text.
fn arithmetic_error(error: MagnusError, span: Span, operation: &str) -> RunnerError {
    match error {
        MagnusError::DivisionByZero => RunnerError::internal(span, DIVISION),
        MagnusError::NegativeShift => RunnerError::internal(span, NEGATIVE_SHIFT),
        MagnusError::NegativeExponent => {
            RunnerError::internal(span, "potentia exponent must not be negative")
        }
        MagnusError::CeilingExceeded | MagnusError::Unrepresentable => exhausted(span, operation),
        MagnusError::NotFinite | MagnusError::Malformed => {
            RunnerError::internal(span, "inf arithmetic operand is not an integer")
        }
    }
}

/// Magnitude storage length in 32-bit limbs, excluding any sign-extension limb.
fn limbs(value: &Magnus) -> u64 {
    value.bit_len().div_ceil(32)
}

/// Evaluate one integer arithmetic, bitwise or shift operator and normalize the result.
///
/// Division floors, remainder follows that division, shifts are not masked, and bitwise operations
/// use infinite two's complement. Comparison and logical MIR operators are not handled here.
/// A right count beyond `u64` is replaced by `u64::MAX`, saturating to zero or negative one for
/// addressable inputs. Inputs are not revalidated against the bit ceiling.
///
/// # Errors
///
/// Returns an ordinary runner error for an unsupported operator, zero divisor or negative shift
/// count. Addition/subtraction result size, multiplication work/result size, and nonzero left-shift
/// size/addressability failures return the resource issue. Addition/subtraction allocate the exact
/// result before checking its length; multiplication and left shift use preallocation guards.
/// Bitwise operations have no ceiling check. Allocation failure is not translated into a
/// `RunnerError` by this wrapper.
pub fn binop(op: MirBinOp, a: &Magnus, b: &Magnus, span: Span) -> Result<Value, RunnerError> {
    let grew = |value: Magnus, operation: &str| {
        if value.exceeds_ceiling(RUNNER_INF_BIT_CEILING) {
            Err(exhausted(span, operation))
        } else {
            Ok(from_magnus(value))
        }
    };
    match op {
        MirBinOp::Add => grew(a + b, "addition"),
        MirBinOp::Sub => grew(a - b, "subtraction"),
        MirBinOp::Mul => {
            if limbs(a).saturating_mul(limbs(b)) > RUNNER_INF_MUL_WORK_CEILING {
                return Err(exhausted_work(span));
            }
            a.mul_within(b, RUNNER_INF_BIT_CEILING)
                .map(from_magnus)
                .map_err(|error| arithmetic_error(error, span, "multiplication"))
        }
        MirBinOp::Div => a
            .div_floor(b)
            .map(from_magnus)
            .map_err(|error| arithmetic_error(error, span, "division")),
        MirBinOp::Mod => a
            .mod_floor(b)
            .map(from_magnus)
            .map_err(|error| arithmetic_error(error, span, "remainder")),
        MirBinOp::BitAnd => Ok(from_magnus(a.bit_and(b))),
        MirBinOp::BitOr => Ok(from_magnus(a.bit_or(b))),
        MirBinOp::BitXor => Ok(from_magnus(a.bit_xor(b))),
        MirBinOp::Shl | MirBinOp::Shr if b.is_negative() => {
            Err(RunnerError::internal(span, NEGATIVE_SHIFT))
        }
        MirBinOp::Shl => shift_left(a, b, span),
        MirBinOp::Shr => Ok(from_magnus(a.shr(b.to_u64().unwrap_or(u64::MAX)))),
        _ => Err(RunnerError::internal(span, "invalid integer operator")),
    }
}

/// Shift a magnitude left after `binop` has rejected negative counts.
///
/// Zero stays zero for arbitrarily large nonnegative counts; a nonzero operand must have a count
/// representable in `u64` and a result fitting the bit ceiling, or a resource error is returned.
fn shift_left(a: &Magnus, count: &Magnus, span: Span) -> Result<Value, RunnerError> {
    if a.is_zero() {
        return Ok(Value::Int(0));
    }
    // A huge count need not be materialized: every nonzero result would exceed the bit ceiling.
    let Some(count) = count.to_u64() else {
        return Err(exhausted(span, "shift"));
    };
    a.shl_within(count, RUNNER_INF_BIT_CEILING)
        .map(from_magnus)
        .map_err(|error| arithmetic_error(error, span, "shift"))
}

/// Return exact unary negation in canonical form, without a ceiling check.
/// The magnitude bit length is unchanged, but normalization may select a different carrier.
pub fn neg(value: &Magnus) -> Value {
    from_magnus(-value)
}

/// Return infinite-two's-complement `∼x`, or `-x - 1`, without a ceiling check.
/// Unlike negation, this can increase magnitude bit length; it remains exact rather than wrapping
/// to a declared word width.
pub fn bit_not(value: &Magnus) -> Value {
    from_magnus(value.bit_not())
}

/// Compare integer carriers with exact relative tolerance `10^9 * |a - b| <= max(|a|, |b|)`.
///
/// Returns `None` if either value is not an integer carrier; callers can then select another
/// numeric comparison. Bounded and unbounded pairs use the same rule. The `Magnus` fallback
/// allocates exact intermediates without applying the arithmetic resource ceilings.
pub fn fuzzy_equal(a: &Value, b: &Value) -> Option<bool> {
    const SCALE: i128 = 1_000_000_000;
    if let (Some(x), Some(y)) = (int_value(a), int_value(b)) {
        // |x - y| < 2^65 and SCALE < 2^30, so the product fits `i128`.
        return Some(SCALE * (x - y).abs() <= x.abs().max(y.abs()));
    }
    let (x, y) = (to_magnus(a)?, to_magnus(b)?);
    let scaled = (&(&x - &y).abs()) * Magnus::from_i128(SCALE);
    Some(scaled <= x.abs().max(y.abs()))
}

/// Compare an integer exactly against an `f64`, without rounding the integer to floating point.
///
/// Positive/negative infinity sort above/below every integer. `None` denotes an unordered NaN
/// (or a failed `Magnus::from_f64` conversion of the truncated finite operand). No ceiling check
/// is applied to the temporary integer.
pub fn cmp_magnus_float(integer: &Magnus, float: f64) -> Option<Ordering> {
    if float.is_nan() {
        return None;
    }
    if float == f64::INFINITY {
        return Some(Ordering::Less);
    }
    if float == f64::NEG_INFINITY {
        return Some(Ordering::Greater);
    }
    // Compare the integral part exactly, then use the fractional sign only to break equality.
    let whole = Magnus::from_f64(float.trunc()).ok()?;
    Some(match integer.cmp(&whole) {
        Ordering::Equal => {
            let fraction = float - float.trunc();
            if fraction > 0.0 {
                Ordering::Less
            } else if fraction < 0.0 {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        }
        other => other,
    })
}

/// Compare an integer with the decimal rational `scaled / scale` using an exact product.
///
/// The caller supplies a positive scale, normally a power of ten from the decimal width; that
/// precondition is not checked here. The product is not checked against the resource ceilings.
pub fn cmp_magnus_scaled(integer: &Magnus, scaled: i128, scale: i128) -> Ordering {
    (integer * Magnus::from_i128(scale)).cmp(&Magnus::from_i128(scaled))
}

/// Keep 53 leading magnitude bits, rounding to odd when any lower bits are discarded.
///
/// A subsequent nearest-even `f32` conversion then avoids the double rounding of two
/// nearest-even conversions. Values of at most 53 bits are exact; magnitudes longer than
/// 1024 bits become signed infinity. This intermediate is not a nearest-even `f64` result.
fn to_f64_round_to_odd(value: &Magnus) -> f64 {
    let len = value.bit_len();
    if len <= 53 {
        return value.to_f64();
    }
    let sign = if value.is_negative() { -1.0 } else { 1.0 };
    if len > 1024 {
        return sign * f64::INFINITY;
    }
    let drop = len - 53;
    let magnitude = value.abs();
    let top = magnitude.shr(drop);
    let sticky = top.shl(drop).map_or(true, |rebuilt| rebuilt != magnitude);
    let mut mantissa = top.to_u64().unwrap_or(0);
    // Retain evidence of all discarded bits so a later f32 tie is resolved in the right direction.
    if sticky {
        mantissa |= 1;
    }
    // `drop <= 971`: the scale is a finite power of two, and the product is
    // exact (`mantissa < 2^53`).
    #[allow(clippy::cast_precision_loss)]
    let scaled = mantissa as f64 * f64::from_bits((1023 + drop) << 52);
    sign * scaled
}

/// Produce the runner's `f64` carrier for an integer-to-float conversion.
///
/// `F32` and `BF16` both round through `f32`, using a round-to-odd intermediate to avoid double
/// rounding. `F16` only applies the overflow boundary at magnitude 65520 and otherwise returns
/// the exact integer as `f64`; this helper does not quantize finite results to `f16` or `bf16`
/// precision. Other widths, including `F64`, use `Magnus::to_f64` (nearest-even, overflowing to
/// signed infinity). Callers are responsible for selecting a floating width.
pub fn to_float(value: &Magnus, width: NumericWidth) -> f64 {
    match width {
        NumericWidth::F32 | NumericWidth::BF16 => {
            #[allow(clippy::cast_possible_truncation)]
            let narrowed = to_f64_round_to_odd(value) as f32;
            f64::from(narrowed)
        }
        NumericWidth::F16 => {
            if value.abs().to_u64().is_none_or(|v| v >= 65_520) {
                return if value.is_negative() {
                    f64::NEG_INFINITY
                } else {
                    f64::INFINITY
                };
            }
            value.to_f64()
        }
        _ => value.to_f64(),
    }
}

/// Reduce modulo the bounded integer width's power of two, reinterpreting its sign bit if signed.
///
/// The result uses `UInt` at `U64` and `Int` at smaller word widths, not `from_magnus`'s signed
/// preference. Widths without an `integer_range` return an unchanged, canonically carried copy
/// rather than an error. No magnitude ceiling is checked. Current bounded widths are at most
/// 64 bits, so their inclusive range size and sign reinterpretation fit the `i128` intermediates.
pub fn wrap_to_width(value: &Magnus, width: NumericWidth) -> Value {
    if width.is_wide_int() {
        return from_magnus(width.wrap_magnus(value).unwrap_or_else(|| value.clone()));
    }
    let Some((lo, hi)) = width.integer_range() else {
        return from_magnus(value.clone());
    };
    let bits = (hi - lo + 1).trailing_zeros();
    let mask = if bits >= 128 {
        u128::MAX
    } else {
        (1_u128 << bits) - 1
    };
    let low = value.low_u128_wrapping() & mask;
    // Unsigned widths hold `low` as it is; signed widths reinterpret the top
    // bit as the sign.
    let reduced = if lo < 0 && low >> (bits - 1) == 1 {
        #[allow(clippy::cast_possible_wrap)]
        let signed = low as i128;
        signed - (1_i128 << bits)
    } else {
        #[allow(clippy::cast_possible_wrap)]
        let unsigned = low as i128;
        unsigned
    };
    crate::value::modular_word_result(reduced, width)
}

/// Clamp to a bounded integer width and return its saturating-word carrier.
///
/// A magnitude outside `i128` clamps by sign without narrowing first. Bounded outputs use `UInt`
/// at `U64`, `Int` at smaller word widths, and canonical `from_magnus` at wide widths (`> 64`).
/// Non-fixed widths return an unchanged, canonically carried copy.
pub fn clamp_to_width(value: &Magnus, width: NumericWidth) -> Value {
    if width.is_wide_int() {
        return from_magnus(width.clamp_magnus(value).unwrap_or_else(|| value.clone()));
    }
    let Some((lo, hi)) = width.integer_range() else {
        return from_magnus(value.clone());
    };
    let clamped = match value.to_i128() {
        Some(exact) => exact.clamp(lo, hi),
        None if value.is_negative() => lo,
        None => hi,
    };
    crate::value::saturating_word_result(clamped, width)
}
