//! Scaled-integer decimal arithmetic for interpreted MIR.
//!
//! Callers select this path using semantic decimal types: a `Value::Int` here means a stored
//! `d64` carrier at scale eight, not an ordinary integer. `Value::Dec(carrier, scale)` represents
//! `carrier * 10^-scale` with an `i128` carrier and retains expression precision until a store.
//! No type table is read here. `canonical` returns a stored-shaped `Int` only when that encoding
//! is exact; otherwise it retains a scaled intermediate.
//!
//! Addition, subtraction, multiplication, and remainder use exact carrier math when bounded
//! rescaling succeeds. Division rounds half-even to the larger operand scale. Checked carrier
//! overflow, failed rescaling, invalid operands/operators, and division failures return
//! `RunnerError`; unchecked division cases are documented on `binop`. A mathematically small result
//! can still fail if a required intermediate does not fit. Slot conversion rounds half-even to
//! scale eight and reports failure as `None` to `store.rs` and `conversio/scalar.rs`. Parsing and
//! semantic-type admission live outside this module; these helpers neither parse text nor infer
//! whether an `Int` is decimal. They construct values or text without diagnostics or host I/O.
//! Arithmetic selection and operand normalization live in `lib.rs` and `value.rs`; the shared
//! half-even quotient helper is re-exported by `value.rs` from `radix_codegen_shared::decimal`.

use super::RunnerError;
use crate::value::round_half_even_quotient;
use radix_lexer::Span;
use radix_mir::MirBinOp;
use radix_runtime_contract::trap::text as trap_text;
use std::cmp::Ordering;

/// Number of fractional decimal digits in the `i64` carrier of a stored `d64`.
///
/// The represented number is the carrier divided by `10^STORED_SCALE`.
pub const STORED_SCALE: u32 = 8;

/// Runtime trap text for carrier, scale, or exact-alignment overflow.
const OVERFLOW: &str = radix_runtime_contract::trap::text::NUMERUS_OVERFLOW;
/// Runtime trap text for zero divisors or unrepresentable division intermediates.
const DIVISION: &str = trap_text::NUMERUS_DIVISION_FAILED;

/// Return the positive `i128` scale factor `10^digits`.
///
/// `Some(1)` is the scale-zero factor; `None` means the factor itself exceeds `i128` (digits > 38),
/// even if a caller's carrier is zero or would become zero after division.
pub fn pow10(digits: u32) -> Option<i128> {
    10_i128.checked_pow(digits)
}

/// Extract decimal carrier and fractional-digit count without normalizing the value.
///
/// `Int` is interpreted at scale eight and `Dec` keeps its own scale. Returns `None` for every
/// other carrier; the caller must establish decimal semantic type before treating an `Int` this
/// way. A returned pair represents `carrier * 10^-scale`.
pub fn parts(value: &crate::Value) -> Option<(i128, u32)> {
    match value {
        crate::Value::Int(v) => Some((i128::from(*v), STORED_SCALE)),
        crate::Value::Dec(carrier, scale) => Some((*carrier, *scale)),
        _ => None,
    }
}

/// Encode `carrier * 10^-scale` without rounding or changing its numeric value.
///
/// Removes trailing carrier zeros while the scale exceeds eight, then returns `Value::Int` if
/// exact rescaling to eight fits `i64`. Otherwise returns `Value::Dec`; it does not reject an
/// intermediate just because it cannot fit a stored slot. No minimum scale is required.
pub fn canonical(mut carrier: i128, mut scale: u32) -> crate::Value {
    // Removing only trailing zeros keeps expression precision intact: slot rounding belongs to
    // store_carrier, not to a successful arithmetic operation that happens to exceed scale eight.
    while scale > STORED_SCALE && carrier % 10 == 0 {
        carrier /= 10;
        scale -= 1;
    }
    if scale <= STORED_SCALE
        && let Some(factor) = pow10(STORED_SCALE - scale)
        && let Some(stored) = carrier.checked_mul(factor)
        && let Ok(stored) = i64::try_from(stored)
    {
        return crate::Value::Int(stored);
    }
    crate::Value::Dec(carrier, scale)
}

/// Rescale both carriers to the larger fractional-digit count without rounding.
///
/// A zero carrier needs no scale factor. Nonzero values fail with overflow if either the power
/// of ten or the rescaled carrier exceeds `i128`, even when later arithmetic might cancel it.
fn align(a: (i128, u32), b: (i128, u32), span: Span) -> Result<(i128, i128, u32), RunnerError> {
    let scale = a.1.max(b.1);
    let up = |(carrier, from): (i128, u32)| -> Result<i128, RunnerError> {
        // A zero carrier is zero at every scale: it never goes through
        // `pow10`, which overflows past a gap of 38 digits and would trap an
        // exact value.
        if carrier == 0 {
            return Ok(0);
        }
        pow10(scale - from)
            .and_then(|factor| carrier.checked_mul(factor))
            .ok_or_else(|| RunnerError::internal(span, OVERFLOW))
    };
    Ok((up(a)?, up(b)?, scale))
}

/// Apply addition, subtraction, multiplication, division, or floor remainder to decimal operands.
///
/// Both values must be `Int` decimal carriers or `Dec` intermediates. Addition/subtraction and
/// remainder align scales; multiplication adds scales; division rounds half-even at the larger
/// input scale. The result is canonicalized without forcing it into a stored slot. Remainder has
/// the divisor's sign when nonzero. These are evaluated carriers: a nondecimal integer joining
/// this path must already have been converted to an appropriate decimal representation by the
/// caller, rather than passed as an unscaled `Int`.
///
/// # Errors
/// Returns internal `RunnerError` values for invalid operand carriers/operators, checked carrier
/// or multiplication-scale overflow, failed alignment, zero divisors, and failed division scaling
/// or rounding. Division-scaling failure uses the division issue, not the overflow issue.
///
/// # Panics
/// Division panics if its scaled numerator is `i128::MIN` and its divisor carrier is `-1`, due to
/// native division in the shared half-even helper. With overflow checks enabled, it can also panic
/// if `max(left_scale, right_scale) + right_scale` exceeds `u32` before the numerator exponent is
/// reduced. Callers must avoid these cases.
pub fn binop(
    left: &crate::Value,
    right: &crate::Value,
    op: MirBinOp,
    span: Span,
) -> Result<crate::Value, RunnerError> {
    let (Some(a), Some(b)) = (parts(left), parts(right)) else {
        return Err(RunnerError::internal(
            span,
            "decimal operand requires scaled numerus",
        ));
    };
    let overflow = || RunnerError::internal(span, OVERFLOW);
    let (carrier, scale) = match op {
        MirBinOp::Add => {
            let (x, y, scale) = align(a, b, span)?;
            (x.checked_add(y).ok_or_else(overflow)?, scale)
        }
        MirBinOp::Sub => {
            let (x, y, scale) = align(a, b, span)?;
            (x.checked_sub(y).ok_or_else(overflow)?, scale)
        }
        MirBinOp::Mul => (
            a.0.checked_mul(b.0).ok_or_else(overflow)?,
            a.1.checked_add(b.1).ok_or_else(overflow)?,
        ),
        MirBinOp::Div => {
            if b.0 == 0 {
                return Err(RunnerError::internal(span, DIVISION));
            }
            // (ca / 10^sa) / (cb / 10^sb) at scale s = max(sa, sb):
            // round(ca * 10^(s + sb - sa) / cb). Scaling precedes division, so even a
            // representable final quotient is refused if the unreduced numerator exceeds i128.
            let scale = a.1.max(b.1);
            let numerator = pow10(scale + b.1 - a.1)
                .and_then(|factor| a.0.checked_mul(factor))
                .ok_or_else(|| RunnerError::internal(span, DIVISION))?;
            let quotient = round_half_even_quotient(numerator, b.0)
                .ok_or_else(|| RunnerError::internal(span, DIVISION))?;
            (quotient, scale)
        }
        MirBinOp::Mod => {
            let (x, y, scale) = align(a, b, span)?;
            if y == 0 {
                return Err(RunnerError::internal(span, DIVISION));
            }
            (crate::exact_int::floor_rem_checked(x, y), scale)
        }
        _ => {
            return Err(RunnerError::internal(
                span,
                "invalid decimal arithmetic operator",
            ));
        }
    };
    Ok(canonical(carrier, scale))
}

/// Negate a decimal carrier exactly and canonicalize its representation.
///
/// # Errors
/// Returns an internal error for a nondecimal carrier or for negating `i128::MIN`.
pub fn neg(value: &crate::Value, span: Span) -> Result<crate::Value, RunnerError> {
    let (carrier, scale) =
        parts(value).ok_or_else(|| RunnerError::internal(span, "negation type mismatch"))?;
    let carrier = carrier
        .checked_neg()
        .ok_or_else(|| RunnerError::internal(span, OVERFLOW))?;
    Ok(canonical(carrier, scale))
}

/// The decimal sign of a receiver: `-1`, `0`, or `1` exactly.
///
/// A stored `d64` carrier is scale eight, so the sign must not be returned as a carrier `±1`
/// (which would mean `±10^-8`); the result is constructed at scale zero and canonicalized.
///
/// # Errors
/// Returns an internal error unless `value` is an `Int` or `Dec` decimal carrier.
pub fn signum(value: &crate::Value, span: Span) -> Result<crate::Value, RunnerError> {
    let (carrier, _scale) = parts(value)
        .ok_or_else(|| RunnerError::internal(span, "decimal receiver type mismatch"))?;
    Ok(canonical(carrier.signum(), 0))
}

/// Compare two `(carrier, scale)` decimal values without rounding or returning overflow.
///
/// Attempts alignment at the larger scale. If the lower-scale nonzero carrier cannot be aligned,
/// its magnitude exceeds any `i128` carrier at that shared scale, so its sign decides the order.
/// Both signs and zero are supported; the input pairs need not be canonical.
pub fn compare(a: (i128, u32), b: (i128, u32)) -> Ordering {
    let scale = a.1.max(b.1);
    // A zero carrier is zero at every scale: it never goes through `pow10`,
    // which overflows past a gap of 38 digits and would misread it as a
    // dominating magnitude.
    let up = |(carrier, from): (i128, u32)| {
        if carrier == 0 {
            return Some(0);
        }
        pow10(scale - from).and_then(|f| carrier.checked_mul(f))
    };
    // At least one input already has the target scale, so both sides cannot overflow together.
    // The failed side therefore dominates the successfully aligned side in magnitude.
    match (up(a), up(b)) {
        (Some(x), Some(y)) => x.cmp(&y),
        // A nonzero side that overflows the shared scale dominates the other
        // in magnitude, so its sign decides.
        (None, _) => {
            if a.0 < 0 {
                Ordering::Less
            } else {
                Ordering::Greater
            }
        }
        (_, None) => {
            if b.0 < 0 {
                Ordering::Greater
            } else {
                Ordering::Less
            }
        }
    }
}

/// Round `carrier * 10^-scale` half-even into a stored scale-eight `i64` carrier.
///
/// Returns `None` if a required power of ten, rescale, quotient intermediate, or final `i64`
/// conversion fails. This includes scale gaps beyond 38 even for a zero carrier; it does not
/// always mean the mathematical rounded result is outside the slot's range.
pub fn store_carrier(carrier: i128, scale: u32) -> Option<i64> {
    store_carrier_for_width(carrier, scale, radix_types::NumericWidth::D64)
}

/// Round `carrier * 10^-scale` half-even into a stored carrier for decimal `width`, enforcing
/// `width`'s signed two's-complement carrier range.
pub fn store_carrier_for_width(
    carrier: i128,
    scale: u32,
    width: radix_types::NumericWidth,
) -> Option<i64> {
    let target_scale = width.decimal_scale().unwrap_or(STORED_SCALE);
    let (lo, hi) = width
        .decimal_carrier_range()
        .unwrap_or((i128::from(i64::MIN), i128::from(i64::MAX)));
    let rounded = if scale > target_scale {
        round_half_even_quotient(carrier, pow10(scale - target_scale)?)?
    } else {
        carrier.checked_mul(pow10(target_scale - scale)?)?
    };
    if !(lo..=hi).contains(&rounded) {
        return None;
    }
    i64::try_from(rounded).ok()
}

/// Wrap a stored decimal carrier in the runtime `Value` representation for `width`:
/// `d64` uses `Value::Int(carrier)` (implicit scale 8); parameterized `decimal[W, S]`
/// uses `Value::Dec(i128::from(carrier), S)` so its scale is preserved unambiguously.
#[must_use]
pub fn stored_value(carrier: i64, width: radix_types::NumericWidth) -> crate::Value {
    match width {
        radix_types::NumericWidth::DecimalBits(fmt) => {
            crate::Value::Dec(i128::from(carrier), fmt.scale_u32())
        }
        _ => crate::Value::Int(carrier),
    }
}

/// Render an exact decimal in plain notation, without exponent syntax or trailing fraction zeros.
///
/// A nonempty fraction has a decimal point; integral results have none. Zero has no sign, and
/// negative magnitudes are handled without negating `i128::MIN`. No canonical input is required.
/// Allocation grows with `scale`, so callers should supply a practical fractional-digit count.
/// This formats the given intermediate exactly; it does not first round it to a stored `d64`.
pub fn format(carrier: i128, scale: u32) -> String {
    let negative = carrier < 0;
    let magnitude = carrier.unsigned_abs();
    let digits = scale as usize;
    let text = format!("{magnitude:0>width$}", width = digits + 1);
    let (integer, fraction) = text.split_at(text.len() - digits);
    let fraction = fraction.trim_end_matches('0');
    let sign = if negative { "-" } else { "" };
    if fraction.is_empty() {
        format!("{sign}{integer}")
    } else {
        format!("{sign}{integer}.{fraction}")
    }
}

#[cfg(test)]
#[path = "decimal_exact_test.rs"]
mod tests;
