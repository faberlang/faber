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
use radix_mir_core::MirBinOp;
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
/// Internal error text when a decimal helper receives a non-decimal operand carrier.
const INVALID_OPERAND: &str = "decimal operand requires scaled numerus";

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
/// other carrier (including `DecWide`, whose carrier exceeds `i128`); use [`wide_parts`] when
/// arbitrary-precision intermediates must also be handled. A returned pair represents
/// `carrier * 10^-scale`.
pub fn parts(value: &crate::Value) -> Option<(i128, u32)> {
    match value {
        crate::Value::Int(v) => Some((i128::from(*v), STORED_SCALE)),
        crate::Value::Dec(carrier, scale) => Some((*carrier, *scale)),
        _ => None,
    }
}

/// Extract any decimal carrier (`Int`, `Dec`, or `DecWide`) as an unbounded `Magnus` and scale.
pub fn wide_parts(value: &crate::Value) -> Option<(handroll::Magnus, u32)> {
    match value {
        crate::Value::Int(v) => Some((handroll::Magnus::from_i64(*v), STORED_SCALE)),
        crate::Value::Dec(carrier, scale) => Some((handroll::Magnus::from_i128(*carrier), *scale)),
        crate::Value::DecWide(carrier, scale) => Some(((**carrier).clone(), *scale)),
        _ => None,
    }
}

/// Whether a decimal carrier (`Int`, `Dec`, or `DecWide`) is strictly negative.
#[must_use]
pub fn is_negative(value: &crate::Value) -> bool {
    match value {
        crate::Value::Int(v) => *v < 0,
        crate::Value::Dec(carrier, _) => *carrier < 0,
        crate::Value::DecWide(carrier, _) => carrier.is_negative(),
        _ => false,
    }
}

/// Encode an arbitrary-precision `carrier * 10^-scale` without rounding or changing its value.
///
/// Strips trailing zeros while `scale > STORED_SCALE`, then returns `Value::Int` or `Value::Dec`
/// whenever the reduced carrier fits `i128`, retaining `Value::DecWide` only when it exceeds `i128`.
pub fn canonical_wide(mut carrier: handroll::Magnus, mut scale: u32) -> crate::Value {
    if carrier.is_zero() {
        return crate::Value::Int(0);
    }
    let ten = handroll::Magnus::from_u64(10);
    while scale > STORED_SCALE {
        let Ok((quotient, remainder)) = carrier.div_mod_floor(&ten) else {
            break;
        };
        if !remainder.is_zero() {
            break;
        }
        carrier = quotient;
        scale -= 1;
    }
    if let Some(narrow) = carrier.to_i128() {
        return canonical(narrow, scale);
    }
    crate::Value::DecWide(std::rc::Rc::new(carrier), scale)
}

fn pow10_wide(digits: u64) -> Option<handroll::Magnus> {
    handroll::Magnus::from_u64(10)
        .potentia(&handroll::Magnus::from_u64(digits))
        .ok()
}

/// Exact `numerator / denominator` rounded half-even; returns `None` if `denominator == 0`.
fn round_half_even_wide(
    numerator: &handroll::Magnus,
    denominator: &handroll::Magnus,
) -> Option<handroll::Magnus> {
    let (floor, rest) = numerator.div_mod_floor(denominator).ok()?;
    if rest.is_zero() {
        return Some(floor);
    }
    let twice = &rest.abs() + &rest.abs();
    let one = handroll::Magnus::one();
    Some(match twice.cmp(&denominator.abs()) {
        Ordering::Greater => floor + one,
        Ordering::Equal if floor.is_odd() => floor + one,
        _ => floor,
    })
}

/// `carrier / 10^shift` rounded half-even without allocating huge powers of ten when the result is zero.
fn round_half_even_pow10_wide(carrier: &handroll::Magnus, shift: u64) -> Option<handroll::Magnus> {
    let digits_bound = carrier.bit_len() * 30_103 / 100_000 + 1;
    if carrier.is_zero() || shift > digits_bound {
        return Some(handroll::Magnus::zero());
    }
    round_half_even_wide(carrier, &pow10_wide(shift)?)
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
    if matches!(left, crate::Value::DecWide(..)) || matches!(right, crate::Value::DecWide(..)) {
        return binop_wide(left, right, op, span);
    }
    let (Some(a), Some(b)) = (parts(left), parts(right)) else {
        return Err(RunnerError::internal(span, INVALID_OPERAND));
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

fn binop_wide(
    left: &crate::Value,
    right: &crate::Value,
    op: MirBinOp,
    span: Span,
) -> Result<crate::Value, RunnerError> {
    let (Some((la, ls)), Some((rb, rs))) = (wide_parts(left), wide_parts(right)) else {
        return Err(RunnerError::internal(span, INVALID_OPERAND));
    };
    let overflow = || RunnerError::internal(span, OVERFLOW);
    let align_wide = || -> Result<(handroll::Magnus, handroll::Magnus, u32), RunnerError> {
        let scale = ls.max(rs);
        let x = if la.is_zero() || ls == scale {
            la.clone()
        } else {
            &la * &pow10_wide(u64::from(scale - ls)).ok_or_else(overflow)?
        };
        let y = if rb.is_zero() || rs == scale {
            rb.clone()
        } else {
            &rb * &pow10_wide(u64::from(scale - rs)).ok_or_else(overflow)?
        };
        Ok((x, y, scale))
    };
    let (carrier, scale) = match op {
        MirBinOp::Add => {
            let (x, y, scale) = align_wide()?;
            (x + y, scale)
        }
        MirBinOp::Sub => {
            let (x, y, scale) = align_wide()?;
            (x - y, scale)
        }
        MirBinOp::Mul => (la * rb, ls.checked_add(rs).ok_or_else(overflow)?),
        MirBinOp::Div => {
            if rb.is_zero() {
                return Err(RunnerError::internal(span, DIVISION));
            }
            let scale = ls.max(rs);
            if la.is_zero() {
                return Ok(canonical(0, scale));
            }
            let shift = u64::from(scale - ls) + u64::from(rs);
            let numerator =
                &la * &pow10_wide(shift).ok_or_else(|| RunnerError::internal(span, DIVISION))?;
            let quotient = round_half_even_wide(&numerator, &rb)
                .ok_or_else(|| RunnerError::internal(span, DIVISION))?;
            (quotient, scale)
        }
        MirBinOp::Mod => {
            let (x, y, scale) = align_wide()?;
            if y.is_zero() {
                return Err(RunnerError::internal(span, DIVISION));
            }
            let rest = x
                .mod_floor(&y)
                .map_err(|_| RunnerError::internal(span, DIVISION))?;
            (rest, scale)
        }
        _ => {
            return Err(RunnerError::internal(
                span,
                "invalid decimal arithmetic operator",
            ));
        }
    };
    Ok(canonical_wide(carrier, scale))
}

/// Negate a decimal carrier exactly and canonicalize its representation.
///
/// # Errors
/// Returns an internal error for a nondecimal carrier or for negating `i128::MIN`.
pub fn neg(value: &crate::Value, span: Span) -> Result<crate::Value, RunnerError> {
    if let crate::Value::DecWide(carrier, scale) = value {
        return Ok(canonical_wide(-((**carrier).clone()), *scale));
    }
    let (carrier, scale) =
        parts(value).ok_or_else(|| RunnerError::internal(span, "negation type mismatch"))?;
    let carrier = carrier
        .checked_neg()
        .ok_or_else(|| RunnerError::internal(span, OVERFLOW))?;
    Ok(canonical(carrier, scale))
}

/// Exact absolute value of a decimal carrier (`Int`, `Dec`, or `DecWide`).
///
/// # Errors
/// Returns an internal error unless `value` is a decimal carrier.
pub fn abs(value: &crate::Value, span: Span) -> Result<crate::Value, RunnerError> {
    if let crate::Value::DecWide(carrier, scale) = value {
        return Ok(canonical_wide(carrier.abs(), *scale));
    }
    let (carrier, scale) = parts(value)
        .ok_or_else(|| RunnerError::internal(span, "decimal receiver type mismatch"))?;
    if carrier >= 0 {
        return Ok(canonical(carrier, scale));
    }
    match carrier.checked_neg() {
        Some(positive) => Ok(canonical(positive, scale)),
        None => Ok(canonical_wide(
            handroll::Magnus::from_i128(carrier).abs(),
            scale,
        )),
    }
}

/// The decimal sign of a receiver: `-1`, `0`, or `1` exactly.
///
/// A stored `d64` carrier is scale eight, so the sign must not be returned as a carrier `±1`
/// (which would mean `±10^-8`); the result is constructed at scale zero and canonicalized.
///
/// # Errors
/// Returns an internal error unless `value` is an `Int`, `Dec`, or `DecWide` decimal carrier.
pub fn signum(value: &crate::Value, span: Span) -> Result<crate::Value, RunnerError> {
    if let crate::Value::DecWide(carrier, _) = value {
        return Ok(canonical(i128::from(carrier.signum()), 0));
    }
    let (carrier, _scale) = parts(value)
        .ok_or_else(|| RunnerError::internal(span, "decimal receiver type mismatch"))?;
    Ok(canonical(carrier.signum(), 0))
}

/// Square root of a nonnegative decimal carrier, rounded half-even at the operand's own scale.
///
/// Fast-paths `u128` via `radix_runtime_contract::decimal::sqrt_scaled_u128` and falls back to
/// arbitrary-precision `Magnus` integer square root when `carrier * 10^scale` exceeds `u128` or
/// when the operand is already `Value::DecWide`. Roots whose reduced carrier exceeds `i128` stay
/// exact in `Value::DecWide` (matching CLIF's `Num::Big`), so high-scale irrational roots never
/// overflow the interpreter.
///
/// # Errors
/// Returns an internal error for nondecimal carriers or negative inputs (`SQRT_OF_NEGATIVE_FLOAT`).
pub fn sqrt(value: &crate::Value, span: Span) -> Result<crate::Value, RunnerError> {
    if let Some((carrier, scale)) = parts(value) {
        if carrier < 0 {
            return Err(RunnerError::internal(
                span,
                trap_text::SQRT_OF_NEGATIVE_FLOAT,
            ));
        }
        if carrier == 0 {
            return Ok(canonical(0, scale));
        }
        let magnitude = carrier.unsigned_abs();
        if let Some(root) = radix_runtime_contract::decimal::sqrt_scaled_u128(magnitude, scale)
            && let Ok(root_i128) = i128::try_from(root)
        {
            return Ok(canonical(root_i128, scale));
        }
    }
    let (carrier, scale) = wide_parts(value)
        .ok_or_else(|| RunnerError::internal(span, "decimal receiver type mismatch"))?;
    if carrier.is_negative() {
        return Err(RunnerError::internal(
            span,
            trap_text::SQRT_OF_NEGATIVE_FLOAT,
        ));
    }
    if carrier.is_zero() {
        return Ok(canonical(0, scale));
    }
    let pow10 =
        pow10_wide(u64::from(scale)).ok_or_else(|| RunnerError::internal(span, OVERFLOW))?;
    let scaled = carrier * pow10;
    let root = scaled
        .isqrt_rounded()
        .ok_or_else(|| RunnerError::internal(span, trap_text::SQRT_OF_NEGATIVE_FLOAT))?;
    Ok(canonical_wide(root, scale))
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

/// Compare two arbitrary-precision `(carrier, scale)` decimal values exactly.
#[must_use]
pub fn compare_wide(a: (&handroll::Magnus, u32), b: (&handroll::Magnus, u32)) -> Ordering {
    let sign_order = a.0.signum().cmp(&b.0.signum());
    if sign_order != Ordering::Equal || a.0.is_zero() {
        return sign_order;
    }
    let scale = a.1.max(b.1);
    let x = if a.1 == scale {
        a.0.clone()
    } else if let Some(factor) = pow10_wide(u64::from(scale - a.1)) {
        a.0 * &factor
    } else {
        return if a.0.is_negative() {
            Ordering::Less
        } else {
            Ordering::Greater
        };
    };
    let y = if b.1 == scale {
        b.0.clone()
    } else if let Some(factor) = pow10_wide(u64::from(scale - b.1)) {
        b.0 * &factor
    } else {
        return if b.0.is_negative() {
            Ordering::Greater
        } else {
            Ordering::Less
        };
    };
    x.cmp(&y)
}

/// Compare two decimal runtime values (`Int`, `Dec`, or `DecWide`) exactly.
#[must_use]
pub fn compare_values(left: &crate::Value, right: &crate::Value) -> Option<Ordering> {
    if let (Some(a), Some(b)) = (parts(left), parts(right)) {
        return Some(compare(a, b));
    }
    let (a, sa) = wide_parts(left)?;
    let (b, sb) = wide_parts(right)?;
    Some(compare_wide((&a, sa), (&b, sb)))
}

/// Compare an arbitrary-precision `(carrier, scale)` decimal with an IEEE `f64` by exact cross-product.
#[must_use]
pub fn compare_wide_float(carrier: &handroll::Magnus, scale: u32, float: f64) -> Option<Ordering> {
    if float.is_nan() {
        return None;
    }
    if float == f64::INFINITY {
        return Some(Ordering::Less);
    }
    if float == f64::NEG_INFINITY {
        return Some(Ordering::Greater);
    }
    if float == 0.0 {
        return Some(carrier.signum().cmp(&0));
    }
    if carrier.is_zero() {
        return Some(if float.is_sign_negative() {
            Ordering::Greater
        } else {
            Ordering::Less
        });
    }
    let negative = carrier.is_negative();
    if negative != float.is_sign_negative() {
        return Some(if negative {
            Ordering::Less
        } else {
            Ordering::Greater
        });
    }
    let bits = float.abs().to_bits();
    let exponent = i32::try_from((bits >> 52) & 0x7ff).unwrap_or(0);
    let fraction = bits & ((1_u64 << 52) - 1);
    let (mantissa, exponent) = if exponent == 0 {
        (fraction, -1074)
    } else {
        (fraction | (1_u64 << 52), exponent - 1075)
    };
    let mut left = carrier.abs();
    let mut right = handroll::Magnus::from_u64(mantissa) * pow10_wide(u64::from(scale))?;
    let shift = u64::from(exponent.unsigned_abs());
    if exponent >= 0 {
        right = right.shl(shift).ok()?;
    } else {
        left = left.shl(shift).ok()?;
    }
    let mag_order = left.cmp(&right);
    Some(if negative {
        mag_order.reverse()
    } else {
        mag_order
    })
}

/// Round any decimal runtime value (`Int`, `Dec`, or `DecWide`) half-even into a stored carrier
/// for decimal `width`, enforcing `width`'s signed two's-complement carrier range.
#[must_use]
pub fn store_value_for_width(
    value: &crate::Value,
    width: radix_types::NumericWidth,
) -> Option<i64> {
    let target_scale = width.decimal_scale().unwrap_or(STORED_SCALE);
    if let Some((carrier, scale)) = parts(value)
        && scale <= target_scale.saturating_add(38)
    {
        return store_carrier_for_width(carrier, scale, width);
    }
    let (carrier, scale) = wide_parts(value)?;
    let (lo, hi) = width
        .decimal_carrier_range()
        .unwrap_or((i128::from(i64::MIN), i128::from(i64::MAX)));
    let rounded = if scale > target_scale {
        round_half_even_pow10_wide(&carrier, u64::from(scale - target_scale))?.to_i128()?
    } else {
        (&carrier * &pow10_wide(u64::from(target_scale - scale))?).to_i128()?
    };
    if !(lo..=hi).contains(&rounded) {
        return None;
    }
    i64::try_from(rounded).ok()
}

/// Round an arbitrary-precision decimal carrier to a whole `i128` using floor/ceil/half-even/trunc.
///
/// `mode`: `0` = floor, `1` = ceiling, `2` = half-even, `3` = truncate.
#[must_use]
pub fn round_wide_to_i128(carrier: &handroll::Magnus, scale: u32, mode: u8) -> Option<i128> {
    if scale == 0 {
        return carrier.to_i128();
    }
    if carrier.is_zero() {
        return Some(0);
    }
    let digits_bound = carrier.bit_len() * 30_103 / 100_000 + 1;
    if u64::from(scale) > digits_bound {
        return Some(match mode {
            0 => i128::from(if carrier.is_negative() { -1_i8 } else { 0_i8 }),
            1 => i128::from(if carrier.is_negative() { 0_i8 } else { 1_i8 }),
            _ => 0,
        });
    }
    let divisor = pow10_wide(u64::from(scale))?;
    let whole = match mode {
        0 => carrier.div_floor(&divisor).ok()?,
        1 => {
            let (floor, rem) = carrier.div_mod_floor(&divisor).ok()?;
            if rem.is_zero() {
                floor
            } else {
                floor + handroll::Magnus::one()
            }
        }
        2 => round_half_even_wide(carrier, &divisor)?,
        3 => {
            let (floor, rem) = carrier.div_mod_floor(&divisor).ok()?;
            if carrier.is_negative() && !rem.is_zero() {
                floor + handroll::Magnus::one()
            } else {
                floor
            }
        }
        _ => return None,
    };
    whole.to_i128()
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

/// Render an arbitrary-precision decimal in plain notation, matching [`format`].
#[must_use]
pub fn format_wide(carrier: &handroll::Magnus, scale: u32) -> String {
    let negative = carrier.is_negative();
    let magnitude = carrier.abs().to_string();
    let digits = scale as usize;
    let text = if magnitude.len() <= digits {
        format!(
            "{:0>width$}{magnitude}",
            "",
            width = digits + 1 - magnitude.len()
        )
    } else {
        magnitude
    };
    let (integer, fraction) = text.split_at(text.len() - digits);
    let fraction = fraction.trim_end_matches('0');
    let sign = if negative { "-" } else { "" };
    if fraction.is_empty() {
        format!("{sign}{integer}")
    } else {
        format!("{sign}{integer}.{fraction}")
    }
}

/// Render any decimal runtime value (`Int`, `Dec`, or `DecWide`) in plain notation.
#[must_use]
pub fn format_value(value: &crate::Value) -> Option<String> {
    match value {
        crate::Value::Int(v) => Some(format(i128::from(*v), STORED_SCALE)),
        crate::Value::Dec(carrier, scale) => Some(format(*carrier, *scale)),
        crate::Value::DecWide(carrier, scale) => Some(format_wide(carrier, *scale)),
        _ => None,
    }
}

#[cfg(test)]
#[path = "decimal_exact_test.rs"]
mod tests;
