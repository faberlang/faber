//! Integer constant folding helpers for C expression emission.

use super::{CAP_MAX, CAP_MIN};
use radix_hir::HirBinOp;

/// Divide toward negative infinity; `None` for zero or an overflowing signed quotient.
/// Callers use capped operands, so the sign correction cannot overflow `i128`.
pub(super) fn floor_div(a: i128, b: i128) -> Option<i128> {
    let quotient = a.checked_div(b)?;
    if a % b != 0 && ((a < 0) != (b < 0)) {
        Some(quotient - 1)
    } else {
        Some(quotient)
    }
}

/// Return `a - floor_div(a, b) * b`, with the divisor's sign for nonzero results.
/// `None` propagates a zero divisor or overflowing quotient. Inputs must stay within
/// the representation cap so the unchecked product and subtraction fit `i128`.
pub(super) fn floor_mod(a: i128, b: i128) -> Option<i128> {
    let quotient = floor_div(a, b)?;
    Some(a - quotient * b)
}

/// The emit-time fold of a bitwise or shift operator, under the runner's exact
/// rules: a result outside the cap is `None`, as is a negative count, a nonzero
/// left operand shifted by more than 64, or an unrelated operator. Zero left-shifts
/// remain zero for any nonnegative count; large right-shifts sign-extend to -1 or 0.
/// This is the backstop when analyzed HIR still contains an unfolded constant pair.
/// `a` and `b` must stay within the ordinary representation cap. These are integer
/// shifts, not the width-limited unsigned operations emitted by `bits_binary`.
pub(super) fn fold_bitwise(op: HirBinOp, a: i128, b: i128) -> Option<i128> {
    let value = match op {
        HirBinOp::BitAnd => a & b,
        HirBinOp::BitOr => a | b,
        HirBinOp::BitXor => a ^ b,
        HirBinOp::Shl => {
            if b < 0 {
                return None;
            }
            // The runtime returns zero before checking the upper shift bound.
            if a == 0 {
                return Some(0);
            }
            if b > 64 {
                return None;
            }
            a.checked_mul(1_i128 << b)?
        }
        HirBinOp::Shr => {
            if b < 0 {
                return None;
            }
            if b >= 127 {
                if a < 0 { -1 } else { 0 }
            } else {
                a >> b
            }
        }
        _ => return None,
    };
    (CAP_MIN..=CAP_MAX).contains(&value).then_some(value)
}
