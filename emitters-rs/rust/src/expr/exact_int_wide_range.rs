//! Conservative i128 bounds for inferred-wide trees with trapping divisors.

use super::exact_int_range::{self, Interval, ProveEnv};
use super::{HirBinOp, HirExpression, HirExpressionKind, HirUnOp, TypeTable};

/// Bound every intermediate, or decline rather than narrow an exact value.
pub(super) fn prove(
    env: &ProveEnv<'_, '_>,
    expr: &HirExpression,
    types: &TypeTable,
) -> Option<Interval> {
    if let Some(proof) = exact_int_range::prove_with(Some(env), expr, types)
        && proof.envelope.is_some()
    {
        return Some(proof.interval);
    }
    match &expr.kind {
        HirExpressionKind::If {
            then_block,
            then_catch: None,
            else_block: Some(else_block),
            ..
        } if then_block.statements.is_empty()
            && else_block.statements.is_empty()
            && then_block.breakable.is_none()
            && else_block.breakable.is_none()
            && then_block.end.is_none()
            && else_block.end.is_none() =>
        {
            let left = prove(env, then_block.expr.as_deref()?, types)?;
            let right = prove(env, else_block.expr.as_deref()?, types)?;
            Some(Interval {
                lo: left.lo.min(right.lo),
                hi: left.hi.max(right.hi),
            })
        }
        // A stored field, call, or method result holds a value admitted by its
        // declared return/field type, like a path leaf.
        HirExpressionKind::Field(..)
        | HirExpressionKind::Call(..)
        | HirExpressionKind::MethodCall(..) => {
            exact_int_range::stored_leaf_interval(expr.ty, types)
        }
        // Conversion evaluates its source separately and either produces a
        // value in its target type or traps. Treat that result as a leaf;
        // emission still checks the source expression independently.
        HirExpressionKind::Conversion {
            target: radix_hir::HirConversionTarget::Type(target),
            route: None,
            recovery: None,
            implicit: None,
            ..
        } => exact_int_range::trapping_slot_interval(*target, types),
        HirExpressionKind::Binary(op, lhs, rhs) => {
            binary(*op, prove(env, lhs, types)?, prove(env, rhs, types)?)
        }
        HirExpressionKind::Unary(HirUnOp::Neg, operand) => {
            prove(env, operand, types)?.checked_neg()
        }
        HirExpressionKind::Unary(HirUnOp::BitNot, operand) => {
            let value = prove(env, operand, types)?;
            Some(Interval {
                lo: !value.hi,
                hi: !value.lo,
            })
        }
        _ => None,
    }
}

pub(super) fn binary(op: HirBinOp, lhs: Interval, rhs: Interval) -> Option<Interval> {
    match op {
        HirBinOp::Add => lhs.checked_add(rhs),
        HirBinOp::Sub => lhs.checked_sub(rhs),
        HirBinOp::Mul => lhs.checked_mul(rhs),
        HirBinOp::Div => {
            // Floor division is monotone on each side of zero. Include the
            // divisors nearest zero as well as both endpoints; zero traps at
            // runtime and does not contribute a value to the interval.
            let mut bounds: Option<Interval> = None;
            for divisor in [rhs.lo, rhs.hi, -1, 1] {
                if divisor == 0 || divisor < rhs.lo || divisor > rhs.hi {
                    continue;
                }
                for dividend in [lhs.lo, lhs.hi] {
                    let quotient = dividend.checked_div(divisor)?;
                    let remainder = dividend.checked_rem(divisor)?;
                    let value = quotient.checked_sub(i128::from(
                        remainder != 0 && (dividend < 0) != (divisor < 0),
                    ))?;
                    bounds = Some(match bounds {
                        Some(bound) => Interval {
                            lo: bound.lo.min(value),
                            hi: bound.hi.max(value),
                        },
                        None => Interval {
                            lo: value,
                            hi: value,
                        },
                    });
                }
            }
            // A zero-only divisor always traps; any bound is sound.
            bounds.or(Some(Interval { lo: 0, hi: 0 }))
        }
        HirBinOp::Mod => {
            // The most negative and positive divisors give the largest
            // possible floor-remainder magnitudes, including interior
            // divisors. Zero divisors trap and contribute no value.
            let negative_divisor = rhs.lo.min(0);
            let positive_divisor = rhs.hi.max(0);
            Some(Interval {
                lo: if negative_divisor < 0 {
                    negative_divisor + 1
                } else {
                    0
                },
                hi: positive_divisor.saturating_sub(1).max(0),
            })
        }
        HirBinOp::Shr => Some(Interval {
            lo: lhs.lo.min(-1),
            hi: lhs.hi.max(0),
        }),
        HirBinOp::Shl => {
            // Negative counts trap; nonnegative counts must all fit the
            // carrier, including the largest-magnitude shifted endpoint.
            let count = u32::try_from(rhs.hi.max(0)).ok()?;
            if count > 126 {
                return None;
            }
            let factor = 1_i128 << count;
            let shifted_lo = lhs.lo.checked_mul(factor)?;
            let shifted_hi = lhs.hi.checked_mul(factor)?;
            Some(Interval {
                lo: lhs.lo.min(shifted_lo),
                hi: lhs.hi.max(shifted_hi),
            })
        }
        HirBinOp::BitAnd | HirBinOp::BitOr | HirBinOp::BitXor => {
            // For each operand the largest non-sign-bit pattern is bounded
            // by its positive upper endpoint or complemented negative lower
            // endpoint. Round their maximum up to an all-ones mask: unlike
            // the endpoint itself, that mask also covers interior values.
            let magnitude = |range: Interval| {
                (range.hi.max(0) as u128).max(if range.lo < 0 { (!range.lo) as u128 } else { 0 })
            };
            let bits = magnitude(lhs).max(magnitude(rhs));
            let count = u128::BITS - bits.leading_zeros();
            let mask = if count >= 127 {
                i128::MAX
            } else {
                ((1_u128 << count) - 1) as i128
            };
            let left_nonnegative = lhs.lo >= 0;
            let right_nonnegative = rhs.lo >= 0;
            let left_negative = lhs.hi < 0;
            let right_negative = rhs.hi < 0;
            let nonnegative = match op {
                HirBinOp::BitAnd => left_nonnegative || right_nonnegative,
                HirBinOp::BitOr => left_nonnegative && right_nonnegative,
                _ => (left_nonnegative && right_nonnegative) || (left_negative && right_negative),
            };
            let negative = match op {
                HirBinOp::BitAnd => left_negative && right_negative,
                HirBinOp::BitOr => left_negative || right_negative,
                _ => (left_nonnegative && right_negative) || (left_negative && right_nonnegative),
            };
            Some(Interval {
                lo: if nonnegative { 0 } else { !mask },
                hi: if negative { -1 } else { mask },
            })
        }
        _ => None,
    }
}

#[cfg(test)]
#[path = "exact_int_wide_range_test.rs"]
mod tests;
