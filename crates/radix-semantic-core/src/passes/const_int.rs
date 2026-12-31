//! Exact integer constant folding shared across semantic passes and MIR lowering.

use radix_hir::{HirBinOp, HirExpression, HirExpressionKind, HirLiteral, HirUnOp};
use radix_types::Magnus;
use radix_types::big_literal::parse_big_literal;

/// Bit-length budget for bignum binary constant folds (one mebibit).
pub const FOLD_CEILING_BITS: u64 = 1 << 20;

/// Evaluate a supported literal-only integer expression to an owned exact value.
#[must_use]
pub fn const_int_exact(expr: &HirExpression) -> Option<Magnus> {
    match &expr.kind {
        HirExpressionKind::Literal(HirLiteral::Int(value)) => Some(Magnus::from_u64(*value)),
        HirExpressionKind::Literal(HirLiteral::BigInt(digits)) => parse_big_literal(digits),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => Some(-const_int_exact(inner)?),
        HirExpressionKind::Unary(HirUnOp::BitNot, inner) => Some(const_int_exact(inner)?.bit_not()),
        HirExpressionKind::Binary(op, lhs, rhs) => {
            fold_const_binary(*op, &const_int_exact(lhs)?, &const_int_exact(rhs)?)
        }
        _ => None,
    }
}

/// Return a supported syntactic integer constant only when its exact value fits `i128`.
#[must_use]
pub fn const_int_value(expr: &HirExpression) -> Option<i128> {
    const_int_exact(expr)?.to_i128()
}

/// Test whether [`const_int_exact`] can currently fold this HIR expression.
#[must_use]
pub fn is_const_int(expr: &HirExpression) -> bool {
    const_int_exact(expr).is_some()
}

/// Fold an `i128` integer expression using recorded named constant values as leaves.
#[must_use]
pub fn const_int_value_resolved(
    expr: &HirExpression,
    values: &handroll::FxHashMap<radix_types::DefId, i128>,
) -> Option<i128> {
    match &expr.kind {
        HirExpressionKind::Path(def_id) => values.get(def_id).copied(),
        HirExpressionKind::Literal(HirLiteral::Int(value)) => i128::from(*value).into(),
        HirExpressionKind::Literal(HirLiteral::BigInt(_)) => const_int_value(expr),
        HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
            const_int_value_resolved(inner, values)?.checked_neg()
        }
        HirExpressionKind::Unary(HirUnOp::BitNot, inner) => {
            Some(!const_int_value_resolved(inner, values)?)
        }
        HirExpressionKind::Binary(op, lhs, rhs) => fold_const_i128(
            *op,
            const_int_value_resolved(lhs, values)?,
            const_int_value_resolved(rhs, values)?,
        ),
        _ => None,
    }
}

/// Divide with floor rounding, correcting Rust's truncation when signs differ.
pub fn floor_div(a: i128, b: i128) -> Option<i128> {
    let q = a.checked_div(b)?;
    Some(if a % b != 0 && ((a < 0) != (b < 0)) {
        q - 1
    } else {
        q
    })
}

/// Try a checked small-integer fold without allocating a bignum.
pub fn fold_const_i128(op: HirBinOp, a: i128, b: i128) -> Option<i128> {
    match op {
        HirBinOp::Add => a.checked_add(b),
        HirBinOp::Sub => a.checked_sub(b),
        HirBinOp::Mul => a.checked_mul(b),
        HirBinOp::Div => floor_div(a, b),
        HirBinOp::Mod => Some(a - b.checked_mul(floor_div(a, b)?)?),
        HirBinOp::BitAnd => Some(a & b),
        HirBinOp::BitOr => Some(a | b),
        HirBinOp::BitXor => Some(a ^ b),
        HirBinOp::Shl => {
            let n = u32::try_from(b).ok().filter(|n| *n < 100)?;
            a.checked_mul(1_i128 << n)
        }
        HirBinOp::Shr => {
            let n = u32::try_from(b).ok().filter(|n| *n < 127)?;
            Some(a >> n)
        }
        _ => None,
    }
}

/// Fold an integer operator exactly, retrying small-path failures on `Magnus`.
pub fn fold_const_binary(op: HirBinOp, a: &Magnus, b: &Magnus) -> Option<Magnus> {
    if let (Some(x), Some(y)) = (a.to_i128(), b.to_i128())
        && let Some(folded) = fold_const_i128(op, x, y)
    {
        return Some(Magnus::from_i128(folded));
    }
    let folded = match op {
        HirBinOp::Add => a + b,
        HirBinOp::Sub => a - b,
        HirBinOp::Mul => a.mul_within(b, FOLD_CEILING_BITS).ok()?,
        HirBinOp::Div => a.div_floor(b).ok()?,
        HirBinOp::Mod => a.mod_floor(b).ok()?,
        HirBinOp::BitAnd => a.bit_and(b),
        HirBinOp::BitOr => a.bit_or(b),
        HirBinOp::BitXor => a.bit_xor(b),
        HirBinOp::Shl => a.shl_within(b.to_u64()?, FOLD_CEILING_BITS).ok()?,
        HirBinOp::Shr => a.shr_by(b).ok()?,
        _ => return None,
    };
    (!folded.exceeds_ceiling(FOLD_CEILING_BITS)).then_some(folded)
}
