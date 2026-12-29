//! Recognition of the 32-bit SWAR population-count identity.
//!
//! Resolve local bindings at their point of use before matching. The input mask
//! restricts the word to 32 bits. The 0x55555555 subtraction counts pairs;
//! 0x33333333 collects pairs into nibbles; 0x0f0f0f0f collects nibbles
//! into bytes. All intermediate values fit in 32 bits: the largest values
//! after these stages are 0xaaaaaaaa, 0x44444444, and 0x08080808. Adding
//! shifted copies by 8 and 16 produces at most 0x08101820, and masking by
//! 0x3f yields the total, at most 32. Thus these U64 operations are exact,
//! and the optional final I64 conversion preserves the result.

use radix_kir::ir::{ArithOp, Constant, StorePolicy};
use radix_kir::{Expr, ScalarType};

fn binary(expr: &Expr, op: ArithOp) -> Option<(&Expr, &Expr)> {
    match expr {
        Expr::Arith(actual, a, b) if *actual == op => Some((a, b)),
        _ => None,
    }
}

fn convert(expr: &Expr, to: ScalarType, policy: StorePolicy) -> Option<&Expr> {
    match expr {
        Expr::Convert {
            value,
            to: actual,
            policy: actual_policy,
            ..
        } if *actual == to && *actual_policy == policy => Some(value),
        _ => None,
    }
}

fn plain(expr: &Expr, to: ScalarType) -> Option<&Expr> {
    convert(expr, to, StorePolicy::Plain)
}

fn rhs_u64(expr: &Expr, op: ArithOp, value: i128) -> Option<&Expr> {
    let (a, b) = binary(expr, op)?;
    matches!(b, Expr::Const(Constant::Int { ty: ScalarType::U64, value: n }) if *n == value)
        .then_some(a)
}

fn add_shift(expr: &Expr, shift: i128) -> Option<&Expr> {
    let (a, b) = binary(expr, ArithOp::Add)?;
    (rhs_u64(b, ArithOp::Shr, shift)? == a).then_some(a)
}

/// Recognize the native 32-bit count expansion, including its input mask.
/// The returned expression is the masked word actually being counted.
pub fn match_native_popcount(expr: &Expr) -> Option<&Expr> {
    let expr = plain(expr, ScalarType::I64).unwrap_or(expr);
    let sum = rhs_u64(expr, ArithOp::BitAnd, 63)?;
    let sum = add_shift(sum, 16)?;
    let bytes = add_shift(sum, 8)?;
    let sum = rhs_u64(bytes, ArithOp::BitAnd, 252_645_135)?;
    let pairs = add_shift(sum, 4)?;
    let (a, b) = binary(pairs, ArithOp::Add)?;
    let first = rhs_u64(a, ArithOp::BitAnd, 858_993_459)?;
    let shifted = rhs_u64(b, ArithOp::BitAnd, 858_993_459)?;
    if rhs_u64(shifted, ArithOp::Shr, 2)? != first {
        return None;
    }
    let (input, subtract) = binary(first, ArithOp::Sub)?;
    let shifted = rhs_u64(subtract, ArithOp::BitAnd, 1_431_655_765)?;
    if rhs_u64(shifted, ArithOp::Shr, 1)? != input {
        return None;
    }
    rhs_u64(input, ArithOp::BitAnd, 4_294_967_295)?;
    Some(input)
}

#[cfg(test)]
#[path = "popcount_test.rs"]
mod tests;
